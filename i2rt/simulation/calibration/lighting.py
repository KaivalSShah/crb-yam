"""Fit where the room's light comes from, by the arm's shadow on the table.

The table in the overhead view is a photograph, and it is drawn lit so that the simulated arm can
shade it. Which way its shadow falls, how dark it is and how soft is set by a cluster of directional
lights. How much of the light is directional at all (the rest reaches a surface from everywhere and
casts no shadow) is fitted with them: that is what sets how dark a shadow gets.

The footage is full of shadows that are not the arm's: the cardboard box casts the longest one in
the picture, and neither it nor the outlet is simulated. So frames are compared in pairs from the
same episode, the arm in two different places. Everything that stayed put between them -- the box,
its shadow, the table's sheen, the exposure -- cancels in their difference, and what is left is the
arm's shadow leaving one place and arriving in another. The simulated pair has to show the same.

    python -m i2rt.simulation.calibration.lighting
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np
import tyro
from scipy.optimize import minimize

from i2rt.simulation import scene
from i2rt.simulation.calibration.common import RESULTS, neutral
from i2rt.simulation.calibration.overhead_camera import REGION
from i2rt.simulation.dataset import DEFAULT_DATASET, Episode, gripper_poses, joint_speed, load_episodes
from i2rt.simulation.env import EnvConfig, YamStationEnv

CAMERA = "overhead"
NEAR_PX = 150  # how far from the arm its shadow is looked for: the light leans, so shadows are long
FITTED = ("lean_deg", "heading_deg", "spread_deg", "ambient", "shadow_blur")
# The lower limit on the shadow blur is a rendering one: MuJoCo's shadow maps are blocky, and a
# cluster of them left unblurred reads as speckle, not shadow.
BOUNDS = {
    "lean_deg": (0.0, 70.0),
    "heading_deg": (-720.0, 720.0),
    "spread_deg": (2.0, 35.0),
    "ambient": (0.15, 0.97),
    "shadow_blur": (0.006, 0.08),
}


@dataclass
class Args:
    dataset: Path = DEFAULT_DATASET
    pairs: int = 60


def _grown(mask: np.ndarray, reach: int) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0


def frame_pair(episode: Episode) -> tuple[int, int] | None:
    """Two frames of an episode with the arm at rest in places far apart: nearest the base, and furthest out."""
    still = np.flatnonzero(joint_speed(episode.state) < 0.012)
    still = still[(still > 3) & (still < len(episode) - 3)]
    if len(still) < 2:
        return None
    _, positions = gripper_poses(episode.state[still])
    near, far = int(np.argmin(positions[:, 0])), int(np.argmax(positions[:, 0]))
    if np.linalg.norm(positions[far] - positions[near]) < 0.15:
        return None
    return int(still[near]), int(still[far])


def main(args: Args) -> None:
    episodes = load_episodes(args.dataset)
    env = YamStationEnv(EnvConfig(cameras=(CAMERA,)))
    renderer = env.renderer(CAMERA)
    model, data = env.model, env.data
    assert renderer.canvas == 1.0, (
        "the shadow layer is compared in the pinhole picture: this camera's lens must be one"
    )
    table = model.geom("overhead_view_photo").id
    lighting = scene.lighting_parameters()
    lighting.pop("notes", None)
    lighting["shadow_strength"] = 1.0  # shadows as dark as the lights make them: ``ambient`` sets how dark that is
    region = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(region, [REGION], 1)
    latency = renderer.image_model.latency

    def view(episode: Episode, frame: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(joint positions, real grey picture, where the simulated arm is, where bare table shows)."""
        env.reset(episode.state_at(frame, -latency), images=False)
        seg = renderer.render_segmentation(data)
        image = episode.image(CAMERA, frame)
        coloured = cv2.morphologyEx((~neutral(image)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        arm = (seg >= 0) & (seg != table)
        bare = (seg == table) & ~_grown(coloured, 12) & ~_grown(arm, 4) & (region > 0)
        return data.qpos.copy(), image.astype(np.float32).mean(axis=2), arm, bare

    # Per pair: both poses, the table as photographed, and how the real table changed from one to the other.
    samples = []
    order = np.random.default_rng(0).permutation(len(episodes))
    renderer.soft_shadows = False
    for number in order:
        pair = frame_pair(episodes[number])
        if pair is None:
            continue
        qpos_a, real_a, arm_a, bare_a = view(episodes[number], pair[0])
        qpos_b, real_b, arm_b, bare_b = view(episodes[number], pair[1])
        bare = bare_a & bare_b
        unshaded = renderer.render(data, effects=False).astype(np.float32).mean(axis=2)
        away = bare & ~_grown(arm_a | arm_b, NEAR_PX + 30)
        around = bare & _grown(arm_a | arm_b, NEAR_PX)
        if away.sum() < 2000 or around.sum() < 5000:
            continue
        # Bring both frames to the photograph's exposure by the table far from the arm.
        real_a *= float(np.median(unshaded[away] / real_a[away]))
        real_b *= float(np.median(unshaded[away] / real_b[away]))
        samples.append((qpos_a, qpos_b, unshaded[around], (real_a - real_b)[around], around))
        if len(samples) == args.pairs:
            break
    renderer.soft_shadows = True

    def shade(qpos: np.ndarray) -> np.ndarray:
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        return cv2.resize(renderer.shadow_ratio(data), (640, 480), interpolation=cv2.INTER_LINEAR)

    def error(values: np.ndarray) -> float:
        trial = {**lighting, **dict(zip(FITTED, values, strict=True))}
        if any(not BOUNDS[k][0] <= trial[k] <= BOUNDS[k][1] for k in FITTED):
            return 1e3
        scene.apply_lighting(model, trial)
        renderer.shadow_strength, renderer.shadow_blur = trial["shadow_strength"], trial["shadow_blur"]
        total = 0.0
        for qpos_a, qpos_b, unshaded, change, around in samples:
            simulated = unshaded * (shade(qpos_a) - shade(qpos_b))[around]
            total += float(np.abs(simulated - change).mean())
        return total / len(samples)

    unshaded_error = float(np.mean([np.abs(change).mean() for *_, change, _ in samples]))
    print(
        f"{len(samples)} frame pairs; change of the bare table around the arm, mean abs error without shadows: "
        f"{unshaded_error:.2f} grey levels",
        flush=True,
    )
    # Which way the light leans has several local optima (a shadow on the wrong side is as bad from
    # either side), so look all the way round before refining.
    start = np.array([np.clip(lighting[k], *BOUNDS[k]) for k in FITTED], dtype=float)
    best = (error(start), start)
    for lean in (20.0, 35.0, 50.0, 62.0):
        for heading in np.arange(0.0, 360.0, 30.0):
            for ambient in (0.5, 0.75):
                trial = np.array([lean, heading, 8.0, ambient, 0.025])
                score = error(trial)
                if score < best[0]:
                    best = (score, trial)
    print(
        f"coarse search: {best[0]:.2f} at lean {best[1][0]:.0f} deg, heading {best[1][1]:.0f} deg, "
        f"ambient {best[1][3]:.2f}",
        flush=True,
    )
    result = minimize(
        error,
        best[1],
        method="Nelder-Mead",
        options={
            "maxiter": 260,
            "xatol": 0.02,
            "fatol": 0.0005,
            "initial_simplex": np.vstack([best[1], best[1] + np.diag([6.0, 12.0, 5.0, 0.1, 0.012])]),
        },
    )
    fitted = {**lighting, **{k: float(v) for k, v in zip(FITTED, result.x, strict=True)}}
    fitted["heading_deg"] %= 360.0
    fitted["notes"] = {
        "method": "light cluster fitted to how the arm's shadow moves between frame pairs of the overhead footage",
        "frame_pairs": len(samples),
        "table_change_error_grey_levels_no_shadows": round(unshaded_error, 3),
        "table_change_error_grey_levels": round(float(result.fun), 3),
    }
    (RESULTS / "lighting.json").write_text(json.dumps(fitted, indent=2) + "\n")
    print(f"after: {result.fun:.2f} grey levels  ->  " + ", ".join(f"{k} {fitted[k]:.3g}" for k in FITTED))
    print(f"saved {RESULTS / 'lighting.json'}")
    env.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
