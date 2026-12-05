"""Score the simulation against the recorded data: does it move, and look, like the real station?

Three measurements, each over the whole dataset:

* **replay** -- every episode's recorded commands are run open-loop through the simulated arm,
  starting from the episode's real first pose. Reported: how closely the simulated joints follow
  the real ones. Nothing but the commands comes from the recording.
* **alignment** -- how far the simulated arm's outline is from the real arm's in each camera, on
  frames the camera calibrations were not fitted to.
* **images** -- the arm is posed as it was at sampled recorded frames and rendered through both
  calibrated cameras; each render is compared with the real frame (mean absolute error in grey
  levels, and structural similarity, SSIM). The real frames also show the plug, the cardboard box
  and the taped-up outlet, which the simulation leaves out on purpose, so the scores are given
  twice: over the whole frame, and over the part of it that shows none of those.

    python -m i2rt.simulation.evaluate
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tyro

from i2rt.simulation.calibration import overhead_camera, wrist_camera
from i2rt.simulation.calibration.common import load_camera
from i2rt.simulation.dataset import (
    DEFAULT_DATASET,
    SIM_ROOT,
    load_episodes,
    median_frame,
    not_simulated,
    select_still_frames,
)
from i2rt.simulation.env import EnvConfig, YamStationEnv
from i2rt.simulation.replay import replay_actions

CAMERAS = ("overhead", "right_wrist")


@dataclass
class Args:
    dataset: Path = DEFAULT_DATASET
    frames_per_episode: int = 4
    out: Path = SIM_ROOT / "outputs" / "evaluation.json"
    sheet: Path | None = SIM_ROOT / "docs" / "real_vs_sim.jpg"
    """Write a contact sheet of real | simulated frame pairs here."""


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Structural similarity of two uint8 RGB images per pixel (grey, 11x11 Gaussian windows)."""
    x = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(z: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(z, (11, 11), 1.5)

    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    return ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))


def main(args: Args) -> None:
    episodes = load_episodes(args.dataset)
    report: dict = {"episodes": len(episodes), "frames": int(sum(len(e) for e in episodes))}

    # ---- replay ------------------------------------------------------------------------------------
    env = YamStationEnv(EnvConfig(cameras=()))
    errors = np.concatenate([replay_actions(env, episode).states - episode.state for episode in episodes])
    env.close()
    rms = np.sqrt((errors**2).mean(axis=0))
    report["replay"] = {
        "joint_tracking_rms_deg": [round(float(v), 3) for v in np.degrees(rms[:6])],
        "joint_tracking_p95_deg": [
            round(float(v), 3) for v in np.degrees(np.percentile(np.abs(errors[:, :6]), 95, axis=0))
        ],
        "gripper_tracking_rms": round(float(rms[6]), 4),
    }
    print(
        f"replay of {len(episodes)} episodes' commands: joint tracking rms [deg] {report['replay']['joint_tracking_rms_deg']}"
    )
    print(f"        95th percentile [deg] {report['replay']['joint_tracking_p95_deg']}, gripper rms {rms[6]:.3f}")

    # ---- alignment ---------------------------------------------------------------------------------
    # On frames the cameras were not calibrated on: both samplers favour the same frames whatever
    # their seed, so the calibrations' own are named and left out.
    background = median_frame(episodes, "overhead").astype(np.float32).mean(axis=2)
    fitted = select_still_frames(episodes, overhead_camera.Args.frames, max_move=0.02, stride=3)
    chosen = select_still_frames(episodes, 40, max_move=0.02, stride=3, seed=11, exclude=fitted)
    masks = [
        (episodes[e].state[t], overhead_camera.dark_mask(episodes[e].image("overhead", t), background))
        for e, t in chosen
    ]
    outline = overhead_camera.SilhouetteScore(masks, scale=1.0)
    fitted = wrist_camera.FingerFit.choose(episodes, wrist_camera.Args.finger_frames)
    fingers = wrist_camera.FingerFit(episodes, 40, seed=11, exclude=fitted)
    report["alignment"] = {
        "overhead_arm_outline_px": round(outline(load_camera("overhead")), 2),
        "wrist_finger_outline_px": round(fingers.outline_error(load_camera("right_wrist")), 2),
    }
    outline.close()
    fingers.silhouette.close()
    print(
        f"alignment: arm outline {report['alignment']['overhead_arm_outline_px']} px in the overhead view, "
        f"finger outline {report['alignment']['wrist_finger_outline_px']} px in the wrist view"
    )

    # ---- images ------------------------------------------------------------------------------------
    env = YamStationEnv(EnvConfig(cameras=CAMERAS))
    scores: dict[str, list] = {camera: [] for camera in CAMERAS}
    pairs: dict[str, list] = {camera: [] for camera in CAMERAS}
    for e, episode in enumerate(episodes):
        for k, frame in enumerate(np.linspace(0, len(episode) - 1, args.frames_per_episode).astype(int)):
            for camera in CAMERAS:
                env.reset(episode.state_at(int(frame), -env.renderer(camera).image_model.latency), images=False)
                sim = env.render(camera, noise=False)  # random noise can only lower a pixel-wise score
                real = cv2.cvtColor(episode.image(camera, int(frame)), cv2.COLOR_BGR2RGB)
                shared = ~not_simulated(real)
                difference = np.abs(sim.astype(np.float32) - real.astype(np.float32)).mean(axis=2)
                similarity = ssim_map(sim, real)
                scores[camera].append(
                    (
                        difference.mean(),
                        similarity.mean(),
                        difference[shared].mean(),
                        similarity[shared].mean(),
                        shared.mean(),
                    )
                )
                if e % 12 == 5 and k in (1, 2):
                    pairs[camera].append(np.hstack([real, sim]))
    env.close()
    report["images"] = {}
    for camera in CAMERAS:
        values = np.array(scores[camera])
        report["images"][camera] = {
            "frames": len(values),
            "mean_abs_error": round(float(values[:, 0].mean()), 2),
            "ssim": round(float(values[:, 1].mean()), 3),
            "mean_abs_error_simulated_part": round(float(values[:, 2].mean()), 2),
            "ssim_simulated_part": round(float(values[:, 3].mean()), 3),
            "simulated_part_of_frame": round(float(values[:, 4].mean()), 3),
        }
        r = report["images"][camera]
        print(
            f"images, {camera}: mean abs error {r['mean_abs_error']}/255 and SSIM {r['ssim']} over whole frames; "
            f"{r['mean_abs_error_simulated_part']}/255 and {r['ssim_simulated_part']} without the plug, box and outlet "
            f"({r['simulated_part_of_frame']:.0%} of the frame), {len(values)} frames"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")
    if args.sheet is not None:
        rows = [
            np.hstack([cv2.resize(pairs[camera][i], (640, 240), interpolation=cv2.INTER_AREA) for camera in CAMERAS])
            for i in range(min(len(pairs[c]) for c in CAMERAS))
        ]
        args.sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(args.sheet), cv2.cvtColor(np.vstack(rows[:8]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]
        )
        print(f"wrote {args.sheet}")


if __name__ == "__main__":
    main(tyro.cli(Args))
