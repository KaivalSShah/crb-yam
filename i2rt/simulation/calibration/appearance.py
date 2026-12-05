"""Match the simulated arm's paints to what each real camera recorded.

For a set of recorded frames the arm is posed as it was and rendered through a calibrated camera
together with a map of which material each pixel shows. Wherever a material is visible, away from
its edges, the simulated and the real pixel are two readings of the same surface -- provided the
real frame shows the arm there too, which is checked by colour (the plug, the cardboard box and a
hand are none of the arm's colours). Each material's colour is scaled until the medians agree, and
its gloss until the bright end of its range does: the black housings are satin and their upward
faces catch the ceiling lights.

Run per camera, because each camera has its own colour response and exposure.

    python -m i2rt.simulation.calibration.appearance
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tyro

from i2rt.simulation.calibration.common import RESULTS
from i2rt.simulation.dataset import DEFAULT_DATASET, load_episodes, select_still_frames
from i2rt.simulation.env import EnvConfig, YamStationEnv

# Materials whose paint is fitted, per camera. The wrist camera sees nothing of the arm but its
# fingers; the overhead camera's table is a photograph, the wrist camera's is paint.
FITTED = {
    "overhead": ("robot_black", "robot_finger", "camera_bracket"),
    "right_wrist": ("robot_finger", "table_top", "partition_white", "partition_pane_mat"),
}
# Painted matte. The table's gloss is not a property of its paint here but a measured map of what
# it mirrors (calibration/sheen.py), which the renderer adds on top; the partition has none to speak of.
MATTE = {"right_wrist": ("table_top", "partition_white", "partition_pane_mat")}
WHITE = ("partition_white",)
# Wire-mesh glass: its colour is whatever shows through it, bright or dark, so only vivid pixels
# (the plug or the box held in front of it) are left out.
SEE_THROUGH = ("partition_pane_mat",)


@dataclass
class Args:
    dataset: Path = DEFAULT_DATASET
    frames: int = 80
    passes: int = 6
    """Each pass rescales every paint once; colour and gloss settle together within a few."""


def is_material(name: str, image: np.ndarray) -> np.ndarray:
    """Where a real frame (RGB) could be showing ``name``: dark for the dark parts, bluish for the bracket."""
    rgb = image.astype(np.float32)
    spread = rgb.max(axis=2) - rgb.min(axis=2)
    if name == "camera_bracket":
        return (rgb[..., 2] - rgb[..., 0] > 15) & (rgb.mean(axis=2) > 60)
    if name in WHITE:
        return (rgb.min(axis=2) > 110) & (spread < 50)
    if name in SEE_THROUGH:
        return spread < 60
    return (rgb.max(axis=2) < 125) & (spread < 40)


def main(args: Args) -> None:
    episodes = load_episodes(args.dataset)
    chosen = select_still_frames(episodes, args.frames, seed=2)
    path = RESULTS / "appearance.json"
    result = json.loads(path.read_text()) if path.is_file() else {}
    for camera, materials in FITTED.items():
        for sweep in range(args.passes):
            env = YamStationEnv(EnvConfig(cameras=(camera,)))
            renderer = env.renderer(camera)
            # The table is painted to match as a matte surface; its sheen is measured afterwards as
            # what that leaves over (calibration/sheen.py), so it must not be in the picture here.
            renderer.sheen = None
            model = env.model
            material_of_geom = np.array([model.material(m).name if m >= 0 else "" for m in model.geom_matid] + [""])
            samples: dict[str, list] = {name: [] for name in materials}
            for e, t in chosen:
                env.reset(episodes[e].state[t], images=False)
                sim = renderer.render(env.data, noise=False).astype(np.float32)
                shown = material_of_geom[renderer.render_segmentation(env.data)]
                real = cv2.cvtColor(episodes[e].image(camera, t), cv2.COLOR_BGR2RGB)
                for name in materials:
                    inner = cv2.erode((shown == name).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                    inner &= is_material(name, real)
                    if inner.sum() >= 30:
                        samples[name].append((sim[inner], real[inner].astype(np.float32)))
            paints = result.setdefault(camera, {})
            report = []
            for name, pairs in samples.items():
                if len(pairs) < 3:
                    continue
                sim_px = np.concatenate([p[0] for p in pairs])
                real_px = np.concatenate([p[1] for p in pairs])
                material = model.material(name).id
                paint = paints.get(name) or {
                    "rgba": model.mat_rgba[material].tolist(),
                    "specular": float(model.mat_specular[material]),
                    "shininess": float(model.mat_shininess[material]),
                }
                sim_rgb, real_rgb = np.median(sim_px, axis=0), np.median(real_px, axis=0)
                # Saturated channels carry no ratio information: leave those as they are.
                gain = np.where((sim_rgb > 3) & (sim_rgb < 252), (real_rgb + 1.0) / (sim_rgb + 1.0), 1.0)
                rgb = np.clip(np.array(paint["rgba"][:3]) * np.clip(gain, 0.5, 2.0), 0.004, 1.6)
                # Gloss: how far the brightest tenth of the material stands above its median.
                sim_grey, real_grey = sim_px.mean(axis=1), real_px.mean(axis=1)
                sim_lift = np.percentile(sim_grey, 92) - np.median(sim_grey)
                real_lift = np.percentile(real_grey, 92) - np.median(real_grey)
                specular = float(
                    np.clip(paint["specular"] * np.clip((real_lift + 1.0) / (sim_lift + 1.0), 0.6, 1.6), 0.02, 3.0)
                )
                if name in MATTE.get(camera, ()):
                    specular = 0.0
                paints[name] = {
                    "rgba": [*(float(v) for v in rgb), 1.0],
                    "specular": specular,
                    "shininess": paint["shininess"],
                }
                report.append(
                    f"{name}: sim {sim_rgb.round(0).tolist()} real {real_rgb.round(0).tolist()}, "
                    f"bright end +{sim_lift:.0f} vs +{real_lift:.0f} ({len(sim_px)} px)"
                )
            path.write_text(json.dumps(result, indent=2) + "\n")
            env.close()
            print(f"[{camera}] pass {sweep + 1}\n  " + "\n  ".join(report), flush=True)
    print(f"saved {path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
