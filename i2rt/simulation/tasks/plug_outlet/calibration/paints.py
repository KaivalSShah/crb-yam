"""Match the paints of the task's objects to what each real camera recorded of them.

The objects are laid out as recorded episodes began and drawn through a calibrated camera together
with a map of which material each pixel shows. Where a material is drawn, away from its edges, and
the recorded frame shows that material's colour too, the two pixels are readings of one surface;
each material's paint is scaled until their medians agree. The plug's pink plastic is glossy -- the
face it turns to the ceiling lights is washed out nearly white in the overhead view -- so its paint
is matched on its darker pixels and its gloss raised until the bright ones agree too. Per camera,
because each has its own colour response and exposure: the overhead camera records the cardboard
far paler than the wrist camera does.

    python -m i2rt.simulation.tasks.plug_outlet.calibration.paints

Writes ``results/paints.json`` (what ``PlugOutlet.paints`` hands the station's renderers) and a
before/after sheet under ``outputs/``. Run it after ``measure``: it needs the objects in place.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tyro

from i2rt.simulation.dataset import Episode
from i2rt.simulation.env import EnvConfig, YamStationEnv
from i2rt.simulation.tasks.plug_outlet.calibration import footage
from i2rt.simulation.tasks.plug_outlet.task import PlugOutlet

TASK_ROOT = Path(__file__).resolve().parents[1]
RESULTS = TASK_ROOT / "calibration" / "results"
DEBUG = TASK_ROOT / "outputs" / "calibration"
MATERIALS = ("box_cardboard", "plug_pink", "plug_white", "outlet_tape", "outlet_green", "outlet_cardboard")
GLOSSY = ("plug_pink",)
GLOSS_SHININESS = 0.1  # a wide highlight: the lit face is washed out all over, not in one spot
FEWEST = 400  # pixels of a material, over all frames, below which a camera's paint for it is left alone


@dataclass
class Args:
    episodes: int = 16
    """Recorded episodes sampled per camera."""
    passes: int = 8
    """Each pass rescales every paint once; they settle within a few."""


def shows(material: str, image: np.ndarray, camera: str) -> np.ndarray:
    """Where a recorded frame (BGR) is the colour ``material`` could be -- not the arm, a hand or a shadow's edge."""
    if "cardboard" in material:
        return footage.cardboard(image, camera)
    if material == "plug_pink":
        return footage.plug_pink(image, camera)
    if material == "outlet_tape":
        return footage.tape_blue(image)
    if material == "outlet_green":
        return footage.outlet_green(image, camera)
    _, saturation, value = footage.hsv(image)  # the plug's white cap
    return (saturation < 45) & (value > 165)


def _frames(episode: Episode, camera: str) -> list[int]:
    """Frames of an episode in which ``camera`` sees the objects where they started."""
    if camera == "overhead":
        return [0]
    return [int(frame) for frame in footage.frames_before_the_grasp(episode, 4, margin=10)]


def _samples(env: YamStationEnv, camera: str, episodes: list[Episode]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per material: the simulated and the recorded colours (RGB) of every pixel that shows it in both."""
    model = env.model
    material_of_geom = np.array([model.material(i).name if i >= 0 else "" for i in model.geom_matid])
    latency = env.renderer(camera).image_model.latency
    drawn, recorded = {name: [] for name in MATERIALS}, {name: [] for name in MATERIALS}
    for episode in episodes:
        for frame in _frames(episode, camera):
            env.reset(episode.state_at(frame, -latency), images=False, episode=episode)
            image = env.render(camera, noise=False)
            geoms = env.renderer(camera).render_segmentation(env.data)
            real = episode.image(camera, frame)
            for name in MATERIALS:
                ids = np.flatnonzero(material_of_geom == name)
                inside = cv2.erode(np.isin(geoms, ids).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                both = inside & shows(name, real, camera)
                drawn[name].append(image[both])
                recorded[name].append(real[both][:, ::-1])
    return {name: (np.concatenate(drawn[name]), np.concatenate(recorded[name])) for name in MATERIALS}


def _sheet(env: YamStationEnv, camera: str, episodes: list[Episode]) -> np.ndarray:
    """Recorded frame over simulated frame, for a few episodes side by side."""
    latency = env.renderer(camera).image_model.latency
    columns = []
    for episode in episodes[:4]:
        frame = _frames(episode, camera)[-1]
        env.reset(episode.state_at(frame, -latency), images=False, episode=episode)
        columns.append(np.vstack([episode.image(camera, frame), env.render(camera, noise=False)[:, :, ::-1]]))
    return np.hstack(columns)


def main(args: Args) -> None:
    layouts = PlugOutlet().layouts
    episodes = [e for e in PlugOutlet().episodes() if e.name in layouts and footage.grasp_frame(e) is not None]
    episodes = episodes[:: max(len(episodes) // args.episodes, 1)][: args.episodes]
    result: dict[str, dict[str, dict]] = {}
    sheets = []
    for camera in ("overhead", "right_wrist"):
        paints: dict[str, dict] = {}
        for attempt in range(args.passes + 1):
            task = PlugOutlet()
            task.paints = lambda camera=camera, paints=paints: {camera: paints}  # this pass's, not the saved ones
            env = YamStationEnv(EnvConfig(cameras=(camera,)), task=task)
            if attempt == 0:  # start from the paints the objects are built with
                for name in MATERIALS:
                    material = env.model.material(name)
                    paints[name] = {
                        "rgba": [float(v) for v in material.rgba],
                        "specular": float(material.specular[0]),
                        "shininess": GLOSS_SHININESS if name in GLOSSY else float(material.shininess[0]),
                    }
                sheets.append(_sheet(env, camera, episodes))
            elif attempt == args.passes:
                sheets.append(_sheet(env, camera, episodes))
            report = []
            for name, (drawn, recorded) in _samples(env, camera, episodes).items():
                if len(drawn) < FEWEST:
                    report.append(f"{name}: too little in view")
                    continue
                # A glossy paint is matched where it is not lit up (its darker quarter); the others at their median.
                level = 25 if name in GLOSSY else 50
                ours, theirs = np.percentile(drawn, level, axis=0), np.percentile(recorded, level, axis=0)
                report.append(f"{name}: {np.abs(ours - theirs).max():.0f}")
                if name in GLOSSY:
                    lit = [
                        float(np.mean(np.percentile(c, 85, axis=0) - np.percentile(c, 25, axis=0)))
                        for c in (drawn, recorded)
                    ]
                    report[-1] += f" (lit faces {lit[0] - lit[1]:+.0f})"
                    if attempt < args.passes:
                        paints[name]["specular"] = float(
                            np.clip(paints[name]["specular"] + (lit[1] - lit[0]) / 150.0, 0.0, 1.5)
                        )
                if attempt < args.passes:
                    scale = np.clip(theirs / np.maximum(ours, 1.0), 0.5, 2.0)
                    paints[name]["rgba"][:3] = [
                        float(v) for v in np.clip(np.array(paints[name]["rgba"][:3]) * scale, 0.0, 1.5)
                    ]
            env.close()
            print(f"{camera}, pass {attempt}: grey levels apart -- " + ", ".join(report), flush=True)
        result[camera] = paints
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "paints.json").write_text(json.dumps(result, indent=2) + "\n")
    DEBUG.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DEBUG / "paints_before_after.jpg"), np.vstack(sheets), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {RESULTS / 'paints.json'} and {DEBUG / 'paints_before_after.jpg'} (per camera: before, then after)")


if __name__ == "__main__":
    main(tyro.cli(Args))
