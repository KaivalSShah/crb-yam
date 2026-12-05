"""Measure what each camera's lens, sensor and image pipeline do to the picture.

Everything is read off the recorded footage and stored in ``results/image_models.json``, from where
``rendering.ImageModel`` applies it to every simulated frame:

* ``noise_sigma`` -- the fine grain of a flat patch of table. The simulation is given the amount
  of noise that makes the same patch of its own frames as grainy.
* ``sharpen`` / ``blur_sigma`` (overhead) -- how steep the arm's outline against the table is.
  Webcams sharpen; the setting that makes simulated outlines as steep as recorded ones is kept.
* ``defocus`` (wrist) -- the wrist camera's lens is fixed-focus and set for the room, so the
  fingers a few centimetres in front of it are soft. The amount of blur per dioptre is the one
  that makes the simulated fingers' outlines as soft as the recorded ones.
* ``flicker`` -- how much overall brightness jumps from one frame to the next while nothing moves.
* ``latency`` -- how stale a frame is relative to the joint reading saved with it. While the arm
  moves the frame shows it where it *was*; the scene is rendered at joint states a little earlier
  and later, and the lag at which the render fits the frame best is the camera's latency.
* ``jpeg_quality`` -- the recorder's (``i2rt/robot_learning/episode_recorder.py``).

    python -m i2rt.simulation.calibration.image_model
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tyro

from i2rt.simulation.calibration.common import RESULTS, load_camera, neutral
from i2rt.simulation.calibration.overhead_camera import REGION, SilhouetteScore, dark_mask
from i2rt.simulation.dataset import DEFAULT_DATASET, Episode, load_episodes, median_frame, select_still_frames
from i2rt.simulation.env import EnvConfig, YamStationEnv
from i2rt.simulation.rendering import CameraRenderer

JPEG_QUALITY = 95
OFFSETS = np.arange(-0.16, 0.061, 0.02)  # seconds; negative: the frame shows the arm where it was earlier
TABLE_GEOM = {"overhead": "overhead_view_photo", "right_wrist": "table"}
WRIST_FOCUS_DIOPTRE = 1.0  # focused about a metre away: the bench is sharp, the fingers are not
SHARPNESS_SETTINGS = [
    (1.2, 0.0),
    (0.9, 0.0),
    (0.6, 0.0),
    (0.3, 0.0),
    (0.0, 0.0),
    (0.0, 0.2),
    (0.0, 0.4),
    (0.0, 0.6),
    (0.0, 0.8),
    (0.0, 1.0),
]
DEFOCUS_SETTINGS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]


@dataclass
class Args:
    dataset: Path = DEFAULT_DATASET
    frames: int = 40
    """Still frames per camera for noise and sharpness."""
    fast_per_episode: int = 3
    """Fastest-moving frames taken from each episode for the latency."""


def _grey(image: np.ndarray) -> np.ndarray:
    return image.astype(np.float32).mean(axis=2)


def grain(grey: np.ndarray, flat: np.ndarray) -> float:
    """Robust standard deviation of the picture's finest detail over the ``flat`` pixels."""
    residual = (grey - cv2.GaussianBlur(grey, (0, 0), 1.2))[flat]
    return float(1.4826 * np.median(np.abs(residual - np.median(residual))))


def flat_table(real: np.ndarray, seg: np.ndarray, table: int) -> np.ndarray:
    """Pixels of a real frame (BGR) that show bare, evenly shaded table and nothing else."""
    grey = cv2.GaussianBlur(_grey(real), (0, 0), 2.0)
    spread = cv2.dilate(grey, np.ones((9, 9), np.uint8)) - cv2.erode(grey, np.ones((9, 9), np.uint8))
    bare = cv2.erode(((seg == table) & neutral(real)).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    return bare & (spread < 8)


def edge_steepness(grey: np.ndarray, boundary: np.ndarray, reach: int) -> np.ndarray:
    """For each ``boundary`` pixel: steepest gradient nearby, relative to the contrast across the edge.

    An ideal step blurred to width sigma has a peak gradient of contrast / (sigma * sqrt(2 pi)), so
    this is the inverse of the edge's softness. ``reach`` (px) is how far from the boundary the real
    edge may lie.
    """
    smooth = cv2.GaussianBlur(grey, (0, 0), 0.6)
    gx, gy = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=0.125), cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=0.125)
    window = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    steepest = cv2.dilate(np.hypot(gx, gy), window)
    wide = np.ones((4 * reach + 5, 4 * reach + 5), np.uint8)
    contrast = cv2.dilate(smooth, wide) - cv2.erode(smooth, wide)
    keep = boundary & (contrast > 30)
    return steepest[keep] / contrast[keep]


def fastest_frames(episodes: list[Episode], per_episode: int, minimum: float = 0.5) -> list[tuple[Episode, int]]:
    """Frames at which the arm moved fastest [rad/s], a few per episode and well apart."""
    picks = []
    for episode in episodes:
        s, t = episode.state, episode.timestamp
        speed = np.abs(s[2:, :6] - s[:-2, :6]).max(axis=1) / np.maximum(t[2:] - t[:-2], 1e-3)
        taken: list[int] = []
        for index in np.argsort(-speed):
            frame = int(index) + 1
            if speed[index] < minimum or len(taken) >= per_episode:
                break
            if 8 <= frame < len(episode) - 8 and all(abs(frame - other) > 20 for other in taken):
                taken.append(frame)
        picks += [(episode, frame) for frame in taken]
    return picks


def best_lag(scores: list[float]) -> float:
    """Lag [s] at the minimum of a parabola through the scores around their smallest."""
    i = int(np.clip(np.argmin(scores), 1, len(scores) - 2))
    a, b, _ = np.polyfit(OFFSETS[i - 1 : i + 2], scores[i - 1 : i + 2], 2)
    return float(b / (2 * a)) if a > 0 else float(-OFFSETS[i])  # minus the vertex: positive = the frame is older


def _edges(grey: np.ndarray) -> np.ndarray:
    small = cv2.GaussianBlur(cv2.resize(grey, (320, 240), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    return np.hypot(cv2.Sobel(small, cv2.CV_32F, 1, 0), cv2.Sobel(small, cv2.CV_32F, 0, 1))


def measure_still(camera: str, episodes: list[Episode], count: int) -> dict:
    """Noise, sharpness / defocus and flicker of one camera, from frames in which the arm is at rest."""
    env = YamStationEnv(EnvConfig(cameras=(camera,)))
    renderer: CameraRenderer = env.renderer(camera)
    model = renderer.image_model
    model.noise_sigma, model.flicker, model.blur_sigma, model.sharpen, model.defocus = 0.0, 0.0, 0.0, 0.0, 0.0
    model.focus_dioptre = WRIST_FOCUS_DIOPTRE if camera == "right_wrist" else 0.0
    model.jpeg_quality = JPEG_QUALITY
    table = env.model.geom(TABLE_GEOM[camera]).id
    robot = env.model.geom_bodyid > 0
    fingers = np.isin(env.model.geom_bodyid, [env.model.body(name).id for name in ("tip_left", "tip_right")])
    region = np.ones((480, 640), np.uint8)
    if camera == "overhead":
        region[:] = 0
        cv2.fillPoly(region, [REGION], 1)
    reach = 5 if camera == "overhead" else 4

    frames = []
    for e, t in select_still_frames(episodes, count, seed=4, gripper_open=camera == "right_wrist"):
        env.reset(episodes[e].state[t], images=False)
        seg = renderer.render_segmentation(env.data)
        part = (fingers if camera == "right_wrist" else robot)[np.clip(seg, 0, len(robot) - 1)] & (seg >= 0)
        boundary = (cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0) & (
            region > 0
        )
        boundary[:6], boundary[-6:], boundary[:, :6], boundary[:, -6:] = False, False, False, False
        real = episodes[e].image(camera, t)
        frames.append((episodes[e].state[t], real, flat_table(real, seg, table), boundary))

    def simulated(noise: bool) -> list[np.ndarray]:
        out = []
        for state, _, _, _ in frames:
            env.reset(state, images=False)
            out.append(_grey(renderer.render(env.data, noise=noise)))
        return out

    result: dict = {"jpeg_quality": JPEG_QUALITY}
    # ---- sharpness of outlines -------------------------------------------------------------------
    real_steep = np.median(np.concatenate([edge_steepness(_grey(real), b, reach) for _, real, _, b in frames]))
    settings = DEFOCUS_SETTINGS if camera == "right_wrist" else SHARPNESS_SETTINGS
    scores = []
    for setting in settings:
        if camera == "right_wrist":
            model.defocus = setting
        else:
            model.blur_sigma, model.sharpen = setting
        sims = simulated(noise=False)
        steep = np.median(np.concatenate([edge_steepness(s, f[3], reach) for s, f in zip(sims, frames, strict=True)]))
        scores.append(abs(float(steep) - float(real_steep)))
    chosen = settings[int(np.argmin(scores))]
    if camera == "right_wrist":
        model.defocus = chosen
        result.update(focus_dioptre=WRIST_FOCUS_DIOPTRE, defocus=chosen)
        print(f"[{camera}] finger outlines: steepness {real_steep:.3f}; defocus {chosen} px per dioptre matches")
    else:
        model.blur_sigma, model.sharpen = chosen
        result.update(blur_sigma=chosen[0], sharpen=chosen[1])
        print(f"[{camera}] arm outline: steepness {real_steep:.3f}; blur {chosen[0]}, sharpen {chosen[1]} matches")

    # ---- grain -----------------------------------------------------------------------------------
    real_grain = np.median([grain(_grey(real), flat) for _, real, flat, _ in frames if flat.sum() > 2000])
    levels = []
    for sigma in (0.0, 3.0):
        model.noise_sigma = sigma
        sims = simulated(noise=True)
        levels.append(np.median([grain(s, f[2]) for s, f in zip(sims, frames, strict=True) if f[2].sum() > 2000]))
    per_sigma = np.sqrt(max(levels[1] ** 2 - levels[0] ** 2, 1e-6)) / 3.0
    model.noise_sigma = float(np.sqrt(max(real_grain**2 - levels[0] ** 2, 0.0)) / per_sigma)
    result["noise_sigma"] = round(model.noise_sigma, 2)
    print(
        f"[{camera}] grain of bare table: {real_grain:.2f} grey levels (render alone {levels[0]:.2f}) -> noise {model.noise_sigma:.2f}"
    )
    env.close()

    # ---- flicker: brightness jumps between consecutive frames while the arm is at rest ------------
    jumps = []
    for episode in episodes[::6]:
        s = episode.state
        still = np.flatnonzero(np.abs(s[1:, :6] - s[:-1, :6]).max(axis=1) < 1e-3)[:40]
        for t in still:
            a, b = (_grey(episode.image(camera, int(k)))[240:, :] for k in (t, t + 1))
            jumps.append((b.mean() - a.mean()) / max(a.mean(), 1.0))
    result["flicker"] = (
        round(float(1.4826 * np.median(np.abs(jumps - np.median(jumps))) / np.sqrt(2.0)), 4) if jumps else 0.0
    )
    print(f"[{camera}] flicker: {result['flicker']:.4f} of brightness, frame to frame ({len(jumps)} pairs)")
    return result


def overhead_latency(episodes: list[Episode], picks: list[tuple[Episode, int]]) -> tuple[float, list[float]]:
    """From the arm's own outline against the table."""
    camera = load_camera("overhead")
    background = median_frame(episodes, "overhead").astype(np.float32).mean(axis=2)
    masks = [dark_mask(episode.image("overhead", frame), background) for episode, frame in picks]
    scores = []
    for offset in OFFSETS:
        frames = [(ep.state_at(frame, offset), mask) for (ep, frame), mask in zip(picks, masks, strict=True)]
        score = SilhouetteScore(frames, scale=0.5)
        scores.append(score(camera))
        score.close()
    return best_lag(scores), scores


def wrist_latency(picks: list[tuple[Episode, int]]) -> tuple[float, list[float]]:
    """From the room sweeping past: the fingers ride with the camera and say nothing.

    The simulated room is a photograph of the real one, so its edges (the bench's front, the
    partition, the table's far side) line up with the frame's when the camera is where it was at
    the moment of exposure.
    """
    env = YamStationEnv(EnvConfig(cameras=("right_wrist",)))
    renderer = env.renderer("right_wrist")
    robot = env.model.geom_bodyid > 0
    real_edges = [_edges(_grey(episode.image("right_wrist", frame))) for episode, frame in picks]
    scores = []
    for offset in OFFSETS:
        total = []
        for (episode, frame), real in zip(picks, real_edges, strict=True):
            env.reset(episode.state_at(frame, offset), images=False)
            seg = renderer.render_segmentation(env.data, size=(320, 240))
            away = (
                cv2.erode(
                    (~((seg >= 0) & robot[np.clip(seg, 0, len(robot) - 1)])).astype(np.uint8),
                    np.ones((9, 9), np.uint8),
                )
                > 0
            )
            sim = _edges(_grey(renderer.render(env.data, noise=False)))
            if away.sum() < 5000 or sim[away].std() < 1e-3:
                continue
            total.append(1.0 - float(np.corrcoef(sim[away], real[away])[0, 1]))
        scores.append(float(np.mean(total)))
    env.close()
    return best_lag(scores), scores


def main(args: Args) -> None:
    episodes = load_episodes(args.dataset)
    result = {camera: measure_still(camera, episodes, args.frames) for camera in ("overhead", "right_wrist")}
    picks = fastest_frames(episodes, args.fast_per_episode)
    for camera, (lag, scores) in (
        ("overhead", overhead_latency(episodes, picks)),
        ("right_wrist", wrist_latency(picks)),
    ):
        result[camera]["latency"] = round(float(np.clip(lag, 0.0, 0.2)), 3)
        curve = ", ".join(f"{-o * 1e3:.0f} ms {s:.3f}" for o, s in zip(OFFSETS, scores, strict=True))
        print(f"[{camera}] {len(picks)} fast frames; mismatch by lag: {curve}\n[{camera}] latency {lag * 1e3:.0f} ms")
    result["notes"] = (
        "Measured from the recorded footage by calibration/image_model.py: noise_sigma from the grain of bare "
        "table, sharpen / blur_sigma / defocus from the steepness of the arm's outlines, flicker from "
        "frame-to-frame brightness at rest, latency from the fastest-moving frames."
    )
    (RESULTS / "image_models.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved {RESULTS / 'image_models.json'}")


if __name__ == "__main__":
    main(tyro.cli(Args))
