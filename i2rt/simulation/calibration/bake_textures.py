"""Photograph the real room onto the simulated one: ``assets/textures/*.png``.

Each camera's footage is re-projected onto the surfaces of ``room.py`` and stored as their texture,
with the arm, the stand-in outlet, the plug and the cardboard box removed:

* the overhead camera never moves, so its static view is one picture -- the per-pixel median over
  the dataset of the frames in which the simulated arm does not cover that pixel -- laid on the
  table plane;
* the wrist camera is carried all over the workspace, so each surface (the bench top, the sheet
  behind the bench) is the per-texel median of what hundreds of still frames saw there, every frame
  placed by the arm's forward kinematics and the calibrated camera pose. Where no frame looked, the
  texture fades to the surface's plain colour;
* the table top has no detail and its sheen moves with the camera, so only its colour is measured;
  the floor is barely ever in view, so its carpet is synthesised in the real one's two colours.

Whatever only passes over a spot some of the time (the arm, the box, a hand) falls out of a median;
the outlet never moves, so it is masked in every frame and the small patch nothing ever saw behind
it is filled in from the table around it.

    python -m i2rt.simulation.calibration.bake_textures
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tyro

from i2rt.simulation import room
from i2rt.simulation.calibration.common import (
    ASSETS,
    RESULTS,
    RobotMasks,
    bilinear,
    box_hull,
    debug_path,
    fill_smooth,
    load_camera,
    neutral,
    photograph,
    wrist_views,
)
from i2rt.simulation.cameras import PinholeCamera
from i2rt.simulation.dataset import DEFAULT_DATASET, Episode, load_episodes, select_still_frames

TEXTURES = ASSETS / "textures"
OUTLET_SURROUNDINGS = 0.12  # [m] how far around the stand-in outlet's foot its tape and its shadow are looked for


@dataclass
class Args:
    dataset: Path = DEFAULT_DATASET
    overhead_frames_per_episode: int = 10
    wrist_frames: int = 1400
    """Still wrist frames to fuse, spread over the gripper poses of the whole dataset."""
    only: tuple[str, ...] = ()
    """Bake only these (``overhead_view``, ``wrist_bench``, ``wrist_back``, ``colours``, ``floor_carpet``); all when empty."""


def _fill(image: np.ndarray, holes: np.ndarray, radius: int = 6) -> np.ndarray:
    """Fill ``holes`` from their surroundings (smooth surfaces only: this invents no detail)."""
    if not holes.any():
        return image
    return cv2.inpaint(image, holes.astype(np.uint8), radius, cv2.INPAINT_TELEA)


def _blurred(image: np.ndarray, weight: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Weighted Gaussian average of ``image`` (the weights' own blur comes back too)."""
    weight = weight.astype(np.float32)
    share = cv2.GaussianBlur(weight, (0, 0), sigma)
    total = cv2.GaussianBlur(image.astype(np.float32) * weight[..., None], (0, 0), sigma)
    return total / np.maximum(share, 1e-4)[..., None], share


def settle(texture: np.ndarray, trusted: np.ndarray, fallback: np.ndarray, reach: float) -> np.ndarray:
    """Finish a photographed texture: keep what was really seen, and make the rest unobtrusive.

    Texels that are not ``trusted`` take the soft average of the trusted ones within ``reach``
    texels, fading to the plain ``fallback`` colour where there are none -- a surface nobody
    photographed should look like more of the same, not like a guess.
    """
    soft, share = _blurred(texture, trusted, reach)
    nearby = np.clip(share / 0.35, 0.0, 1.0)[..., None]
    soft = soft * nearby + np.asarray(fallback, np.float32) * (1.0 - nearby)
    inner = np.clip(2.0 * cv2.GaussianBlur(trusted.astype(np.float32), (0, 0), 4.0) - 1.0, 0.0, 1.0)[..., None]
    return np.clip(inner * texture + (1.0 - inner) * soft, 0, 255).astype(np.uint8)


def carpet(size: int = 768, seed: int = 0) -> np.ndarray:
    """A tileable carpet texture (BGR) in the real carpet's two colours: the pattern itself is made up."""
    colour, fleck = (np.array(c[::-1]) * 255.0 for c in (room.CARPET_COLOUR, room.CARPET_FLECK))
    rng = np.random.default_rng(seed)
    fy, fx = np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size), indexing="ij")
    feature = room.CARPET_TILE / size / 0.045  # cycles per texel of ~4.5 cm flecks
    pattern = np.zeros((size, size))
    for stretch in ((1.0, 2.5), (2.5, 1.0)):  # flecks run along both weave directions
        band = np.exp(-(((np.hypot(fx * stretch[0], fy * stretch[1]) - feature) / (0.6 * feature)) ** 2))
        layer = np.fft.ifft2(np.fft.fft2(rng.normal(size=(size, size))) * band).real  # periodic: it tiles
        pattern = np.maximum(pattern, layer / layer.std())
    flecks = np.clip((pattern - 0.9) / 1.2, 0.0, 1.0)[..., None]
    grain = rng.normal(0.0, 2.0, (size, size, 1))
    return np.clip(colour * (1 - flecks) + fleck * flecks + grain, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------
# Overhead camera
# ---------------------------------------------------------------------------------------------------


def overhead_background(
    episodes: list[Episode], camera: PinholeCamera, masks: RobotMasks, per_episode: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """The overhead camera's view with the arm removed (BGR), and the pixels no frame ever showed."""
    rng = np.random.default_rng(seed)
    frames, hidden = [], []
    for episode in episodes:
        for t in rng.choice(len(episode), size=min(per_episode, len(episode)), replace=False):
            frames.append(episode.image(camera.name, int(t)))
            hidden.append(masks.mask(camera.name, episode.state[int(t)], grow=10))
    stack = np.stack(frames).astype(np.float32)
    stack[np.stack(hidden)] = np.nan
    unseen = np.isnan(stack[..., 0]).mean(axis=0) > 0.97
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # pixels the arm always covers are all-NaN
        median = np.nanmedian(stack, axis=0)
        # The table is grey; the cardboard box, the plug and hands are warm. Where the box stood in a
        # large share of the episodes a plain median keeps its ghost, so take the median again over
        # the neutral samples alone wherever enough of them exist.
        on_table = neutral(median)
        stack[~neutral(np.nan_to_num(stack))] = np.nan
        enough = (~np.isnan(stack[..., 0])).sum(axis=0) >= 12
        filtered = np.nanmedian(stack, axis=0)
    median = np.where((on_table & enough)[..., None], filtered, median)
    return np.nan_to_num(median).astype(np.uint8), unseen


def outlet_in_overhead(image: np.ndarray, camera: PinholeCamera) -> np.ndarray:
    """Pixels of the overhead view that show the stand-in outlet: the box, its tape and its shadow.

    ``image`` is the view with everything that moves already taken out, so the plug is not in it,
    and the box alone is low. It is found by its colours, inside the part of the view its
    surroundings take up -- not by ``room.OUTLET_VOLUME``, which is tall enough for a plug standing
    in it and from this camera reaches back to the arm's base.

    Its shadow is looked for beside it and in front of it only. Behind it, towards the arm, the
    table is darker too, but that is the arm's doing -- it stands over that strip in most frames --
    and belongs in the picture: taking it for the outlet's shadow wipes it out all the way to the
    base plate.
    """
    (x0, x1), (y0, y1), (z0, _) = room.OUTLET_VOLUME
    reach = OUTLET_SURROUNDINGS
    here, origin = np.eye(3), np.zeros(3)
    around = ((x0 - reach, x1 + reach), (y0 - reach, y1 + reach), (z0, z0 + room.OUTLET_BOX_HEIGHT))
    near = box_hull(camera, around, origin, here)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    colourful = ((hsv[..., 1] > 55) & near).astype(np.uint8)  # blue tape, cardboard, the green board
    solid = cv2.morphologyEx(colourful, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  # the socket's pale face
    # One piece: the box with its tape. (The arm's status light glows green at the edge of the search.)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid)
    if count < 2:  # nothing colourful there: a recording without the outlet
        return np.zeros(image.shape[:2], bool)
    solid = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    solid = cv2.dilate(solid, np.ones((9, 9), np.uint8)) > 0
    # The box's shadow: darker than the table's own smooth shading, and touching the box.
    in_front = box_hull(camera, ((x0, x1 + reach), (y0 - reach, y1 + reach), (z0, z0 + 1e-3)), origin, here)
    shading = fill_smooth(image, near)
    darker = cv2.cvtColor(shading, cv2.COLOR_BGR2GRAY).astype(np.float32) - cv2.GaussianBlur(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2.0
    )
    shadow = cv2.morphologyEx(((darker > 2.5) & in_front).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, labels = cv2.connectedComponents(((shadow > 0) | solid).astype(np.uint8))
    touching = np.unique(labels[solid])
    mask = np.isin(labels, touching[touching > 0])
    return cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0


def bake_overhead(episodes: list[Episode], masks: RobotMasks, per_episode: int) -> None:
    camera = load_camera("overhead")
    background, unseen = overhead_background(episodes, camera, masks, per_episode)
    cv2.imwrite(str(debug_path("overhead_background_raw.png")), background)
    outlet = outlet_in_overhead(background, camera)
    clean = fill_smooth(_fill(background, unseen & ~outlet, radius=5), outlet)
    cv2.imwrite(str(debug_path("overhead_background.png")), clean)
    holes = unseen | outlet
    sheet = room.overhead_sheet()
    points = sheet.points(room.OVERHEAD_RESOLUTION)
    uvz = camera.project(points.reshape(-1, 3))
    # Texels outside the camera's frame repeat its border, so a slightly moved camera still sees table.
    u = np.clip(uvz[:, 0], 0, camera.width - 1)
    v = np.clip(uvz[:, 1], 0, camera.height - 1)
    texture = bilinear(clean, u, v).reshape(points.shape)
    cv2.imwrite(str(TEXTURES / "overhead_view.png"), np.clip(texture, 0, 255).astype(np.uint8))
    print(f"overhead_view: {texture.shape[1]}x{texture.shape[0]} px, {holes.mean():.1%} of the view filled in")


# ---------------------------------------------------------------------------------------------------
# Wrist camera
# ---------------------------------------------------------------------------------------------------


def bake_wrist(episodes: list[Episode], masks: RobotMasks, count: int, only: tuple[str, ...]) -> dict:
    camera = load_camera("right_wrist")
    frames = select_still_frames(episodes, count)
    views = wrist_views(episodes, frames, camera, masks, painted_out=room.OUTLET_VOLUME)
    sheets = room.wrist_sheets()
    surfaces = (room.table_top(), *sheets.values())  # everything that can stand between the camera and a sheet
    colours = {}
    for name, sheet in sheets.items():
        if only and f"wrist_{name}" not in only:
            continue
        resolution = room.WRIST_RESOLUTION[name]
        occluders = tuple(other for other in surfaces if other is not sheet)
        texture, seen, _ = photograph(sheet, resolution, camera, views, occluders=occluders, max_distance=4.0)
        cv2.imwrite(str(debug_path(f"wrist_{name}_raw.png")), texture)
        below_bench = sheet.points(resolution)[..., 2] < room.BENCH_Z
        # Nothing below the bench top, where the bench itself is in the way.
        if name == "back":
            # The sheet behind the bench stands in for a whole room, and no part of it is looked at
            # often (by 19 views at most), so two views are enough -- but only inside the one solid
            # region they add up to. The slivers that single frames' edges leave all over the rest
            # of the sheet are opened away: they are glimpses, not a picture.
            trusted = (seen >= 2) & ~below_bench
            trusted = cv2.morphologyEx(trusted.astype(np.uint8), cv2.MORPH_OPEN, np.ones((13, 13), np.uint8))
            _, labels, stats, _ = cv2.connectedComponentsWithStats(trusted)
            trusted = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        else:
            trusted = (seen >= 3) & ~below_bench
            trusted = cv2.morphologyEx(trusted.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            # Stray glimpses (a few texels seen through a gap) are not worth keeping.
            _, labels, stats, _ = cv2.connectedComponentsWithStats(trusted)
            enough = stats[:, cv2.CC_STAT_AREA] * resolution**2 > 0.03
            enough[0] = False
            trusted = enough[labels]
        if name == "back":
            # Wall above the bench, shade below it.
            colour = np.where(below_bench[..., None], room.UNDER_BENCH_COLOUR[::-1], room.WALL_COLOUR[::-1]) * 255.0
        else:
            colour = np.median(texture[trusted], axis=0)
            colours[name] = [float(c) / 255.0 for c in colour[::-1]]
        texture = settle(texture, trusted, colour, 0.06 / resolution)
        cv2.imwrite(str(TEXTURES / f"wrist_{name}.png"), texture)
        print(f"wrist_{name}: {texture.shape[1]}x{texture.shape[0]} px, {trusted.mean():.0%} photographed")
    if not only or "colours" in only:
        colours.update(measure_table(camera, views))
    return colours


def measure_table(camera: PinholeCamera, views: list) -> dict:
    """The table top's colour as the wrist camera sees it, away from anything lying on it."""
    texture, seen, _ = photograph(
        room.table_top(), room.WRIST_RESOLUTION["table"], camera, views, accept=neutral, max_distance=1.2
    )
    cv2.imwrite(str(debug_path("wrist_table_raw.png")), texture)
    samples = texture[seen >= 6].astype(np.float32)
    grey = samples.mean(axis=1)
    low, high = np.percentile(grey, [10, 90])
    colour = np.median(samples[(grey > low) & (grey < high)], axis=0)  # not a cable, not a highlight
    print(f"table: colour {np.round(colour[::-1]).tolist()} (RGB)")
    return {"table": [float(c) / 255.0 for c in colour[::-1]]}


def main(args: Args) -> None:
    TEXTURES.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(args.dataset)
    masks = RobotMasks()
    if not args.only or "overhead_view" in args.only:
        bake_overhead(episodes, masks, args.overhead_frames_per_episode)
    colours = bake_wrist(episodes, masks, args.wrist_frames, args.only)
    masks.close()
    if not args.only or "floor_carpet" in args.only:
        cv2.imwrite(str(TEXTURES / "floor_carpet.png"), carpet())
    if colours:
        # Plain colours for the solid furniture under the photographs (what shows on faces no photograph covers).
        path = RESULTS / "room_colours.json"
        known = json.loads(path.read_text()) if path.is_file() else {}
        known = {name: colour for name, colour in known.items() if name in ("table", "bench")}
        path.write_text(json.dumps({**known, **colours}, indent=2) + "\n")


if __name__ == "__main__":
    main(tyro.cli(Args))
