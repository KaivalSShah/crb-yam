"""Measure the table's sheen as the wrist camera sees it.

The table top is satin: on top of its flat charcoal it mirrors a blurred image of the ceiling, and
that highlight slides across the table as the gripper moves. The same patch of table is twice as
bright from one pose as from another, so neither a paint nor a photograph can stand in for it.

What the highlight depends on is where a pixel's line of sight ends up overhead after bouncing off
the table. So for every table pixel of every sampled wrist frame that point is computed from the
logged arm pose, and the difference between the real pixel and the simulated plain table is filed
under it. Taken over the dataset (as medians, see ``build_map``) this is a small map -- in effect
a blurred picture of the ceiling as this table reflects it -- which ``rendering.TableSheen`` adds
back to table pixels.

How far overhead the mirrored lamps and ceiling are decides how much the highlight shifts between
the near and the far end of the table. That is not known, so a few heights are tried and the one
that predicts held-out episodes best is kept. It is an effective height -- one number for lamps and
ceiling alike -- and the fit is not sensitive to it.

    python -m i2rt.simulation.calibration.sheen
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tyro

from i2rt.simulation import room, scene
from i2rt.simulation.calibration.common import box_hull, neutral
from i2rt.simulation.dataset import DEFAULT_DATASET, load_episodes, not_simulated
from i2rt.simulation.env import EnvConfig, YamStationEnv
from i2rt.simulation.rendering import TableSheen, camera_rays, camera_to_world, ceiling_coordinates

CAMERA = "right_wrist"
MAP_SIZE = 64  # bins per axis over the horizontal components of the direction overhead, each in [-1, 1]
INVERSE_HEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)  # 1 / (height above the table of what it mirrors) [1/m]
MIN_SAMPLES = 40  # per map bin


@dataclass
class Args:
    dataset: Path = DEFAULT_DATASET
    every: int = 10
    """Use every n-th recorded frame."""


def build_map(coordinates: np.ndarray, residual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(map, seen): the median residual per bin, smoothed, with the bins nothing fell into filled from their neighbours.

    The median, because not every sample is bare table: the plug's white cap, a shadow of the box
    or a hand get past the masks now and then, and a mean would carry them into the map.
    """
    index = np.round(coordinates).astype(int)
    index = index[:, 1] * MAP_SIZE + index[:, 0]
    order = np.argsort(index, kind="stable")
    edges = np.searchsorted(index[order], np.arange(MAP_SIZE * MAP_SIZE + 1))
    counts = np.diff(edges).astype(np.float32).reshape(MAP_SIZE, MAP_SIZE)
    seen = counts >= MIN_SAMPLES
    medians = np.zeros((MAP_SIZE * MAP_SIZE, 3), np.float32)
    for bin_ in np.flatnonzero(seen.reshape(-1)):
        medians[bin_] = np.median(residual[order[edges[bin_] : edges[bin_ + 1]]], axis=0)
    weight = np.where(seen, counts, 0.0).astype(np.float32)
    total = medians.reshape(MAP_SIZE, MAP_SIZE, 3) * weight[..., None]
    # A count-weighted blur: the highlight is a blur of the ceiling to begin with, and thin bins are noisy.
    sheen = cv2.GaussianBlur(total, (0, 0), 0.8) / np.maximum(cv2.GaussianBlur(weight, (0, 0), 0.8), 1e-6)[..., None]
    known = seen.astype(np.float32)
    filled = sheen * known[..., None]
    for sigma in (1.5, 4.0, 10.0, 25.0):  # carry the nearest observed values outward
        near = cv2.GaussianBlur(known, (0, 0), sigma)
        estimate = cv2.GaussianBlur(filled, (0, 0), sigma) / np.maximum(near, 1e-6)[..., None]
        take = (known == 0) & (near > 0.02)
        filled[take] = estimate[take]
        known = np.where(take, 1.0, known)
    return filled.astype(np.float32), seen


def look_up(sheen: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    """The map's value at fractional (column, row) coordinates, (N, 3)."""
    x, y = (np.clip(coordinates[:, i], 0.0, MAP_SIZE - 1.001) for i in (0, 1))
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    upper = sheen[y0, x0] * (1 - fx) + sheen[y0, x0 + 1] * fx
    lower = sheen[y0 + 1, x0] * (1 - fx) + sheen[y0 + 1, x0 + 1] * fx
    return upper * (1 - fy) + lower * fy


def main(args: Args) -> None:
    paint = scene.load_json("appearance.json", default={}).get(CAMERA, {}).get("table_top")
    if paint is None or paint["specular"] != 0.0:
        raise SystemExit("run calibration/appearance.py first: it paints the wrist camera's table matte")
    episodes = load_episodes(args.dataset)
    env = YamStationEnv(EnvConfig(cameras=(CAMERA,)))
    renderer = env.renderer(CAMERA)
    renderer.sheen = None  # measure against the plain table
    camera, model, data = renderer.camera, env.model, env.data
    table, cam_id = model.geom("table").id, model.camera(CAMERA).id
    carrier = model.body(camera.parent_body).id
    # The box by itself, not ``room.OUTLET_VOLUME``'s room for a plug standing in it: from the wrist
    # that would hide most of the table most of the time, and the plug is found by its colour.
    (x0, x1), (y0, y1), (z0, _) = room.OUTLET_VOLUME
    outlet = ((x0, x1), (y0, y1), (z0, z0 + room.OUTLET_BOX_HEIGHT))
    columns, rows = TableSheen.GRID
    rays_cv = camera_rays(camera, columns, rows)

    def small(image: np.ndarray) -> np.ndarray:
        return cv2.resize(image.astype(np.float32), (columns, rows), interpolation=cv2.INTER_AREA)

    origins, rays, residuals, held_out = [], [], [], []
    for number, episode in enumerate(episodes):
        for frame in range(number % args.every, len(episode), args.every):
            env.reset(episode.state_at(frame, -renderer.image_model.latency), images=False)
            sim = renderer.render(data, effects=False)
            recorded = episode.image(CAMERA, frame)
            real = cv2.cvtColor(recorded, cv2.COLOR_BGR2RGB)
            # Table in the simulation, and in the real frame too: no plug, box or tape. Nor anything
            # else with a colour -- cardboard in the shade is too pale to count as vivid, and bright
            # enough to pass for a highlight, which is the colour of the lamps: white. Nor the
            # outlet's box, wherever it stands in the view. What still slips through is left to
            # the medians; a highlight can be as bright as the sensor goes.
            keep = small(renderer.shows(data, table)) > 0.98
            keep &= small(not_simulated(real)) < 0.02
            keep &= small(~neutral(recorded)) < 0.02
            keep &= (
                small(box_hull(camera, outlet, data.xpos[carrier], data.xmat[carrier].reshape(3, 3), grow=12)) < 0.02
            )
            difference = small(real) - small(sim)
            keep = keep.reshape(-1)
            if not keep.any():
                continue
            origins.append(np.repeat(data.cam_xpos[cam_id][None], keep.sum(), axis=0).astype(np.float32))
            rays.append((rays_cv[keep] @ camera_to_world(data, cam_id).T).astype(np.float32))
            residuals.append(difference.reshape(-1, 3)[keep])
            held_out.append(np.full(keep.sum(), number % 2 == 1))
    env.close()
    origin, ray, residual = np.concatenate(origins), np.concatenate(rays), np.concatenate(residuals)
    test = np.concatenate(held_out)
    plain = float(np.abs(residual[test] - np.median(residual[~test], axis=0)).mean())
    print(f"{len(residual)} table pixels; held-out episodes, plain table: {plain:.2f} grey levels off", flush=True)

    def coordinates(inverse_height: float, chosen: np.ndarray) -> np.ndarray:
        return ceiling_coordinates(origin[chosen], ray[chosen], inverse_height, MAP_SIZE)

    scores = {}
    for inverse_height in INVERSE_HEIGHTS:
        sheen, _ = build_map(coordinates(inverse_height, ~test), residual[~test])
        scores[inverse_height] = float(
            np.abs(residual[test] - look_up(sheen, coordinates(inverse_height, test))).mean()
        )
        height = "far away" if inverse_height == 0 else f"{1 / inverse_height:.1f} m up"
        print(f"  mirrored surroundings {height}: {scores[inverse_height]:.2f} grey levels off", flush=True)
    best = min(scores, key=scores.get)
    everything = np.ones(len(residual), bool)
    sheen, seen = build_map(coordinates(best, everything), residual)
    grey = sheen.mean(axis=2)
    np.savez(scene.ASSETS / f"{CAMERA}_table_sheen.npz", sheen=sheen, inverse_height=np.float32(best))
    print(
        f"kept {'far surroundings' if best == 0 else f'surroundings {1 / best:.1f} m above the table'}: "
        f"{scores[best]:.2f} grey levels off on held-out episodes (plain table {plain:.2f}); "
        f"{seen.mean():.0%} of the map observed, sheen from {grey[seen].min():+.0f} to {grey[seen].max():+.0f} grey levels"
    )
    print(f"saved {scene.ASSETS / f'{CAMERA}_table_sheen.npz'}")


if __name__ == "__main__":
    main(tyro.cli(Args))
