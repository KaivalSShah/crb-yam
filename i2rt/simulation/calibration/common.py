"""Shared tools of the calibration scripts: robot silhouettes and multi-view surface photographs."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from i2rt.simulation.cameras import PinholeCamera
from i2rt.simulation.dataset import (
    ARM_JOINTS,
    FINGER_JOINTS,
    SIM_ROOT,
    Episode,
    robot_model_with_camera,
    set_robot_state,
)
from i2rt.simulation.room import Sheet

RESULTS = SIM_ROOT / "calibration" / "results"
ASSETS = SIM_ROOT / "assets"
DEBUG = SIM_ROOT / "outputs" / "calibration"


def load_camera(name: str) -> PinholeCamera:
    return PinholeCamera.load(RESULTS / f"{name}_camera.json")


def debug_path(name: str) -> Path:
    DEBUG.mkdir(parents=True, exist_ok=True)
    return DEBUG / name


# ---------------------------------------------------------------------------------------------------
# The robot as a camera sees it
# ---------------------------------------------------------------------------------------------------


class RobotSilhouette:
    """Renders which robot body each pixel of a camera shows, through that camera's lens model.

    The camera is free to move between renders (``render(camera, state)``), which is what the camera
    fits need; body 0 means "not the robot".
    """

    CANVAS = 1.25  # pinhole render margin for the lens distortion

    def __init__(self, parent_body: str | None = None, scale: float = 1.0) -> None:
        self.model = robot_model_with_camera(parent_body)
        self.data = mujoco.MjData(self.model)
        self.cam_id = self.model.camera("calib").id
        self.scale = scale
        self.width, self.height = round(640 * scale), round(480 * scale)
        self._render_w, self._render_h = round(self.width * self.CANVAS), round(self.height * self.CANVAS)
        self._renderer = mujoco.Renderer(self.model, self._render_h, self._render_w)
        self._renderer.enable_segmentation_rendering()
        self._qadr = np.array([self.model.joint(name).qposadr[0] for name in (*ARM_JOINTS, *FINGER_JOINTS)])
        self._maps_for: tuple | None = None
        self._maps: tuple | None = None

    def body_ids(self, *names: str) -> np.ndarray:
        return np.array([self.model.body(name).id for name in names])

    def render(self, camera: PinholeCamera, state: np.ndarray) -> np.ndarray:
        """Body id per pixel (uint8, 0 = background) for the arm at ``state`` (7-vector, dataset convention)."""
        camera.apply_to_model(self.model, self.cam_id, canvas_scale=self.CANVAS)
        set_robot_state(self.model, self.data, state, self._qadr)
        self._renderer.update_scene(self.data, camera=self.cam_id)
        seg = self._renderer.render()
        geom = seg[..., 0]
        robot = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (geom >= 0)
        labels = np.where(robot, self.model.geom_bodyid[np.clip(geom, 0, self.model.ngeom - 1)], 0).astype(np.uint8)
        key = (camera.fx, camera.fy, camera.cx, camera.cy, camera.k1, camera.k2)
        if key != self._maps_for:
            self._maps = camera.distortion_maps(self._render_w, self._render_h, self.CANVAS, out_scale=self.scale)
            self._maps_for = key
        return cv2.remap(labels, self._maps[0], self._maps[1], cv2.INTER_NEAREST, borderValue=0)

    def camera_pose(self, camera: PinholeCamera, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World pose of ``camera``'s parent body, (position, 3x3 rotation), for the arm at ``state``."""
        set_robot_state(self.model, self.data, state, self._qadr)
        if camera.parent_body == "world":
            return np.zeros(3), np.eye(3)
        body = self.model.body(camera.parent_body).id
        return self.data.xpos[body].copy(), self.data.xmat[body].reshape(3, 3).copy()

    def close(self) -> None:
        self._renderer.close()


def outline(mask: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0


def chamfer(a_edges: np.ndarray, b_edges: np.ndarray, cap: float) -> float:
    """Symmetric mean distance [px] between two edge maps, each pixel's distance capped at ``cap``."""
    if a_edges.sum() < 30 or b_edges.sum() < 30:
        return cap
    to_b = np.minimum(cv2.distanceTransform((~b_edges).astype(np.uint8), cv2.DIST_L2, 3), cap)
    to_a = np.minimum(cv2.distanceTransform((~a_edges).astype(np.uint8), cv2.DIST_L2, 3), cap)
    return 0.5 * float(to_b[a_edges].mean()) + 0.5 * float(to_a[b_edges].mean())


# ---------------------------------------------------------------------------------------------------
# Photographing a flat surface from many frames
# ---------------------------------------------------------------------------------------------------


@dataclass
class View:
    """One recorded frame with everything needed to project the world into it."""

    image: np.ndarray  # BGR uint8
    parent_pos: np.ndarray
    parent_mat: np.ndarray
    blocked: np.ndarray  # bool (H, W): pixels that show the robot or anything else that is not the room


class RobotMasks:
    """Which pixels of a camera show the simulated robot, for any recorded joint state.

    Uses the scene itself (without its photographed surfaces), so what is masked out of the footage
    is exactly what the simulation will draw in its place -- the arm, its fingers, and for the
    overhead camera the wrist camera's bracket.
    """

    def __init__(self, cameras: tuple[str, ...] = ("overhead", "right_wrist")) -> None:
        from i2rt.simulation.env import EnvConfig, YamStationEnv  # the scene imports this package's results
        from i2rt.simulation.scene import SceneOptions

        self.env = YamStationEnv(EnvConfig(cameras=cameras, scene=SceneOptions(backdrop=False)))
        self._robot_geom = self.env.model.geom_bodyid > 0
        self._fixed_geom = self.env.model.geom_bodyid == self.env.model.body("base").id

    def mask(self, camera: str, state: np.ndarray, grow: int = 0) -> np.ndarray:
        """Pixels showing the robot, grown by ``grow`` px (the base, which never moves, by 2 px)."""
        self.env.reset(state, images=False)
        ids = self.env.renderer(camera).render_segmentation(self.env.data)
        safe = np.clip(ids, 0, len(self._robot_geom) - 1)
        robot = (ids >= 0) & self._robot_geom[safe]
        if not grow:
            return robot
        fixed = robot & self._fixed_geom[safe]
        moving = (robot & ~fixed).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        return (cv2.dilate(moving, kernel) > 0) | (cv2.dilate(fixed.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)

    def parent_pose(self, camera: PinholeCamera) -> tuple[np.ndarray, np.ndarray]:
        """World pose of the body ``camera`` rides on, for the state last passed to ``mask``."""
        if camera.parent_body == "world":
            return np.zeros(3), np.eye(3)
        body = self.env.data.body(camera.parent_body)
        return body.xpos.copy(), body.xmat.reshape(3, 3).copy()

    def close(self) -> None:
        self.env.close()


# Where whatever the gripper is carrying shows in the wrist camera's image: between the fingers.
HELD_OBJECT_ZONE = np.array([[205, 479], [245, 185], [400, 185], [450, 479]], np.int32)


def box_hull(camera: PinholeCamera, volume: tuple, pos: np.ndarray, mat: np.ndarray, grow: int = 0) -> np.ndarray:
    """Image mask of an axis-aligned world box ((x0, x1), (y0, y1), (z0, z1)) as ``camera`` sees it."""
    corners = np.array([[x, y, z] for x in volume[0] for y in volume[1] for z in volume[2]])
    uvz = camera.project(corners, pos, mat)
    mask = np.zeros((camera.height, camera.width), np.uint8)
    if (uvz[:, 2] > 0.02).all():
        hull = cv2.convexHull(np.clip(uvz[:, :2], -4000, 4000).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(mask, hull, 1)
        if grow:
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    elif (uvz[:, 2] > 0.02).any():
        mask[:] = 1  # the camera is inside or right against the box: nothing of this view can be trusted
    return mask > 0


def wrist_views(
    episodes: list[Episode],
    frames: list[tuple[int, int]],
    camera: PinholeCamera,
    masks: RobotMasks,
    grow: int = 9,
    painted_out: tuple | None = None,
) -> list[View]:
    """Views of the wrist camera at the given (episode, frame) pairs, with everything that is not the room masked.

    That is the gripper itself, the part of the image between the fingers whenever the gripper is
    not fully open (where whatever it is carrying shows), and ``painted_out``: a world box around
    something that stands in the real room but is not to appear in the simulated one.
    """
    zone = np.zeros((camera.height, camera.width), np.uint8)
    cv2.fillPoly(zone, [HELD_OBJECT_ZONE], 1)
    views = []
    for e, t in frames:
        state = episodes[e].state[t]
        blocked = masks.mask(camera.name, state, grow)
        if state[6] < 0.93:
            blocked |= zone > 0
        pos, mat = masks.parent_pose(camera)
        if painted_out is not None:
            blocked |= box_hull(camera, painted_out, pos, mat, grow=12)
        views.append(View(episodes[e].image(camera.name, t), pos, mat, blocked))
    return views


def neutral(colours: np.ndarray, warm: float = 12.0, cool: float = 45.0) -> np.ndarray:
    """Which BGR colours could be the grey table: not the warm cardboard, plug or skin, not the blue tape."""
    red_over_blue = colours[..., 2].astype(np.float32) - colours[..., 0].astype(np.float32)
    return (red_over_blue < warm) & (red_over_blue > -cool)


MEMBRANE_TOLERANCE = 40.0  # [grey levels] see fill_smooth


def membrane(hole: np.ndarray, rim: np.ndarray, known: np.ndarray) -> np.ndarray:
    """The smoothest surface over ``hole`` that meets ``rim`` where it borders ``known`` pixels: (pixels of the hole, C).

    Harmonic inside the hole (each pixel the mean of its four neighbours), so it has no bumps of its
    own. Where the hole borders something that is not ``known`` -- the frame's edge, another hole --
    it is left free, and a part of it with no known pixel anywhere on its border comes out as zero.
    """
    rows, cols = hole.shape
    index = np.full(hole.shape, -1)
    index[hole] = np.arange(hole.sum())
    ys, xs = np.nonzero(hole)
    diagonal = np.zeros(len(ys))
    target = np.zeros((len(ys), rim.shape[2]))
    entries = []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        ny, nx = ys + dy, xs + dx
        inside = (ny >= 0) & (ny < rows) & (nx >= 0) & (nx < cols)
        ny, nx = np.clip(ny, 0, rows - 1), np.clip(nx, 0, cols - 1)
        same = inside & hole[ny, nx]
        fixed = inside & known[ny, nx] & ~same
        diagonal += same + fixed
        target[fixed] += rim[ny[fixed], nx[fixed]]
        entries.append((np.flatnonzero(same), index[ny[same], nx[same]]))
    diagonal += 1e-6  # keeps the system solvable where nothing pins it down: there the answer is zero
    own = np.arange(len(ys))
    row = np.concatenate([own, *(e[0] for e in entries)])
    col = np.concatenate([own, *(e[1] for e in entries)])
    data = np.concatenate([diagonal, *(-np.ones(len(e[0])) for e in entries)])
    solve = splu(coo_matrix((data, (row, col)), shape=(len(ys), len(ys))).tocsc()).solve
    return np.stack([solve(target[:, c]) for c in range(target.shape[1])], axis=1)


def fill_smooth(image: np.ndarray, holes: np.ndarray, ring: int = 45, seed: int = 0) -> np.ndarray:
    """Fill ``holes`` in a smoothly shaded surface: a cubic surface fitted to the ring around them, plus grain.

    For a patch of table hidden behind something: the table's shading varies slowly, so the fit
    continues it across the patch, and the grain of the surrounding picture is added on top so the
    patch does not read as airbrushed. Each connected hole is fitted on its own.

    The fit follows the trend of the shading around the hole, not its every turn, so it would meet
    the hole's rim with a step wherever the rim is off trend -- a shadow running into the hole on
    one side. A membrane stretched over the rim's misfit takes that step out.
    """
    if not holes.any():
        return image
    out = image.astype(np.float32)
    rng = np.random.default_rng(seed)
    count, labels = cv2.connectedComponents(holes.astype(np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring + 1, 2 * ring + 1))
    for label in range(1, count):
        hole = labels == label
        around = (cv2.dilate(hole.astype(np.uint8), kernel) > 0) & ~holes
        if around.sum() < 200:
            continue
        ys, xs = np.nonzero(around)
        hy, hx = np.nonzero(hole)
        cx, cy, scale = xs.mean(), ys.mean(), max(np.ptp(xs), np.ptp(ys), 1.0)

        def basis(x: np.ndarray, y: np.ndarray, cx: float = cx, cy: float = cy, scale: float = scale) -> np.ndarray:
            a, b = (x - cx) / scale, (y - cy) / scale
            return np.stack([np.ones_like(a), a, b, a * a, a * b, b * b, a**3, a * a * b, a * b * b, b**3], axis=1)

        design = basis(xs.astype(np.float64), ys.astype(np.float64))
        values = out[ys, xs].astype(np.float64)
        keep = np.ones(len(xs), bool)
        for _ in range(3):  # drop what is not the surface (an edge, a cable) and refit
            coeffs = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
            error = np.abs(design @ coeffs - values).max(axis=1)
            keep = error < max(3.0 * np.median(error[keep]), 2.0)
        fitted = basis(hx.astype(np.float64), hy.astype(np.float64)) @ coeffs
        # The rim's misfit, without its grain. Shading strays from the trend by a few tens of grey
        # levels at the most; what is further off is a cable or an edge, and stays out of it.
        residual = values - design @ coeffs
        shading = np.abs(residual).max(axis=1) < MEMBRANE_TOLERANCE
        misfit = np.zeros(out.shape, np.float32)
        misfit[ys[shading], xs[shading]] = residual[shading]
        on_surface = np.zeros(holes.shape, np.float32)
        on_surface[ys[shading], xs[shading]] = 1.0
        weight = cv2.GaussianBlur(on_surface, (0, 0), 2.5)
        misfit = cv2.GaussianBlur(misfit, (0, 0), 2.5) / np.maximum(weight, 1e-3)[..., None]
        fitted = fitted + membrane(hole, misfit, weight > 0.2)
        # The grain is what the ring has left once that is taken off too: pixel to pixel, in brightness.
        fine = (residual[shading] - misfit[ys[shading], xs[shading]]).mean(axis=1)
        grain = float(1.4826 * np.median(np.abs(fine - np.median(fine))))
        out[hy, hx] = fitted + rng.normal(0.0, grain, (len(fitted), 1))
    # Feather the seam.
    edge = cv2.GaussianBlur(holes.astype(np.float32), (0, 0), 2.0)[..., None]
    soft = cv2.GaussianBlur(out, (0, 0), 1.5)
    seam = ((edge > 0.05) & (edge < 0.95)).astype(np.float32)
    out = out * (1 - seam) + soft * seam
    return np.clip(out, 0, 255).astype(np.uint8)


def bilinear(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Colours of ``image`` at fractional pixel positions (N,) -> (N, channels), float32."""
    u0 = np.clip(np.floor(u).astype(int), 0, image.shape[1] - 2)
    v0 = np.clip(np.floor(v).astype(int), 0, image.shape[0] - 2)
    fu = (u - u0).astype(np.float32)[:, None]
    fv = (v - v0).astype(np.float32)[:, None]
    top = image[v0, u0] * (1 - fu) + image[v0, u0 + 1] * fu
    bottom = image[v0 + 1, u0] * (1 - fu) + image[v0 + 1, u0 + 1] * fu
    return top * (1 - fv) + bottom * fv


def _occluded(centre: np.ndarray, points: np.ndarray, occluders: tuple[Sheet, ...]) -> np.ndarray:
    """Whether the straight line from ``centre`` to each point crosses one of the ``occluders`` first."""
    rays = points - centre
    hidden = np.zeros(len(points), bool)
    for sheet in occluders:
        normal = sheet.normal
        along = rays @ normal
        with np.errstate(divide="ignore", invalid="ignore"):
            s = ((sheet.origin - centre) @ normal) / along
        crossing = centre + np.nan_to_num(s)[:, None] * rays - sheet.origin
        a, b = crossing @ sheet.u, crossing @ sheet.v
        hidden |= (s > 1e-4) & (s < 0.995) & (a >= 0) & (a <= sheet.width) & (b >= 0) & (b <= sheet.height)
    return hidden


def photograph(
    sheet: Sheet,
    resolution: float,
    camera: PinholeCamera,
    views: list[View],
    samples: int = 40,
    max_distance: float = 3.0,
    min_cosine: float = 0.12,
    occluders: tuple[Sheet, ...] = (),
    accept: Callable[[np.ndarray], np.ndarray] | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median appearance of ``sheet`` over many views.

    Every texel collects the colours the views saw it with (a reservoir of at most ``samples`` per
    texel, drawn uniformly from all the views that see it); the per-channel median of those rejects
    whatever passed over it only some of the time -- the arm, a box, a hand. Returns the texture
    (BGR uint8), how many views saw each texel, and the samples' median absolute deviation per texel
    (grey levels): small where the surface really is where the sheet says it is.

    ``occluders`` are other sheets that may stand between a view and this one; a texel is skipped in
    every view that sees one of them first. ``accept`` takes the (N, 3) BGR colours of one view's
    samples and says which to keep, for surfaces whose own colour tells them from what lies on them.
    """
    rows, cols = sheet.shape(resolution)
    points = sheet.points(resolution).reshape(-1, 3)
    normal = sheet.normal
    store = np.zeros((len(points), samples, 3), np.uint8)
    seen = np.zeros(len(points), np.int32)
    rng = np.random.default_rng(seed)
    for view in views:
        uvz = camera.project(points, view.parent_pos, view.parent_mat)
        u, v, z = uvz[:, 0], uvz[:, 1], uvz[:, 2]
        inside = (z > 0.03) & (u >= 0) & (u <= camera.width - 1) & (v >= 0) & (v <= camera.height - 1)
        if not inside.any():
            continue
        rotation, translation = camera.world_to_cv(view.parent_pos, view.parent_mat)
        centre = -rotation.T @ translation
        to_camera = centre - points[inside]
        distance = np.linalg.norm(to_camera, axis=1)
        facing = (to_camera @ normal) / distance
        index = np.flatnonzero(inside)[(distance < max_distance) & (facing > min_cosine)]
        if not len(index):
            continue
        iu, iv = np.rint(u[index]).astype(int), np.rint(v[index]).astype(int)
        index = index[~view.blocked[iv, iu]]
        if not len(index):
            continue
        if occluders:
            index = index[~_occluded(centre, points[index], occluders)]
            if not len(index):
                continue
        colours = bilinear(view.image, u[index], v[index])
        if accept is not None:
            kept = accept(colours)
            index, colours = index[kept], colours[kept]
            if not len(index):
                continue
        count = seen[index]
        slot = np.where(count < samples, count, rng.integers(0, np.maximum(count, 1) + 1))
        keep = slot < samples
        store[index[keep], slot[keep]] = colours[keep]
        seen[index] += 1
    filled = np.minimum(seen, samples)
    valid = np.arange(samples)[None, :] < filled[:, None]
    values = np.where(valid[..., None], store.astype(np.float32), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # texels no view saw are all-NaN
        median = np.nanmedian(values, axis=1)
        spread = np.nanmedian(np.abs(values - median[:, None, :]), axis=1).mean(axis=1)
    texture = np.nan_to_num(median).astype(np.uint8).reshape(rows, cols, 3)
    return texture, seen.reshape(rows, cols), np.nan_to_num(spread, nan=255.0).reshape(rows, cols)
