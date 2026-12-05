"""Reading the task's objects off the recorded footage: who is which colour, and fitting shapes to outlines.

Both cameras are calibrated (the station's ``calibration/results``), the wrist camera for every
frame through the arm's joint angles. So a shape placed in the world can be drawn into any recorded
frame, and the placement that makes its outline cover the object's own -- told from the rest by
colour: brown cardboard, pink plug, blue tape, green outlet face -- in the overhead view and in
several wrist views at once is where, and how large, the object is.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

from i2rt.simulation import room, scene
from i2rt.simulation.calibration.common import RobotMasks
from i2rt.simulation.cameras import PinholeCamera
from i2rt.simulation.dataset import Episode, gripper_poses, robot_model

SCALE = 0.5  # outlines are compared at half the recorded resolution
OPEN = 0.9  # gripper opening above which it is holding nothing
HOLDING = 0.45  # ...and below which it has closed on the plug
USB_PORT = 0.0125  # m: the opening of a USB-A socket is 12.5 mm wide, by the standard

# ---------------------------------------------------------------------------------------------------
# Colours. Each camera has its own response, so each has its own thresholds (read off the footage).
# ---------------------------------------------------------------------------------------------------


def hsv(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(int)
    return hsv[..., 0], hsv[..., 1], hsv[..., 2]


def _bgr(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return image[..., 0].astype(int), image[..., 1].astype(int), image[..., 2].astype(int)


def cardboard(image: np.ndarray, camera: str) -> np.ndarray:
    """Pixels of a recorded frame (BGR) the colour of the cardboard box."""
    h, s, v = hsv(image)
    if camera == "overhead":
        return (h >= 5) & (h <= 25) & (s > 30) & (v > 90)
    return (h >= 3) & (h <= 23) & (s > 55) & (v > 40)


def plug_pink(image: np.ndarray, camera: str) -> np.ndarray:
    """Pixels the colour of the plug's pink body, its pale lit faces included."""
    h, s, v = hsv(image)
    b, g, r = _bgr(image)
    if camera == "overhead":
        strong = ((h <= 4) | (h >= 168)) & (s > 60) & (v > 120)
        # A face turned to the ceiling lights is nearly white. What still tells it from cardboard:
        # red stands above green, and blue is not far below green (cardboard is orange: it is).
        pale = (r - g > 28) & (g - b < 15) & (v > 110)
        near = cv2.dilate(strong.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        return strong | (pale & near)
    strong = ((h <= 3) | (h >= 168)) & (s > 35) & (v > 140)
    return strong | ((r - g > 45) & (g - b < 25) & (r > 90))


def plug_whole(image: np.ndarray) -> np.ndarray:
    """Overhead pixels of the whole plug: its pink body, its white cap, and any face the ceiling lights wash out to white."""
    pink = plug_pink(image, "overhead")
    _, s, v = hsv(image)
    white = (s < 30) & (v > 200) & grown(pink, 12)  # cardboard is more saturated than this, the table darker
    return largest(pink | white)


def tape_blue(image: np.ndarray) -> np.ndarray:
    """Pixels the colour of the blue painter's tape (either camera)."""
    h, s, v = hsv(image)
    blue = (h >= 97) & (h <= 125) & (s > 115) & (v > 60)
    return cv2.morphologyEx(blue.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0


def outlet_green(image: np.ndarray, camera: str) -> np.ndarray:
    """Pixels the colour of the outlet's green face."""
    h, s, v = hsv(image)
    if camera == "overhead":
        return (h >= 50) & (h <= 95) & (s > 50) & (v > 60)
    return (h >= 45) & (h <= 95) & (s > 70) & (v > 35)


def grown(mask: np.ndarray, pixels: int) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * pixels + 1, 2 * pixels + 1), np.uint8)) > 0


def largest(mask: np.ndarray) -> np.ndarray:
    """The largest connected piece of ``mask`` (all False if there is none)."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count < 2:
        return np.zeros(mask.shape, bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


# ---------------------------------------------------------------------------------------------------
# The cameras, frame by frame
# ---------------------------------------------------------------------------------------------------


class Cameras:
    """The two calibrated cameras, and for the wrist camera where it was at a recorded frame."""

    def __init__(self) -> None:
        cameras = scene.load_cameras()
        self.overhead, self.wrist = cameras["overhead"], cameras["right_wrist"]
        # A wrist frame is older than the joint reading saved with it; the camera was where the arm
        # was that much earlier.
        self.latency = float(scene.load_json("image_models.json")["right_wrist"]["latency"])
        self._model = robot_model()
        self._fingers: np.ndarray | None = None

    def wrist_poses(self, episode: Episode, frames: Sequence[int]) -> list[tuple[np.ndarray, np.ndarray]]:
        """World (position, rotation) of the wrist camera's parent, the gripper, at each of ``frames``."""
        states = np.array([episode.state_at(int(t), -self.latency) for t in frames])
        rotations, positions = gripper_poses(states, self._model)
        return list(zip(positions, rotations, strict=True))

    def fingers(self) -> np.ndarray:
        """Where the wrist camera sees its own open gripper, with a margin: the same pixels in every frame."""
        if self._fingers is None:
            masks = RobotMasks(cameras=("right_wrist",))
            self._fingers = masks.mask("right_wrist", np.array([0.14, 1.59, 1.09, -0.79, 0.09, 0.0, 0.98]), grow=7)
            masks.close()
        return self._fingers

    def beyond_the_table(self, pos: np.ndarray, mat: np.ndarray) -> np.ndarray:
        """Wrist-view pixels whose line of sight leaves the table: there the bench shows, cardboard-coloured itself."""
        camera = self.wrist
        us, vs = np.meshgrid(np.arange(0, camera.width, 4), np.arange(0, camera.height, 4))
        origin, rays = camera.pixel_ray(np.stack([us.ravel(), vs.ravel()], axis=1).astype(float), pos, mat)
        with np.errstate(divide="ignore", invalid="ignore"):
            reach = (room.TABLE_Z - origin[2]) / rays[:, 2]
        hit = origin + reach[:, None] * rays
        on_table = (
            (reach > 0)
            & (hit[:, 0] > room.TABLE_X[0])
            & (hit[:, 0] < room.TABLE_X[1] - 0.01)
            & (hit[:, 1] < room.TABLE_Y[1] - 0.01)
        )
        off = (~on_table).reshape(us.shape).astype(np.uint8)
        return cv2.resize(off, (camera.width, camera.height), interpolation=cv2.INTER_NEAREST) > 0


def frames_before_the_grasp(episode: Episode, count: int, margin: int = 10) -> np.ndarray:
    """Frames spread over the approach, the gripper still open."""
    closing = np.flatnonzero(episode.state[:, 6] < OPEN)
    end = int(closing[0]) if len(closing) else len(episode)
    return np.unique(np.linspace(0, max(end - margin, 0), count).astype(int))


def frames_after_the_release(episode: Episode, count: int, margin: int = 20, within: int | None = None) -> np.ndarray:
    """Frames spread over the retreat, the gripper open again (none if it never let go).

    ``within`` keeps to that many frames after the release, while the wrist camera is still close.
    """
    held = np.flatnonzero(episode.state[:, 6] < 0.6)
    if not len(held) or held[-1] + margin >= len(episode):
        return np.array([], dtype=int)
    last = len(episode) - 1 if within is None else min(held[-1] + within, len(episode) - 1)
    return np.unique(np.linspace(held[-1] + margin, last, count).astype(int))


def grasp_frame(episode: Episode) -> int | None:
    """The first frame at which the gripper has closed on something (None if it never did)."""
    closed = np.flatnonzero(episode.state[:, 6] < HOLDING)
    return int(closed[0]) if len(closed) else None


def held_opening(episode: Episode) -> float | None:
    """What the gripper read while it held the plug: its opening over the frames it stayed closed and still."""
    opening = episode.state[:, 6]
    still = np.abs(np.gradient(opening)) < 0.002
    held = opening[(opening < HOLDING) & still]
    return float(np.median(held)) if len(held) > 20 else None


# ---------------------------------------------------------------------------------------------------
# One frame's say in a fit
# ---------------------------------------------------------------------------------------------------


@dataclass
class View:
    """A recorded frame, the pixels in it that show the object, and the pixels that may be judged at all."""

    camera: PinholeCamera
    pos: np.ndarray | None  # the camera's parent in the world (None: the world itself)
    mat: np.ndarray | None
    target: np.ndarray  # (H, W) bool at SCALE
    care: np.ndarray  # (H, W) bool at SCALE
    grey: np.ndarray | None = None  # brightness at SCALE, for ``faces_misfit``

    @classmethod
    def make(
        cls,
        camera: PinholeCamera,
        pose: tuple[np.ndarray, np.ndarray] | None,
        target: np.ndarray,
        care: np.ndarray | None = None,
        image: np.ndarray | None = None,
    ) -> View:
        size = (round(camera.width * SCALE), round(camera.height * SCALE))
        care = np.ones(target.shape, bool) if care is None else care
        small_care = cv2.resize(care.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        small_target = (cv2.resize(target.astype(np.uint8), size, interpolation=cv2.INTER_AREA) > 0) & small_care
        grey = None
        if image is not None:
            small = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32).mean(axis=2)
            grey = cv2.GaussianBlur(small, (0, 0), 0.8)
        pos, mat = (None, None) if pose is None else pose
        return cls(camera, pos, mat, small_target, small_care, grey)

    def _polygon(self, points: np.ndarray) -> np.ndarray | None:
        uvz = self.camera.project(points, self.pos, self.mat)
        if (uvz[:, 2] < 0.03).any():
            return None  # partly behind the camera: its outline there means nothing
        return (np.clip(uvz[:, :2], -3000, 3000) * SCALE).astype(np.float32)

    def outline(self, points: np.ndarray) -> np.ndarray | None:
        """The filled outline of a convex shape given by points on its edges."""
        polygon = self._polygon(points)
        if polygon is None:
            return None
        mask = np.zeros(self.target.shape, np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(polygon).astype(np.int32), 1)
        return mask > 0

    def misfit(self, points: np.ndarray) -> float:
        """1 - overlap (intersection over union) of the shape's outline with the object's pixels."""
        drawn = self.outline(points)
        if drawn is None:
            return 1.0
        drawn &= self.care
        return 1.0 - float((drawn & self.target).sum()) / max(float((drawn | self.target).sum()), 1.0)

    def faces_misfit(self, low: np.ndarray, top: np.ndarray) -> float:
        """How badly an upright box's faces explain the brightness inside its outline (0: each face one tone).

        A box's outline is a hexagon that boxes of several proportions cast alike. Its faces are not:
        the top is lit and each side has its own shade, so the right box is the one whose faces
        divide the picture into even patches.
        """
        centre = -self.camera.world_to_cv(self.pos, self.mat)[0].T @ self.camera.world_to_cv(self.pos, self.mat)[1]
        labels = np.zeros(self.target.shape, np.uint8)
        middle = low.mean(axis=0)
        faces = [top]
        for i in range(4):
            j = (i + 1) % 4
            side = np.array([low[i], low[j], top[j], top[i]])
            outward = side.mean(axis=0) - middle
            outward[2] = 0.0
            if outward @ (centre - side.mean(axis=0)) > 0:
                faces.append(side)
        for label, face in enumerate(faces, start=1):
            polygon = self._polygon(face)
            if polygon is None:
                return 1.0
            cv2.fillConvexPoly(labels, polygon.astype(np.int32), label)
        inside = (labels > 0) & self.target
        if inside.sum() < 50:
            return 1.0
        total = float(self.grey[inside].var()) * inside.sum()
        within = 0.0
        for label in range(1, len(faces) + 1):
            face = inside & (labels == label)
            if face.sum() > 3:
                within += float(self.grey[face].var()) * face.sum()
        return within / max(total, 1e-6)


# ---------------------------------------------------------------------------------------------------
# The plug's USB ports as a ruler
# ---------------------------------------------------------------------------------------------------


def _edge(s: np.ndarray, values: np.ndarray, lo: float, hi: float, rising: bool, first: bool = False) -> float:
    """Where ``values`` (sampled at ``s``) changes fastest between ``lo`` and ``hi``, both on one side of zero.

    A blurred step is steepest where the step was, so this places an edge without choosing a
    threshold. ``first``: the nearest steep place to zero rather than the steepest of all, for an
    edge that has a second one behind it.
    """
    slope = np.gradient(values, s) * (1.0 if rising else -1.0)
    span = np.flatnonzero((s >= min(lo, hi)) & (s <= max(lo, hi)))
    if first:
        for i in span if lo >= 0 else span[::-1]:
            if slope[i] >= 0.5 * slope[span].max() and slope[i] >= slope[i - 1] and slope[i] >= slope[i + 1]:
                return float(s[i])
    return float(s[span[np.argmax(slope[span])]])


def usb_ruler(
    image: np.ndarray, camera: PinholeCamera, pose: tuple[np.ndarray, np.ndarray], height: float = 0.13
) -> dict[str, float] | None:
    """Measure the plug's end face against its own USB ports, in a wrist frame looking onto it as it stands in the outlet.

    The two ports are sockets of a known width (``USB_PORT``) lying in the face they open in, so the
    face is as many port-widths wide as it looks -- whatever the camera's distance. That distance
    follows too, which places the face in the world. Returns the face's extent ``through`` (along
    the ports' long side) and ``across``, the ports' ``pitch``, and the face's centre ``x``, ``y``
    and height ``top``; None if the frame does not show two clean ports.
    """
    pink = largest(plug_pink(image, "right_wrist"))
    if pink.sum() < 3000:
        return None
    hull = np.zeros(pink.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.argwhere(pink)[:, ::-1].astype(np.int32)), 1)
    dark = ((image.max(axis=2) < 110) & (hull > 0)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3))))
    ports = []
    for label in range(1, count):
        if not 60 <= stats[label, cv2.CC_STAT_AREA] <= 2500:
            continue
        ys, xs = np.nonzero(labels == label)
        if xs.min() < 4 or ys.min() < 4 or xs.max() > camera.width - 5 or ys.max() > camera.height - 5:
            continue
        _, (w, h), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        around = grown(labels == label, 4) & (labels != label)
        if max(w, h) > 1.7 * max(min(w, h), 1.0) and pink[around].mean() > 0.7:  # a slot, with pink all round it
            ports.append(np.stack([xs, ys], 1).astype(float))
    if len(ports) != 2 or not 0.6 < len(ports[0]) / len(ports[1]) < 1.7:
        return None

    # Everything below is measured in a level plane at ``height``, where the face would be if it
    # were that high: lengths there are all wrong by one factor, which the ports' width gives.
    def to_plane(pixels: np.ndarray) -> np.ndarray:
        origin, rays = camera.pixel_ray(pixels, *pose)
        return origin + ((height - origin[2]) / rays[:, 2])[:, None] * rays

    red = image[:, :, 2].astype(np.float32)
    step = 0.0001

    def profile(start: np.ndarray, direction: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
        s = np.arange(-reach, reach + step / 2, step)
        pixels = camera.project(start + s[:, None] * direction, *pose)[:, :2].astype(np.float32)
        values = cv2.remap(red, pixels[None, :, 0], pixels[None, :, 1], cv2.INTER_LINEAR)[0]
        return s, gaussian_filter1d(values.astype(float), 3.0)

    def width(start: np.ndarray, direction: np.ndarray, lo: float, hi: float, rising: bool, first: bool) -> float:
        s, values = profile(start, direction, 1.05 * hi)
        return _edge(s, values, lo, hi, rising, first) - _edge(s, values, -lo, -hi, not rising, first)

    in_plane = [to_plane(port) for port in ports]
    centres = [points.mean(axis=0) for points in in_plane]
    spread = np.concatenate([points - centre for points, centre in zip(in_plane, centres, strict=True)])[:, :2]
    long_side = np.array([*np.linalg.eigh(np.cov(spread.T))[1][:, 1], 0.0])
    short_side = np.array([-long_side[1], long_side[0], 0.0])
    half = float(
        np.mean([np.percentile(np.abs((q - c) @ long_side), 97) for q, c in zip(in_plane, centres, strict=True)])
    )
    port = float(np.mean([width(centre, long_side, 0.5 * half, 1.6 * half, True, False) for centre in centres]))
    middle = (centres[0] + centres[1]) / 2.0
    pitch = float(np.linalg.norm(centres[0] - centres[1]))
    through = [
        width(middle + offset * pitch * short_side, long_side, 1.6 * half, 4.0 * half, False, True)
        for offset in (-0.25, 0.0, 0.25)
    ]
    across = [
        width(middle + offset * half * long_side, short_side, 1.6 * half, 4.0 * half, False, True)
        for offset in (-0.5, 0.0, 0.5)
    ]
    scale = USB_PORT / port
    eye = camera.pixel_ray(np.array([[camera.cx, camera.cy]]), *pose)[0]
    centre = eye + scale * (middle - eye)
    return {
        "through": scale * float(np.median(through)),
        "across": scale * float(np.median(across)),
        "pitch": scale * pitch,
        "x": float(centre[0]),
        "y": float(centre[1]),
        "top": float(centre[2]),
    }


# ---------------------------------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------------------------------

_ALONG = np.linspace(-0.5, 0.5, 5)


def upright_box(x: float, y: float, yaw: float, size: Sequence[float], base: float) -> tuple[np.ndarray, np.ndarray]:
    """The lower and upper four corners of a box standing on ``base`` (a height), turned by ``yaw``; ``size`` = (w, d, h)."""
    c, s = np.cos(yaw), np.sin(yaw)
    w, d, h = size
    foot = np.array([[w / 2, d / 2], [-w / 2, d / 2], [-w / 2, -d / 2], [w / 2, -d / 2]])
    low = np.column_stack([foot @ np.array([[c, s], [-s, c]]) + [x, y], np.full(4, base)])
    return low, low + [0.0, 0.0, h]


def edge_points(centre: np.ndarray, axes: np.ndarray, size: Sequence[float]) -> np.ndarray:
    """Points along the twelve edges of a box with the given centre, axes (columns) and full sizes.

    More than its corners, so that the outline stays true through a lens that bends straight lines.
    """
    points = []
    for axis in range(3):
        a, b = (i for i in range(3) if i != axis)
        for sa in (-0.5, 0.5):
            for sb in (-0.5, 0.5):
                for t in _ALONG:
                    local = np.zeros(3)
                    local[axis], local[a], local[b] = t * size[axis], sa * size[a], sb * size[b]
                    points.append(local)
    return np.asarray(centre) + np.array(points) @ np.asarray(axes).T


def box_points(x: float, y: float, yaw: float, size: Sequence[float], base: float) -> np.ndarray:
    """Edge points of an upright box (see ``upright_box``)."""
    c, s = np.cos(yaw), np.sin(yaw)
    axes = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return edge_points(np.array([x, y, base + size[2] / 2.0]), axes, size)


def rectangle_points(x: float, y: float, z: float, yaw: float, size: Sequence[float]) -> np.ndarray:
    """Edge points of a horizontal rectangle at height ``z``."""
    return box_points(x, y, yaw, (size[0], size[1], 0.0), z)


def fit(
    misfit: Callable[[np.ndarray], float], start: Sequence[float], steps: Sequence[float], iterations: int = 3000
) -> tuple[np.ndarray, float]:
    """Downhill simplex from ``start``, its first simplex ``steps`` wide. Returns the best parameters and their misfit."""
    start = np.asarray(start, dtype=float)
    simplex = np.vstack([start, start + np.diag(steps)])
    result = minimize(
        misfit,
        start,
        method="Nelder-Mead",
        options={"xatol": 5e-5, "fatol": 1e-6, "maxiter": iterations, "initial_simplex": simplex},
    )
    return result.x, float(result.fun)


def trimmed_mean(values: Sequence[float], keep: float = 0.75) -> float:
    """The mean of the best ``keep`` of ``values``: a frame taken while the arm moved fast should not decide."""
    if not len(values):
        return 0.0
    ordered = np.sort(np.asarray(values, dtype=float))
    return float(ordered[: max(int(np.ceil(keep * len(ordered))), 1)].mean())
