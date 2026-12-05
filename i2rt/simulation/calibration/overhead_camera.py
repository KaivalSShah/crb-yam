"""Calibrate the overhead camera's pose from the arm's own silhouette.

The arm is the calibration target: it is black against a light-grey table, its shape is known
exactly, and its pose in every frame is given by the recorded joint angles. A candidate camera is
scored by rendering the arm's silhouette at a few dozen still frames spread over the workspace and
measuring how far it lies from the dark pixels of the real frames. A global search over "looking
down at the table from somewhere in front of the arm" is followed by local refinement at increasing
resolution.

The silhouettes alone leave one direction soft: the arm works in a slab of space 10-30 cm above the
table, and a camera that is a few centimetres lower and tilted a little more shows that slab almost
identically while shifting the table top underneath by 10 px. So the refinement also uses marks *on*
the table: the wrist camera, already calibrated, maps the coloured tape stuck to the table around
the outlet into world coordinates, and the overhead camera has to see that tape where the map says
it is. This ties both cameras to the one world frame, at table height as well as above it.

The lens is the EMEET C960's, unchanged since it was measured for the previous mounting (it records
1080p squashed to 640x480, hence the two focal lengths); only the camera's pose is fitted here.
Run ``wrist_camera`` first.

    python -m i2rt.simulation.calibration.overhead_camera
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np
import tyro
from scipy.optimize import differential_evolution, minimize

from i2rt.simulation import room
from i2rt.simulation.calibration.common import (
    RESULTS,
    RobotMasks,
    debug_path,
    load_camera,
    outline,
    photograph,
    wrist_views,
)
from i2rt.simulation.cameras import PinholeCamera, look_at_quat
from i2rt.simulation.dataset import (
    DEFAULT_DATASET,
    Episode,
    load_episodes,
    median_frame,
    robot_model_with_camera,
    select_still_frames,
    set_robot_state,
)

CAMERA = "overhead"
FX, FY, CX, CY = 381.15, 508.2, 320.0, 240.0
# Where the arm is compared: clear of the top rows (the clamps, cables and base plate behind the arm
# are as dark as the arm) and of the partition at the right edge.
REGION = np.array([[20, 48], [545, 48], [625, 300], [640, 480], [0, 480], [0, 48]], np.int32)
DISTAL = ("link3", "link4", "link5", "gripper", "tip_left", "tip_right")
CAP = 40.0  # px: beyond this a pixel is simply "wrong", however far
MARK_RESOLUTION = 0.001  # metres per texel of the wrist camera's map of the table marks
MARK_WEIGHT = 1.0  # px of silhouette error that one px of table-mark error is worth


@dataclass
class Args:
    dataset: Path = DEFAULT_DATASET
    frames: int = 60
    mark_frames: int = 900
    """Still wrist frames fused into the map of the table marks."""


def dark_mask(image: np.ndarray, background_grey: np.ndarray) -> np.ndarray:
    """Pixels much darker than the empty scene: the arm (and whatever else is black)."""
    grey = image.astype(np.float32).mean(axis=2)
    dark = ((grey < 0.5 * background_grey) & (grey < 60)).astype(np.uint8)
    return cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0


class SilhouetteScore:
    """Mean distance [px at 640x480] between rendered and photographed arm silhouettes."""

    def __init__(self, frames: list[tuple[np.ndarray, np.ndarray]], scale: float) -> None:
        self.scale = scale
        self.width, self.height = round(640 * scale), round(480 * scale)
        self.model = robot_model_with_camera()
        self.cam_id = self.model.camera("calib").id
        self.renderer = mujoco.Renderer(self.model, self.height, self.width)
        self.renderer.enable_segmentation_rendering()
        distal = {self.model.body(name).id for name in DISTAL}
        self.distal_geom = np.array([body in distal for body in self.model.geom_bodyid])
        region = np.zeros((480, 640), np.uint8)
        cv2.fillPoly(region, [REGION], 1)
        self.region = cv2.resize(region, (self.width, self.height), interpolation=cv2.INTER_NEAREST) > 0
        self.cap = CAP * scale
        self.poses, self.real, self.to_real = [], [], []
        for state, mask in frames:
            data = mujoco.MjData(self.model)
            set_robot_state(self.model, data, state)
            self.poses.append(data)
            small = cv2.resize(mask.astype(np.uint8), (self.width, self.height), interpolation=cv2.INTER_NEAREST) > 0
            small &= self.region
            self.real.append(small)
            self.to_real.append(np.minimum(cv2.distanceTransform((~small).astype(np.uint8), cv2.DIST_L2, 3), self.cap))

    def render(self, camera: PinholeCamera, index: int) -> tuple[np.ndarray, np.ndarray]:
        """(whole arm, distal links only) as boolean images for frame ``index``."""
        camera.apply_to_model(self.model, self.cam_id)
        data = self.poses[index]
        mujoco.mj_camlight(self.model, data)  # camera poses live in data
        self.renderer.update_scene(data, camera=self.cam_id)
        seg = self.renderer.render()
        geom = seg[..., 0]
        robot = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (geom >= 0)
        return robot, robot & self.distal_geom[np.clip(geom, 0, len(self.distal_geom) - 1)]

    def __call__(self, camera: PinholeCamera) -> float:
        total = 0.0
        for i, real in enumerate(self.real):
            robot, distal = self.render(camera, i)
            distal &= self.region
            # Rendered arm -> photographed arm uses the far links only: the upper arm's dark pixels
            # merge with the base hardware. Photographed -> rendered uses the whole arm.
            miss = self.to_real[i][distal].mean() if distal.any() else self.cap
            if not real.any():
                extra = 0.0
            elif robot.any():
                to_robot = cv2.distanceTransform((~robot).astype(np.uint8), cv2.DIST_L2, 3)
                extra = np.minimum(to_robot[real], self.cap).mean()
            else:
                extra = self.cap
            total += float(miss + extra) / (2 * self.scale)
        return float(total / len(self.real))

    def close(self) -> None:
        self.renderer.close()


def _coloured(image: np.ndarray, hue: float) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return (np.abs(hsv[..., 0].astype(np.float32) - hue) < 16) & (hsv[..., 1] > 110) & (hsv[..., 2] > 60)


def table_marks(episodes: list[Episode], frames: int) -> tuple[np.ndarray, float]:
    """Coloured tape on the table top around the outlet, mapped by the wrist camera: world points (N, 3), hue.

    A patch of the table is photographed from hundreds of wrist-camera poses onto the table plane.
    Only what really lies in that plane comes out the same from every pose; the outlet standing on
    it smears, and is dropped by asking for a small spread between the views.
    """
    camera = load_camera("right_wrist")
    masks = RobotMasks(cameras=("right_wrist",))
    views = wrist_views(episodes, select_still_frames(episodes, frames), camera, masks)
    masks.close()
    (x0, x1), (y0, y1), _ = room.OUTLET_VOLUME
    sheet = room.table_patch((x0 - 0.10, x1 + 0.10), (y0 - 0.10, y1 + 0.10))
    texture, _, spread = photograph(sheet, MARK_RESOLUTION, camera, views, max_distance=0.6, min_cosine=0.35)
    hsv = cv2.cvtColor(texture, cv2.COLOR_BGR2HSV)
    vivid = (hsv[..., 1] > 110) & (hsv[..., 2] > 60) & (spread < 8)
    if vivid.sum() < 300:
        raise SystemExit("no coloured marks on the table around the outlet to tie the cameras together with")
    hue = float(np.median(hsv[..., 0][vivid]))
    marks = cv2.morphologyEx(
        (vivid & _coloured(texture, hue)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    cv2.imwrite(str(debug_path("table_marks_map.png")), texture)
    return sheet.points(MARK_RESOLUTION)[marks > 0], hue


class MarkTie:
    """Mean distance [px] from where the table marks should appear in the overhead view to where they do."""

    def __init__(self, episodes: list[Episode], points: np.ndarray, hue: float) -> None:
        self.points = points
        # The marks never move and the arm starts every episode clear of them: a vote over the
        # episodes' first frames.
        votes = [_coloured(episode.image(CAMERA, 0), hue) for episode in episodes[::4]]
        self.mask = np.mean(votes, axis=0) > 0.5
        self.distance = cv2.distanceTransform((~self.mask).astype(np.uint8), cv2.DIST_L2, 5)

    def __call__(self, camera: PinholeCamera) -> float:
        uv = camera.project(self.points, np.zeros(3), np.eye(3))[:, :2].astype(np.float32)
        found = cv2.remap(self.distance, uv[:, :1], uv[:, 1:], cv2.INTER_LINEAR, borderValue=20.0)
        return float(np.minimum(found, 20.0).mean())


def _looking_at(p: np.ndarray) -> PinholeCamera:
    """Camera at p[:3] looking at the table point (p[3], p[4], 0), rolled by p[5]."""
    quat = look_at_quat(p[:3], np.array([p[3], p[4], 0.0]), roll=p[5])
    return PinholeCamera(CAMERA, [float(v) for v in p[:3]], [float(v) for v in quat], FX, FY, CX, CY)


def _nudged(base: PinholeCamera, p: np.ndarray) -> PinholeCamera:
    """``base`` moved by p[:3] metres and turned by the rotation vector p[3:6] in its own frame."""
    angle = float(np.linalg.norm(p[3:6]))
    twist = np.array([1.0, 0.0, 0.0, 0.0])
    if angle > 1e-12:
        mujoco.mju_axisAngle2Quat(twist, p[3:6] / angle, angle)
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, np.asarray(base.quat, dtype=float), twist)
    pos = [float(v) for v in np.asarray(base.pos) + p[:3]]
    return PinholeCamera(CAMERA, pos, [float(v) for v in quat], FX, FY, CX, CY)


def refine(camera: PinholeCamera, cost: Callable[[PinholeCamera], float]) -> PinholeCamera:
    for step in (0.02, 0.007):  # metres and radians
        base = camera
        simplex = np.vstack([np.zeros(6), step * np.eye(6)])
        result = minimize(
            lambda x, base=base: cost(_nudged(base, x)),
            np.zeros(6),
            method="Nelder-Mead",
            options={"maxiter": 500, "xatol": 1e-5, "fatol": 1e-5, "initial_simplex": simplex},
        )
        camera = _nudged(base, result.x)
    return camera


def overlay(
    camera: PinholeCamera, episodes: list[Episode], chosen: list[tuple[int, int]], score: SilhouetteScore
) -> None:
    tiles = []
    for i, (e, t) in enumerate(chosen[:12]):
        image = episodes[e].image(CAMERA, t)
        image[outline(score.render(camera, i)[0])] = (0, 255, 0)
        image[outline(score.real[i])] = (0, 0, 255)
        tiles.append(image)
    cv2.imwrite(
        str(debug_path("overhead_camera_fit.jpg")), np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, 12, 4)])
    )


def main(args: Args) -> None:
    started = time.time()
    episodes = load_episodes(args.dataset)
    background = median_frame(episodes, CAMERA).astype(np.float32).mean(axis=2)
    chosen = select_still_frames(episodes, args.frames, max_move=0.02, stride=3)
    frames = [(episodes[e].state[t], dark_mask(episodes[e].image(CAMERA, t), background)) for e, t in chosen]

    coarse = SilhouetteScore(frames[:16], scale=0.25)
    bounds = [(0.3, 1.6), (-0.5, 0.5), (0.6, 1.9), (0.0, 0.6), (-0.3, 0.3), (-0.3, 0.3)]
    found = differential_evolution(
        lambda p: coarse(_looking_at(p)), bounds, seed=0, popsize=14, maxiter=60, tol=1e-4, polish=False, init="sobol"
    )
    coarse.close()
    camera = _looking_at(found.x)
    print(f"global search: {found.fun:.2f} px after {found.nfev} cameras ({time.time() - started:.0f} s)")
    tie = MarkTie(episodes, *table_marks(episodes, args.mark_frames))
    print(f"table marks: {len(tie.points)} points, {tie(camera):.2f} px off after the global search")
    for scale in (0.5, 1.0):
        score = SilhouetteScore(frames, scale)
        camera = refine(camera, lambda candidate, score=score: score(candidate) + MARK_WEIGHT * tie(candidate))
        print(
            f"refined at {scale:g}x: silhouettes {score(camera):.2f} px, table marks {tie(camera):.2f} px, "
            f"position {np.round(camera.pos, 4)} ({time.time() - started:.0f} s)"
        )
        if scale < 1.0:
            score.close()
    camera.notes = {
        "method": "arm-silhouette alignment over still frames, tied to the wrist camera's map of the table marks; "
        "intrinsics carried over (EMEET C960, 1080p squashed to 4:3)",
        "frames": len(frames),
        "silhouette_error_px": round(score(camera), 3),
        "table_mark_error_px": round(tie(camera), 3),
    }
    camera.save(RESULTS / f"{CAMERA}_camera.json")
    overlay(camera, episodes, chosen, score)
    print(f"saved {RESULTS / f'{CAMERA}_camera.json'}")


if __name__ == "__main__":
    main(tyro.cli(Args))
