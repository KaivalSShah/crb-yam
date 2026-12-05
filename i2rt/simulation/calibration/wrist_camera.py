"""Calibrate the wrist camera from the recorded footage: its pose on the gripper and its lens.

No checkerboard is needed. The arm's forward kinematics gives the gripper's pose for every frame,
so the only unknowns are the camera's pose *in the gripper frame* (hand-eye) and its intrinsics --
twelve numbers shared by every frame. Two kinds of evidence pin them down:

* **The room.** SIFT features are matched between a few hundred still frames taken from very
  different gripper poses and chained into tracks. Each track is one fixed point of the room; for a
  candidate camera it is triangulated from all its views and re-projected (the points themselves
  are eliminated, a "variable projection" bundle adjustment). This fixes the camera's orientation
  and lens tightly, but its position on the gripper only weakly: sliding the camera along the
  gripper moves every triangulated point with it.
* **The fingers.** They are rigidly attached a few centimetres from the lens, so where their
  silhouette falls in the image fixes the camera's position. Frames with the gripper fully open are
  rendered through the candidate camera and compared with the dark finger shapes in the footage.

The two are alternated: fingers move the position, the room refits orientation and lens.

    python -m i2rt.simulation.calibration.wrist_camera
"""

from __future__ import annotations

import time
from collections.abc import Collection
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import tyro
from scipy.optimize import least_squares, minimize

from i2rt.simulation.calibration.common import RESULTS, RobotSilhouette, chamfer, debug_path, outline
from i2rt.simulation.cameras import PinholeCamera
from i2rt.simulation.dataset import DEFAULT_DATASET, Episode, gripper_poses, load_episodes, select_still_frames

CAMERA = "right_wrist"
# Parameter vector: rotation vector (3) and position (3) of the camera in the gripper frame, in
# OpenCV camera axes, then fx, fy, cx, cy, k1, k2.
SCALES = np.array([0.05, 0.05, 0.05, 0.02, 0.02, 0.02, 30.0, 30.0, 10.0, 10.0, 0.05, 0.05])
POSE, POSITION = slice(0, 6), slice(3, 6)


@dataclass
class Args:
    dataset: Path = DEFAULT_DATASET
    frames: int = 260
    """Still frames to match features across, spread over the gripper poses of the whole dataset."""
    finger_frames: int = 70
    rounds: int = 4
    workers: int = 8


# ---------------------------------------------------------------------------------------------------
# Feature tracks
# ---------------------------------------------------------------------------------------------------


def extract_features(episodes: list[Episode], frames: list[tuple[int, int]]) -> list[tuple[np.ndarray, np.ndarray]]:
    """SIFT keypoints (N, 2) and descriptors for each frame, after local contrast equalisation."""
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.02, edgeThreshold=12)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    features = []
    for e, t in frames:
        grey = clahe.apply(cv2.cvtColor(episodes[e].image(CAMERA, t), cv2.COLOR_BGR2GRAY))
        keypoints, descriptors = sift.detectAndCompute(grey, None)
        features.append((np.array([k.pt for k in keypoints], np.float32).reshape(-1, 2), descriptors))
    return features


_FEATURES: list = []


def _init_worker(features: list) -> None:
    global _FEATURES
    _FEATURES = features


def _match_pair(pair: tuple[int, int]) -> tuple[int, int, np.ndarray] | None:
    """Mutual ratio-test matches between two frames that also agree with one epipolar geometry."""
    i, j = pair
    (points_a, desc_a), (points_b, desc_b) = _FEATURES[i], _FEATURES[j]
    if desc_a is None or desc_b is None or len(desc_a) < 20 or len(desc_b) < 20:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = [
        (m.queryIdx, m.trainIdx) for m, n in matcher.knnMatch(desc_a, desc_b, k=2) if m.distance < 0.78 * n.distance
    ]
    back = {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(desc_b, desc_a, k=2) if m.distance < 0.78 * n.distance}
    good = np.array([(q, t) for q, t in forward if back.get(t, -1) == q], dtype=int).reshape(-1, 2)
    if len(good) < 16:
        return None
    a, b = points_a[good[:, 0]], points_b[good[:, 1]]
    moved = np.linalg.norm(a - b, axis=1) > 3.0  # a feature that did not move is on the gripper itself
    if moved.sum() < 16:
        return None
    good, a, b = good[moved], a[moved], b[moved]
    _, inliers = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 2.0, 0.999)
    if inliers is None or inliers.sum() < 14:
        return None
    return i, j, good[inliers.ravel().astype(bool)]


def build_tracks(matches: list[tuple[int, int, np.ndarray]]) -> list[list[tuple[int, int]]]:
    """Chain pairwise matches into tracks of (frame, keypoint), keeping those seen once per frame in >= 3 frames."""
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(x: tuple[int, int]) -> tuple[int, int]:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, pairs in matches:
        for q, t in pairs:
            a, b = find((i, int(q))), find((j, int(t)))
            if a != b:
                parent[a] = b
    groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x in list(parent):
        groups.setdefault(find(x), []).append(x)
    tracks = []
    for members in groups.values():
        frames = [f for f, _ in members]
        if len(members) >= 3 and len(set(frames)) == len(frames):
            tracks.append(sorted(members))
    return tracks


# ---------------------------------------------------------------------------------------------------
# The room: bundle adjustment with the points eliminated
# ---------------------------------------------------------------------------------------------------


class RoomFit:
    """Reprojection residuals of the feature tracks for a candidate camera."""

    def __init__(
        self,
        tracks: list[list[tuple[int, int]]],
        features: list[tuple[np.ndarray, np.ndarray]],
        gripper_rot: np.ndarray,
        gripper_pos: np.ndarray,
    ) -> None:
        self.gripper_rot, self.gripper_pos = gripper_rot, gripper_pos
        self.count = len(tracks)
        self.frame = np.concatenate([[f for f, _ in track] for track in tracks])
        self.track = np.concatenate([[k] * len(track) for k, track in enumerate(tracks)])
        self.pixel = np.concatenate([[features[f][0][p] for f, p in track] for track in tracks]).astype(float)
        self.keep = np.ones(self.count, bool)

    def _camera_poses(self, cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rotation = self.gripper_rot @ cv2.Rodrigues(cam[:3])[0]  # camera -> world, per frame
        centre = self.gripper_pos + self.gripper_rot @ cam[3:6]
        return rotation, centre

    def triangulate(self, cam: np.ndarray) -> np.ndarray:
        """The point closest to all of a track's viewing rays, for every track (count, 3)."""
        rotation, centre = self._camera_poses(cam)
        matrix = np.array([[cam[6], 0, cam[8]], [0, cam[7], cam[9]], [0, 0, 1.0]])
        ideal = cv2.undistortPoints(self.pixel.reshape(-1, 1, 2), matrix, np.array([cam[10], cam[11], 0, 0, 0.0]))
        rays = np.einsum("nij,nj->ni", rotation[self.frame], np.c_[ideal.reshape(-1, 2), np.ones(len(self.pixel))])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        across = np.eye(3)[None] - rays[:, :, None] * rays[:, None, :]
        normal = np.zeros((self.count, 3, 3))
        rhs = np.zeros((self.count, 3))
        np.add.at(normal, self.track, across)
        np.add.at(rhs, self.track, np.einsum("nij,nj->ni", across, centre[self.frame]))
        return np.linalg.solve(normal + 1e-9 * np.eye(3), rhs[..., None])[..., 0]

    def residuals(self, cam: np.ndarray) -> np.ndarray:
        """Reprojection error [px] of every observation (N, 2) with each track's point at its best position."""
        points = self.triangulate(cam)
        rotation, centre = self._camera_poses(cam)
        local = np.einsum("nji,nj->ni", rotation[self.frame], points[self.track] - centre[self.frame])
        depth = local[:, 2]
        ideal = local[:, :2] / depth[:, None]
        r2 = (ideal**2).sum(axis=1)
        radial = 1 + cam[10] * r2 + cam[11] * r2**2
        projected = np.stack([cam[6] * ideal[:, 0] * radial + cam[8], cam[7] * ideal[:, 1] * radial + cam[9]], axis=1)
        error = projected - self.pixel
        error[depth <= 0.01] = 50.0
        return error

    def track_error(self, cam: np.ndarray) -> np.ndarray:
        squared = (self.residuals(cam) ** 2).sum(axis=1)
        total, seen = np.zeros(self.count), np.zeros(self.count)
        np.add.at(total, self.track, squared)
        np.add.at(seen, self.track, 1)
        return np.sqrt(total / seen)

    def fit(self, cam: np.ndarray, free: np.ndarray, evaluations: int = 40) -> tuple[np.ndarray, float]:
        """Least-squares refinement of the ``free`` parameters; returns the camera and its median error [px]."""
        used = self.keep[self.track]

        def cost(x: np.ndarray) -> np.ndarray:
            candidate = cam.copy()
            candidate[free] = x
            return np.clip(self.residuals(candidate)[used], -40, 40).ravel()

        result = least_squares(
            cost, cam[free], loss="soft_l1", f_scale=2.0, x_scale=SCALES[free], max_nfev=evaluations
        )
        fitted = cam.copy()
        fitted[free] = result.x
        return fitted, float(np.median(np.linalg.norm(self.residuals(fitted)[used], axis=1)))


# ---------------------------------------------------------------------------------------------------
# The fingers
# ---------------------------------------------------------------------------------------------------


def finger_mask(image: np.ndarray) -> np.ndarray:
    """The gripper's fingers in a wrist frame: the large black shapes that reach the bottom edge."""
    grey = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    dark = cv2.morphologyEx((grey < 38).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    mask = np.zeros(dark.shape, bool)
    for i in range(1, count):
        _, top, _, height, area = stats[i]
        if top + height >= image.shape[0] - 2 and area > 1500:
            mask |= labels == i
    return mask


def _edges(mask: np.ndarray) -> np.ndarray:
    edges = outline(mask)
    edges[-10:], edges[:, :3], edges[:, -3:] = False, False, False  # the image border is not a finger edge
    return edges


class FingerFit:
    """How far the rendered finger outlines are from the photographed ones, over frames with the gripper open."""

    CAP = 30.0

    @staticmethod
    def choose(
        episodes: list[Episode], count: int, seed: int = 1, exclude: Collection[tuple[int, int]] = ()
    ) -> list[tuple[int, int]]:
        """(episode index, frame index) of still frames with the gripper open, two an episode at the most."""
        rng = np.random.default_rng(seed)
        exclude = set(exclude)
        frames = []
        for e, episode in enumerate(episodes):
            s = episode.state
            still = [
                t
                for t in range(5, len(s) - 5, 5)
                if s[t, 6] > 0.95 and np.abs(s[t + 3, :6] - s[t - 3, :6]).max() < 0.02 and (e, t) not in exclude
            ]
            frames += [(e, int(t)) for t in rng.choice(still, size=min(2, len(still)), replace=False)] if still else []
        return [frames[i] for i in rng.permutation(len(frames))[:count]]

    def __init__(
        self, episodes: list[Episode], count: int, seed: int = 1, exclude: Collection[tuple[int, int]] = ()
    ) -> None:
        self.frames = self.choose(episodes, count, seed, exclude)
        self.silhouette = RobotSilhouette("gripper")
        self.tips = self.silhouette.body_ids("tip_left", "tip_right")
        self.real = [(episodes[e].state[t], _edges(finger_mask(episodes[e].image(CAMERA, t)))) for e, t in self.frames]

    def outline_error(self, camera: PinholeCamera) -> float:
        """Mean distance [px] between the rendered and the photographed finger outlines."""
        errors = []
        for state, real_edges in self.real:
            labels = self.silhouette.render(camera, state)
            errors.append(chamfer(_edges(np.isin(labels, self.tips)), real_edges, self.CAP))
        return float(np.mean(errors))

    def cost(self, cam: np.ndarray) -> float:
        return self.outline_error(to_camera(cam))

    def fit(self, cam: np.ndarray) -> tuple[np.ndarray, float]:
        """Move the camera's position on the gripper to line the finger outlines up (Nelder-Mead)."""

        def cost(x: np.ndarray) -> float:
            candidate = cam.copy()
            candidate[POSITION] = x
            return self.cost(candidate)

        start = cam[POSITION]
        simplex = np.vstack([start, start + 0.01 * np.eye(3)])
        result = minimize(
            cost,
            start,
            method="Nelder-Mead",
            options={"initial_simplex": simplex, "maxiter": 250, "xatol": 1e-4, "fatol": 1e-3},
        )
        fitted = cam.copy()
        fitted[POSITION] = result.x
        return fitted, float(result.fun)

    def overlay(self, cam: np.ndarray, episodes: list[Episode], path: Path) -> None:
        camera = to_camera(cam)
        tiles = []
        for (e, t), (state, _) in list(zip(self.frames, self.real, strict=True))[:8]:
            image = episodes[e].image(CAMERA, t)
            image[outline(self.silhouette.render(camera, state) > 0)] = (0, 255, 0)
            tiles.append(image)
        cv2.imwrite(str(path), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])]))


def to_camera(cam: np.ndarray) -> PinholeCamera:
    return PinholeCamera.from_opencv(CAMERA, cam[:3], cam[3:6], cam[6:12], parent_body="gripper")


def initial_camera(fx: float, tilt_deg: float) -> np.ndarray:
    """A guess: on top of the gripper's front, pitched down, a 16:9 sensor squashed to 4:3."""
    return np.array([-np.radians(tilt_deg), 0, 0, 0.0, -0.07, 0.08, fx, fx / 0.75, 319.5, 239.5, 0.0, 0.0])


def main(args: Args) -> None:
    started = time.time()
    episodes = load_episodes(args.dataset)
    frames = select_still_frames(episodes, args.frames)
    features = extract_features(episodes, frames)
    states = np.array([episodes[e].state[t] for e, t in frames])
    gripper_rot, gripper_pos = gripper_poses(states)
    pairs = [
        (i, j)
        for i in range(len(frames))
        for j in range(i + 1, len(frames))
        if 0.03 < np.linalg.norm(gripper_pos[i] - gripper_pos[j]) < 0.45
    ]
    with Pool(args.workers, initializer=_init_worker, initargs=(features,)) as pool:
        matches = [m for m in pool.map(_match_pair, pairs, chunksize=64) if m is not None]
    tracks = build_tracks(matches)
    room_fit = RoomFit(tracks, features, gripper_rot, gripper_pos)
    print(f"{len(frames)} frames, {len(matches)} matched pairs, {len(tracks)} tracks ({time.time() - started:.0f} s)")

    # The room alone, from a grid of starting guesses (focal length and pitch): the cost has local minima.
    everything = np.ones(12, bool)
    best = None
    for fx in (230.0, 290.0, 360.0, 450.0):
        for tilt in (10.0, 25.0, 40.0):
            cam, median = room_fit.fit(initial_camera(fx, tilt), everything)
            if best is None or median < best[1]:
                best = (cam, median)
    cam = best[0]
    for limit in (6.0, 4.0):  # drop tracks that are not one fixed point (moved objects, reflections) and refit
        room_fit.keep = room_fit.track_error(cam) < limit
        cam, median = room_fit.fit(cam, everything, evaluations=60)
    print(f"room only: median reprojection {median:.2f} px over {room_fit.keep.sum()} tracks")

    finger_fit = FingerFit(episodes, args.finger_frames)
    orientation_and_lens = np.ones(12, bool)
    orientation_and_lens[POSITION] = False
    for round_ in range(args.rounds):
        cam, fingers = finger_fit.fit(cam)
        cam, median = room_fit.fit(cam, orientation_and_lens)
        print(
            f"round {round_}: fingers {fingers:.2f} px, room {median:.2f} px | position {np.round(cam[3:6], 4)} "
            f"tilt {np.degrees(-cam[0]):.1f} deg f {cam[6]:.1f} {cam[7]:.1f} c {cam[8]:.1f} {cam[9]:.1f} "
            f"k {cam[10]:+.4f} {cam[11]:+.4f}"
        )
    camera = to_camera(cam)
    camera.notes = {
        "method": "feature-track bundle adjustment (orientation, lens) alternated with finger-silhouette alignment (position)",
        "frames": len(frames),
        "tracks": int(room_fit.keep.sum()),
        "room_median_reprojection_px": round(median, 3),
        "finger_outline_error_px": round(finger_fit.cost(cam), 3),
    }
    camera.save(RESULTS / f"{CAMERA}_camera.json")
    finger_fit.overlay(cam, episodes, debug_path("wrist_camera_fingers.jpg"))
    print(f"saved {RESULTS / f'{CAMERA}_camera.json'} ({time.time() - started:.0f} s)")


if __name__ == "__main__":
    main(tyro.cli(Args))
