"""The recorded teleop episodes the simulation is calibrated against, and the bare arm model.

An episode folder is what ``i2rt.robot_learning.episode_recorder`` writes: ``state.npy`` and
``action.npy`` (T x 7: six joint angles in radians and the gripper opening in [0, 1]),
``timestamp.npy``, ``meta.json`` and one 640x480 JPEG per frame for each camera.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np

from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml

SIM_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = SIM_ROOT.parents[1] / "datasets" / "plug_outlet_task"
CACHE_DIR = SIM_ROOT / ".cache"

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
FINGER_JOINTS = ("joint7", "joint8")
FINGER_TRAVEL = 0.0475  # metres along its slide where a linear_4310 finger is fully open: gripper state 1.0
# ...and where the two pads meet: gripper state 0.0. The model's pads pass through each other below this (they
# overlap by twice this at the slide's own zero); the real ones stop, and the real gripper finds its closed
# limit by closing until it stops.
FINGER_CLOSED = 0.00052
CAMERAS = ("overhead", "right_wrist")


@dataclass
class Episode:
    path: Path
    state: np.ndarray  # (T, 7): six joint angles [rad] + gripper opening in [0, 1]
    action: np.ndarray  # (T, 7): commanded joints + gripper
    timestamp: np.ndarray  # (T,) seconds since the episode started
    meta: dict

    @property
    def name(self) -> str:
        return self.path.name

    def image(self, camera: str, index: int) -> np.ndarray:
        """BGR uint8 frame, exactly as recorded (640x480)."""
        return cv2.imread(str(self.path / camera / f"{index:06d}.jpg"))

    def state_at(self, index: int, offset: float = 0.0) -> np.ndarray:
        """The joint state ``offset`` seconds after frame ``index`` (before it, if negative), interpolated."""
        if offset == 0.0:
            return self.state[index]
        when = self.timestamp[index] + offset
        return np.array([np.interp(when, self.timestamp, self.state[:, j]) for j in range(self.state.shape[1])])

    def __len__(self) -> int:
        return len(self.state)


def load_episodes(dataset_root: Path = DEFAULT_DATASET) -> list[Episode]:
    episodes = []
    for path in sorted(Path(dataset_root).glob("episode_*")):
        if not (path / "meta.json").is_file():
            continue
        episodes.append(
            Episode(
                path=path,
                state=np.load(path / "state.npy"),
                action=np.load(path / "action.npy"),
                timestamp=np.load(path / "timestamp.npy"),
                meta=json.loads((path / "meta.json").read_text()),
            )
        )
    if not episodes:
        raise SystemExit(f"no recorded episodes under {dataset_root}")
    return episodes


def robot_xml() -> str:
    """Path of the plain arm + gripper MJCF the real controller also uses."""
    return combine_arm_and_gripper_xml(ArmType.YAM, GripperType.LINEAR_4310)


def robot_model() -> mujoco.MjModel:
    """The bare arm + gripper (no scene): forward kinematics and gravity feed-forward."""
    return mujoco.MjModel.from_xml_path(robot_xml())


def robot_model_with_camera(parent_body: str | None = None, name: str = "calib") -> mujoco.MjModel:
    """The bare robot plus one camera declared with explicit intrinsics, for calibration renders.

    The camera hangs off the world, or off ``parent_body`` (the gripper, for the wrist camera).
    ``PinholeCamera.apply_to_model`` then moves it and sets its intrinsics without recompiling.
    """
    spec = mujoco.MjSpec.from_file(robot_xml())
    spec.visual.global_.offwidth = 1600
    spec.visual.global_.offheight = 1200
    spec.visual.map.znear = 0.002
    parent = spec.worldbody if parent_body is None else spec.body(parent_body)
    cam = parent.add_camera(name=name)
    cam.pos = [0, 0, 1]
    cam.resolution = [640, 480]
    cam.focal_pixel = [500, 500]
    cam.sensor_size = [0.0064, 0.0048]
    return spec.compile()


def set_robot_state(
    model: mujoco.MjModel, data: mujoco.MjData, state: np.ndarray, qadr: np.ndarray | None = None
) -> None:
    """Write a recorded 7-vector (6 joints + normalised gripper) into ``data.qpos`` and run FK."""
    if qadr is None:
        qadr = np.array([model.joint(name).qposadr[0] for name in (*ARM_JOINTS, *FINGER_JOINTS)])
    data.qpos[qadr[:6]] = state[:6]
    data.qpos[qadr[6:]] = FINGER_CLOSED + float(state[6]) * (FINGER_TRAVEL - FINGER_CLOSED)
    mujoco.mj_forward(model, data)


def gripper_poses(states: np.ndarray, model: mujoco.MjModel | None = None) -> tuple[np.ndarray, np.ndarray]:
    """World pose of the ``gripper`` body (the wrist camera's parent) for each recorded state.

    Returns rotations (N, 3, 3) and positions (N, 3). The gripper frame has +Z along the approach
    direction, +X to the right and +Y down, like a camera looking out between the fingers.
    """
    model = model or robot_model()
    data = mujoco.MjData(model)
    body = model.body("gripper").id
    qadr = np.array([model.joint(name).qposadr[0] for name in (*ARM_JOINTS, *FINGER_JOINTS)])
    rotations, positions = np.zeros((len(states), 3, 3)), np.zeros((len(states), 3))
    for i, state in enumerate(states):
        set_robot_state(model, data, state, qadr)
        rotations[i] = data.xmat[body].reshape(3, 3)
        positions[i] = data.xpos[body]
    return rotations, positions


def joint_speed(state: np.ndarray, window: int = 3) -> np.ndarray:
    """Largest joint movement [rad] over ``2 * window`` frames around each frame (inf at the ends)."""
    speed = np.full(len(state), np.inf)
    if len(state) > 2 * window:
        speed[window:-window] = np.abs(state[2 * window :, :6] - state[: -2 * window, :6]).max(axis=1)
    return speed


def select_still_frames(
    episodes: list[Episode],
    count: int,
    max_move: float = 0.012,
    gripper_open: bool = False,
    seed: int = 0,
    stride: int = 2,
    exclude: Collection[tuple[int, int]] = (),
) -> list[tuple[int, int]]:
    """(episode index, frame index) pairs where the arm is nearly still, spread over gripper poses.

    Stillness matters because a camera frame and the joint state logged with it are not captured at
    the same instant; diversity (farthest-point sampling of the gripper's position and heading)
    conditions every fit that uses the frames. ``gripper_open`` keeps only frames with the gripper
    fully open, i.e. with nothing held between the fingers. ``exclude`` leaves frames out: the
    sampling lands on much the same frames whatever its seed, so a check that is to use frames a
    fit did not see has to name the fit's.
    """
    model = robot_model()
    exclude = set(exclude)
    candidates, features = [], []
    for e, episode in enumerate(episodes):
        speed = joint_speed(episode.state)
        keep = [
            t
            for t in range(3, len(episode) - 3, stride)
            if speed[t] < max_move and (not gripper_open or episode.state[t, 6] > 0.95) and (e, t) not in exclude
        ]
        if not keep:
            continue
        rotations, positions = gripper_poses(episode.state[keep], model)
        candidates += [(e, t) for t in keep]
        features += [
            np.concatenate([p, 0.25 * r[:, 2], 0.25 * r[:, 0]]) for r, p in zip(rotations, positions, strict=True)
        ]
    features = np.array(features)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(candidates)))]
    dist = np.linalg.norm(features - features[chosen[0]], axis=1)
    while len(chosen) < min(count, len(candidates)):
        nxt = int(dist.argmax())
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(features - features[nxt], axis=1))
    return [candidates[i] for i in chosen]


def not_simulated(real: np.ndarray) -> np.ndarray:
    """Pixels of a real frame (RGB) showing the plug, the cardboard box or the outlet's tape, with a margin.

    All three are strongly coloured, and nothing that is simulated is: the arm is black, the table
    grey, the bench a pale wood.
    """
    hsv = cv2.cvtColor(real, cv2.COLOR_RGB2HSV)
    vivid = ((hsv[..., 1] > 95) & (hsv[..., 2] > 50)).astype(np.uint8)
    vivid = cv2.morphologyEx(vivid, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.dilate(vivid, np.ones((25, 25), np.uint8)) > 0


def median_frame(episodes: list[Episode], camera: str, per_episode: int = 8, seed: int = 0) -> np.ndarray:
    """Per-pixel median of frames sampled across the whole dataset (BGR uint8): the static scene."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = CACHE_DIR / f"median_{camera}_{len(episodes)}eps_{per_episode}.png"
    if key.is_file():
        return cv2.imread(str(key))
    rng = np.random.default_rng(seed)
    stack = np.stack(
        [
            episode.image(camera, int(t))
            for episode in episodes
            for t in rng.choice(len(episode), size=min(per_episode, len(episode)), replace=False)
        ]
    )
    median = np.median(stack, axis=0).astype(np.uint8)
    cv2.imwrite(str(key), median)
    return median
