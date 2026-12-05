"""The simulated station as an environment with the real robot's interface.

Observations and actions use the dataset's conventions, so a policy trained on the recorded
demonstrations runs here unchanged and sim rollouts can be recorded in the same format:

* action: 7 floats -- six joint position targets [rad] and the gripper opening in [0, 1] (1 = open)
* ``observation.state``: 7 floats -- the six measured joint angles and the measured gripper opening
* ``observation.images.overhead`` / ``observation.images.right_wrist``: 480x640x3 uint8 RGB

One ``step`` is one control period of the recorded data (1/30 s by default). Inside it the physics
runs at 480 Hz with the real arm's control law: each motor's own PD loop toward the target plus a
gravity feed-forward computed from the arm model, scaled by the per-joint factors the real arm uses.

The station is empty unless it is given a task (``YamStationEnv(task="plug_outlet")``, a folder under
``tasks/``): the task puts its objects on the table, lays them out at every ``reset`` and says when
it is done (``success``). Nothing else about the environment changes with it.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field

import mujoco
import numpy as np

from i2rt.simulation import gripper, scene
from i2rt.simulation.dataset import Episode
from i2rt.simulation.rendering import CameraRenderer, make_renderers
from i2rt.simulation.task import Task, load_task

STATE_KEY = "observation.state"
IMAGE_KEY = "observation.images.{}"
HOME = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])  # the arm folded over its base, gripper open
READY = np.array([0.05, 0.64, 0.20, 0.245, 0.0, 0.0, 1.0])  # where the recorded episodes typically start
COMMAND_LIMIT_BUFFER = scene.COMMAND_LIMIT_BUFFER


@dataclass
class EnvConfig:
    control_hz: float = 30.0
    """Rate at which actions arrive (the dataset's frame rate)."""
    camera_latency: bool = True
    """Deliver each camera's frame as old as the real camera's are (``ImageModel.latency``). The real
    recordings pair every joint reading with frames that stale, so a policy trained on them expects
    it. Off pairs each state with a frame of the same instant."""
    interpolate_targets: bool = True
    """Ramp each motor target from the previous action to the new one over the step, as the real
    command stream between two recorded frames does. Off holds the new target for the step."""
    cameras: tuple[str, ...] = ("overhead", "right_wrist")
    supersample: int = 2
    seed: int = 0
    """Seeds what a task draws at ``reset`` (which layout), so that a run repeats."""
    scene: scene.SceneOptions = field(default_factory=scene.SceneOptions)


class YamStationEnv:
    def __init__(self, config: EnvConfig | None = None, task: str | Task | None = None) -> None:
        """``task``: a folder name under ``tasks/`` or a ``Task``; left out, the station is empty."""
        self.config = config or EnvConfig()
        self.task = load_task(task)
        self.rng = np.random.default_rng(self.config.seed)
        self.model = scene.build_model(self.config.scene, self.task)
        self.data = mujoco.MjData(self.model)
        self.dynamics = scene.dynamics_parameters()
        self._arm_qpos = np.array([self.model.joint(j).qposadr[0] for j in scene.ARM_JOINTS])
        self._arm_dof = np.array([self.model.joint(j).dofadr[0] for j in scene.ARM_JOINTS])
        self._finger_qpos = np.array([self.model.joint(j).qposadr[0] for j in scene.FINGER_JOINTS])
        self._arm_act = np.array([self.model.actuator(f"motor{i + 1}").id for i in range(6)])
        self.gripper = gripper.GripperControl(self.model, self.dynamics)
        # The real controller clips arm targets to the model's joint limits widened by a buffer
        # (get_yam_robot's "safety buffer") before they reach the motors; the motors never see more.
        arm_range = np.array([self.model.joint(name).range for name in scene.ARM_JOINTS])
        self._command_range = (arm_range[:, 0] - COMMAND_LIMIT_BUFFER, arm_range[:, 1] + COMMAND_LIMIT_BUFFER)
        self._gravity_factor = np.asarray(self.dynamics["gravity_comp_factor"], dtype=float)
        # The real controller computes gravity torques from the plain arm + gripper model: it knows
        # nothing of the wrist camera or of whatever the gripper is holding, and neither does this.
        self._gravity_model = scene.build_gravity_model()
        self._gravity_data = mujoco.MjData(self._gravity_model)
        self._renderers: dict[str, CameraRenderer] = {}
        self._frames: dict[str, collections.deque] = {}  # per camera: the latest frames, oldest first
        self._frame_delay: dict[str, tuple[int, int]] = {}  # per camera: (substeps into a period, whole periods)
        self._target = HOME.copy()
        self._substeps = max(1, round(1.0 / (self.config.control_hz * self.model.opt.timestep)))
        self.reset()

    def set_dynamics(self, params: dict) -> None:
        """Change joint mechanics on the live model (used by ``calibration/dynamics.py``)."""
        self.dynamics.update(params)
        dyn = self.dynamics
        self.model.dof_armature[self._arm_dof] = dyn["armature"]
        self.model.dof_damping[self._arm_dof] = dyn["damping"]
        self.model.dof_frictionloss[self._arm_dof] = dyn["frictionloss"]
        self.gripper.set_dynamics()
        self._gravity_factor = np.asarray(dyn["gravity_comp_factor"], dtype=float)
        mujoco.mj_setConst(self.model, self.data)

    # ---- state -------------------------------------------------------------------------------------
    def reset(
        self, joint_state: np.ndarray | None = None, images: bool = True, episode: Episode | None = None
    ) -> dict:
        """Start over: the task's objects laid out afresh and the arm at rest.

        ``episode`` starts as that recorded episode did: its layout, if the task knows it, and its
        first pose. Without one the task draws a layout of its own. ``joint_state`` (7 values, dataset
        convention) puts the arm somewhere else than the task or the episode would; with neither a
        task nor an episode the arm starts at home.
        """
        mujoco.mj_resetData(self.model, self.data)
        self._frames.clear()
        start = None if episode is None else np.asarray(episode.state[0], dtype=float)
        if self.task is not None:
            start = self.task.reset(self.model, self.data, self.rng, episode)
        if joint_state is not None:
            start = joint_state
        state = HOME if start is None else np.asarray(start, dtype=float)
        self.data.qpos[self._arm_qpos] = state[:6]
        self.gripper.reset(self.data, state[6])
        self._control_tick = 0
        self._target = state.copy()
        self._write_targets(self._target, control=False)
        mujoco.mj_forward(self.model, self.data)
        self._apply_gravity_feedforward()
        return self.observe(images=images)

    def joint_state(self) -> np.ndarray:
        """Measured joints in the dataset's convention: six angles and the gripper opening in [0, 1]."""
        return np.concatenate([self.data.qpos[self._arm_qpos], [self.gripper.opening(self.data)]]).astype(np.float32)

    # ---- control ------------------------------------------------------------------------------------
    def _write_targets(self, target: np.ndarray, control: bool = True) -> None:
        """Send the motors their targets. The gripper's goes through the arm's control loop (``control``: it runs now)."""
        self.data.ctrl[self._arm_act] = np.clip(target[:6], self._command_range[0], self._command_range[1])
        self.gripper.step(self.data, float(np.clip(target[6], 0.0, 1.0)), control)

    def _apply_gravity_feedforward(self) -> None:
        gd = self._gravity_data
        gd.qpos[:6] = self.data.qpos[self._arm_qpos]
        gd.qpos[6:8] = self.data.qpos[self._finger_qpos]
        gd.qvel[:] = 0.0
        mujoco.mj_forward(self._gravity_model, gd)
        self.data.qfrc_applied[self._arm_dof] = gd.qfrc_bias[:6] * self._gravity_factor

    def step(self, action: np.ndarray, duration: float | None = None) -> dict:
        """Apply one action for one control period (or ``duration`` seconds) and return the observation.

        The joint state in the observation is the one at the end of the step; each camera frame is
        the one that camera would have delivered with it, i.e. exposed ``latency`` earlier.
        """
        self.advance(action, duration, capture=True)
        observation: dict = {STATE_KEY: self.joint_state()}
        for camera, frames in self._frames.items():
            delay = self._frame_delay[camera][1]
            observation[IMAGE_KEY.format(camera)] = frames[max(len(frames) - 1 - delay, 0)]
        return observation

    def advance(self, action: np.ndarray, duration: float | None = None, capture: bool = False) -> None:
        """Run the physics for one control period toward ``action``.

        Without ``capture`` nothing is rendered: for dynamics work and the interactive viewer, where
        the cameras' frames would only cost time. With it, each camera takes its frame at the moment
        within the period that its latency calls for.
        """
        action = np.asarray(action, dtype=float)
        substeps = self._substeps if duration is None else max(1, round(duration / self.model.opt.timestep))
        previous = self._target
        capture_at = {}
        if capture:
            self._ensure_frames()
            # A frame ``lag`` substeps old at the end of a period was exposed ``lag % period`` substeps
            # before the end of some earlier period; taking one frame per period at that offset and
            # handing out the one from ``lag // period`` periods ago gives exactly that.
            capture_at = {camera: max(substeps - remainder, 1) for camera, (remainder, _) in self._frame_delay.items()}
        for i in range(substeps):
            blend = (i + 1) / substeps if self.config.interpolate_targets else 1.0
            # The real control loop runs at ~250 Hz: every other step here. It refreshes the gravity
            # feed-forward and decides what the gripper's motor is sent (the force limiter).
            control = self._control_tick % gripper.CONTROL_SUBSTEPS == 0
            self._control_tick += 1
            self._write_targets(previous + blend * (action - previous), control)
            if control:
                self._apply_gravity_feedforward()
            mujoco.mj_step(self.model, self.data)
            for camera, index in capture_at.items():
                if index == i + 1:
                    self._frames[camera].append(self.render(camera))
        self._target = action.copy()

    # ---- task --------------------------------------------------------------------------------------
    def success(self) -> bool:
        """Whether the task is done, as things stand (never, without a task)."""
        return self.task is not None and bool(self.task.success(self.model, self.data))

    def progress(self) -> dict[str, float | bool]:
        """The task's own measurements of how far along it is (see ``Task.progress``)."""
        return {} if self.task is None else self.task.progress(self.model, self.data)

    def _make_renderers(self) -> None:
        if not self._renderers:
            paints = None if self.task is None else self.task.paints()
            self._renderers = make_renderers(self.model, self.config.supersample, self.config.cameras, paints)

    def _ensure_frames(self) -> None:
        """Start each camera's frame history with the present view (after a reset there is no past)."""
        if self._frames:
            return
        self._make_renderers()
        for camera in self.config.cameras:
            latency = self._renderers[camera].image_model.latency if self.config.camera_latency else 0.0
            lag = round(latency / self.model.opt.timestep)
            self._frame_delay[camera] = (lag % self._substeps, lag // self._substeps)
            self._frames[camera] = collections.deque([self.render(camera)], maxlen=lag // self._substeps + 2)

    # ---- observation -------------------------------------------------------------------------------
    def render(self, camera: str, noise: bool = True) -> np.ndarray:
        """What ``camera`` records right now (RGB). ``noise=False`` leaves out sensor noise and flicker."""
        self._make_renderers()
        return self._renderers[camera].render(self.data, noise=noise)

    def renderer(self, camera: str) -> CameraRenderer:
        self._make_renderers()
        return self._renderers[camera]

    def randomize_appearance(self, rng: np.random.Generator | None, **limits: float) -> None:
        """Jitter both cameras' poses, paints and exposure for domain randomisation; ``None`` restores the calibration.

        The calibration has residuals of a few millimetres and a few grey levels; training or
        evaluating across perturbations of that size keeps a policy from leaning on the exact values.
        ``limits`` are passed to ``CameraRenderer.randomize`` (``shift``, ``tilt``, ``colour``, ``exposure``).
        """
        self._make_renderers()
        for renderer in self._renderers.values():
            renderer.randomize(rng, **limits)
        mujoco.mj_forward(self.model, self.data)  # camera poses live in data

    def observe(self, images: bool = True) -> dict:
        """The state and both cameras' views as of this instant (no camera latency: there is no past to show)."""
        obs: dict = {STATE_KEY: self.joint_state()}
        if images:
            for camera in self.config.cameras:
                obs[IMAGE_KEY.format(camera)] = self.render(camera)
        return obs

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers = {}
