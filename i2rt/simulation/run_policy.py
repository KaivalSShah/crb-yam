"""Run a trained LeRobot policy (ACT, pi0.5, ...) on the simulated station.

The simulation speaks the dataset's own format, so a policy trained on the recorded demonstrations
is given exactly what it was trained on -- ``observation.state``, ``observation.images.overhead``,
``observation.images.right_wrist`` and the task string -- and its actions drive the simulated arm
the way ``i2rt/robot_learning/run_policy.py`` drives the real one: joint targets, 30 times a second,
speed-limited. Each rollout starts from the pose a recorded episode started from.

With ``--task`` the station carries that task's objects (a folder under ``tasks/``), each rollout
starts the way a recorded episode of it did, and the rollout is scored by the task's own success
check. Without one the station is empty: a rollout then only shows what the policy does. Either
way a video of both simulated cameras is written.

    .venv/bin/python -m i2rt.simulation.run_policy --task plug_outlet --policy-path outputs/<run>/checkpoints/last/pretrained_model

Requires LeRobot.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

from i2rt.simulation.dataset import DEFAULT_DATASET, SIM_ROOT, Episode, load_episodes
from i2rt.simulation.env import IMAGE_KEY, STATE_KEY, YamStationEnv

SETTLE_STEPS = 15  # control periods the arm is held at its starting pose before the policy looks


@dataclass
class Args:
    policy_path: str
    """Checkpoint folder (the ``pretrained_model`` directory ``lerobot-train`` writes) or a Hub repo id."""
    task: str | None = None
    """The task to run it on (a folder under ``tasks/``, e.g. ``plug_outlet``). Left out: the empty station."""
    instruction: str | None = None
    """The sentence the policy is told. Left out: the task's, or the recorded episodes' own."""
    dataset: Path | None = None
    """Where the starting poses come from. Left out: the task's own demonstrations, or the station's."""
    episodes: int = 3
    """Rollouts. Each starts from the first pose of a recorded episode, drawn at random."""
    max_steps: int = 450
    """Control steps per rollout (30 Hz: 450 is 15 s)."""
    device: str = "auto"
    """``cuda``, ``mps`` or ``cpu``; ``auto`` picks the first available."""
    max_joint_speed: float = 2.0
    """Cap on how fast any arm joint target moves [rad/s], as on the real arm."""
    out: Path = SIM_ROOT / "outputs" / "policy_rollouts"
    seed: int = 0


class LeRobotPolicy:
    """A LeRobot checkpoint as a plain ``observation -> action`` function."""

    def __init__(self, path: str, task: str, device: str) -> None:
        try:
            import torch
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        except ImportError as error:
            raise SystemExit(f"LeRobot is not installed ({error}). Run: uv pip install lerobot") from error
        self._torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        config = PreTrainedConfig.from_pretrained(path)
        config.device = device
        self.policy = get_policy_class(config.type).from_pretrained(path, config=config)
        self.policy.to(device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            config, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}}
        )
        self.task = task

    def reset(self) -> None:
        self.policy.reset()

    def __call__(self, observation: dict) -> np.ndarray:
        torch = self._torch
        batch: dict = {"task": [self.task]}
        for key, value in observation.items():
            if key == STATE_KEY:
                batch[key] = torch.from_numpy(np.asarray(value, dtype=np.float32))[None]
            else:  # HWC uint8 -> 1CHW float in [0, 1], as LeRobot datasets deliver images
                batch[key] = torch.from_numpy(np.ascontiguousarray(value)).permute(2, 0, 1)[None].float() / 255.0
        with torch.inference_mode():
            action = self.postprocess(self.policy.select_action(self.preprocess(batch)))
        return action[0].to("cpu").numpy().astype(np.float64)


class _Video:
    """An mp4 of RGB frames, written as they come."""

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        try:
            import av  # PyAV: comes with LeRobot
        except ImportError as error:
            raise SystemExit(f"writing videos needs PyAV ({error}). Run: uv pip install av") from error
        self._av = av
        path.parent.mkdir(parents=True, exist_ok=True)
        self._container = av.open(str(path), "w")
        self._stream = self._container.add_stream("libx264", rate=round(fps))
        self._stream.width, self._stream.height, self._stream.pix_fmt = width, height, "yuv420p"
        self._stream.options = {"crf": "18"}

    def add(self, frame: np.ndarray) -> None:
        for packet in self._stream.encode(
            self._av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")
        ):
            self._container.mux(packet)

    def close(self) -> None:
        for packet in self._stream.encode():
            self._container.mux(packet)
        self._container.close()


def rollout(
    env: YamStationEnv,
    policy: Callable[[dict], np.ndarray],
    start_state: np.ndarray | None = None,
    max_steps: int = 450,
    max_joint_speed: float = 2.0,
    video: Path | None = None,
    episode: Episode | None = None,
) -> np.ndarray:
    """One rollout. Returns the joint states it went through, (max_steps + 1, 7).

    It starts as ``env.reset`` starts: as ``episode`` began (its pose, and with a task its layout),
    the arm at ``start_state`` if that is given. ``policy`` maps an observation (``env.step``'s) to
    seven targets; if it has a ``reset`` it is called first. With ``video``, the simulated cameras'
    frames are written there side by side. Whether a task got done is ``env.success()`` afterwards.
    """
    env.reset(start_state, images=False, episode=episode)
    start_state = env.joint_state().astype(float)
    for _ in range(SETTLE_STEPS):
        env.advance(start_state)
    observation = env.observe()
    if hasattr(policy, "reset"):
        policy.reset()
    cameras = [camera for camera in env.config.cameras if IMAGE_KEY.format(camera) in observation]
    step_limit = max_joint_speed / env.config.control_hz
    command = observation[STATE_KEY].astype(np.float64)
    states = [observation[STATE_KEY]]
    writer = None
    if video is not None and cameras:
        height, width = observation[IMAGE_KEY.format(cameras[0])].shape[:2]
        writer = _Video(video, width * len(cameras), height, env.config.control_hz)
    try:
        for _ in range(max_steps):
            action = np.asarray(policy(observation), dtype=np.float64)
            command[:6] += np.clip(action[:6] - command[:6], -step_limit, step_limit)
            command[6] = np.clip(action[6], 0.0, 1.0)
            observation = env.step(command)
            states.append(observation[STATE_KEY])
            if writer is not None:
                writer.add(np.hstack([observation[IMAGE_KEY.format(camera)] for camera in cameras]))
    finally:
        if writer is not None:
            writer.close()
    return np.array(states)


def main(args: Args) -> None:
    env = YamStationEnv(task=args.task)
    dataset = args.dataset or (env.task.dataset if env.task is not None else None) or DEFAULT_DATASET
    episodes = load_episodes(dataset)
    instruction = args.instruction or (env.task.instruction if env.task is not None else episodes[0].meta.get("task"))
    if not instruction:
        raise SystemExit(
            "neither a task nor the recorded episodes say what the policy is to be told: pass --instruction"
        )
    policy = LeRobotPolicy(args.policy_path, instruction, args.device)
    print(f"policy on {policy.device}; told: {instruction}", flush=True)
    rng = np.random.default_rng(args.seed)
    done = 0
    for i in range(args.episodes):
        episode = episodes[int(rng.integers(len(episodes)))]
        video = args.out / f"rollout_{i:03d}_{episode.name}.mp4"
        states = rollout(env, policy, None, args.max_steps, args.max_joint_speed, video, episode)
        travelled = np.degrees(np.abs(np.diff(states[:, :6], axis=0)).sum(axis=0).max())
        outcome = ""
        if env.task is not None:
            done += env.success()
            outcome = f"{env.task.name} {'done' if env.success() else 'not done'}; "
        print(
            f"rollout {i}: from the start of {episode.name}, {len(states) - 1} steps "
            f"({(len(states) - 1) / env.config.control_hz:.1f} s), {outcome}the busiest joint turned {travelled:.0f} deg; {video}",
            flush=True,
        )
    if env.task is not None:
        print(f"{env.task.name}: done in {done} of {args.episodes} rollouts")
    env.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
