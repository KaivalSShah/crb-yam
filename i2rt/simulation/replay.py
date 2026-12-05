"""Replay a recorded episode in the simulation, next to the real footage.

Two ways to drive the simulated arm:

* ``actions`` -- the arm starts where the episode did and is then driven only by the recorded
  *commands*, through the simulated motors. Nothing else from the recording is used, so how closely
  the simulated joints follow the real ones is a test of the arm's dynamics.
* ``states`` -- the arm is placed at the recorded joint *states* frame by frame, no physics. This
  isolates what the cameras see.

Either writes a side-by-side video (real | simulated, one row per camera) and prints how far the
simulated joints were from the real ones. The station is empty unless a task is named: without one
the plug, the cardboard box and the outlet appear on the real side only.

    python -m i2rt.simulation.replay --episode 40
    python -m i2rt.simulation.replay --episode 40 --task plug_outlet    # with the task's objects, laid out as the episode began

With a task the episode's commands meet its objects, and the replay says how far the task got. A
replay is open loop: nothing corrects the arm when an object is not exactly where it really was,
so a real success does not have to repeat.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import tyro

from i2rt.simulation.dataset import DEFAULT_DATASET, SIM_ROOT, Episode, load_episodes
from i2rt.simulation.env import IMAGE_KEY, EnvConfig, YamStationEnv


@dataclass
class Args:
    episode: int = 40
    """Episode number, as in ``episode_0040``."""
    drive: Literal["actions", "states"] = "actions"
    task: str | None = None
    """Put this task's objects on the table (a folder under ``tasks/``), laid out as the episode began."""
    dataset: Path | None = None
    """Where the recorded episodes are. Left out: the task's own, or the station's."""
    out: Path | None = None
    """Video path. Defaults to ``outputs/replays/<episode>_<drive>.mp4`` inside the simulation folder."""
    cameras: tuple[str, ...] = ("overhead", "right_wrist")
    every: int = 1
    """Render every n-th frame (the physics always runs on all of them)."""


@dataclass
class Replay:
    states: np.ndarray  # (T, 7) simulated joint states at the recorded frame times
    frames: dict[str, list[np.ndarray]]  # camera -> rendered RGB frames (possibly subsampled)
    frame_indices: list[int]


def replay_actions(env: YamStationEnv, episode: Episode, cameras: tuple[str, ...] = (), every: int = 1) -> Replay:
    """Drive the simulated arm with the episode's commands, from the episode's first pose (and layout, with a task)."""
    env.reset(images=False, episode=episode)
    states, frames, indices = [], {camera: [] for camera in cameras}, []
    for k in range(len(episode)):
        observation = None
        if k > 0:
            duration = float(episode.timestamp[k] - episode.timestamp[k - 1])
            if cameras:  # the frames a camera would deliver with this joint reading: its latency included
                observation = env.step(episode.action[k], duration=duration)
            else:
                env.advance(episode.action[k], duration=duration)
        states.append(env.joint_state())
        if cameras and k % every == 0:
            indices.append(k)
            for camera in cameras:
                frames[camera].append(observation[IMAGE_KEY.format(camera)] if observation else env.render(camera))
    return Replay(np.array(states), frames, indices)


def replay_states(env: YamStationEnv, episode: Episode, cameras: tuple[str, ...], every: int = 1) -> Replay:
    """Pose the arm at every recorded frame (no physics) and render it, each camera with its own latency."""
    states, frames, indices = [], {camera: [] for camera in cameras}, []
    for k in range(0, len(episode), every):
        indices.append(k)
        for camera in cameras:
            state = episode.state_at(k, -env.renderer(camera).image_model.latency)
            env.reset(state, images=False, episode=episode)  # a task's objects stay where the episode began
            frames[camera].append(env.render(camera))
        states.append(episode.state[k])
    return Replay(np.array(states), frames, indices)


def write_comparison_video(path: Path, episode: Episode, replay: Replay, fps: float = 30.0) -> None:
    """Side-by-side video: one row per camera, real on the left, simulation on the right."""
    try:
        import av
    except ImportError as error:
        raise SystemExit(f"writing videos needs PyAV ({error}). Run: uv pip install av") from error
    cameras = [camera for camera in replay.frames if replay.frames[camera]]
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=round(fps))
        stream.width, stream.height = 1280, 480 * len(cameras)
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18"}
        for i, k in enumerate(replay.frame_indices):
            rows = []
            for camera in cameras:
                real = cv2.cvtColor(episode.image(camera, k), cv2.COLOR_BGR2RGB)
                sim = replay.frames[camera][i].copy()
                label = f"real  {camera}  frame {k}"
                cv2.putText(real, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(sim, "simulation", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                rows.append(np.hstack([real, sim]))
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.vstack(rows), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def main(args: Args) -> None:
    env = YamStationEnv(EnvConfig(cameras=args.cameras), task=args.task)
    dataset = args.dataset or (env.task.dataset if env.task is not None else None) or DEFAULT_DATASET
    episodes = {episode.name: episode for episode in load_episodes(dataset)}
    name = f"episode_{args.episode:04d}"
    if name not in episodes:
        raise SystemExit(f"{name} not found under {dataset} (have {next(iter(episodes))} .. {list(episodes)[-1]})")
    episode = episodes[name]
    run = replay_actions if args.drive == "actions" else replay_states
    replay = run(env, episode, args.cameras, args.every)
    print(f"{name}: {len(episode)} frames, driven by recorded {args.drive}")
    if args.drive == "actions":
        rms = np.sqrt(((replay.states - episode.state) ** 2).mean(axis=0))
        degrees = ", ".join(f"{value:.2f}" for value in np.degrees(rms[:6]))
        print(f"  joint tracking error vs the real arm, rms [deg]: {degrees}")
        held = "" if env.task is not None else " (the real gripper closes on a plug the empty station lacks)"
        print(f"  gripper opening error, rms: {rms[6]:.3f}{held}")
        if env.task is not None:
            progress = ", ".join(
                f"{key} {value:.1f}" if isinstance(value, float) else f"{key} {value}"
                for key, value in env.progress().items()
            )
            print(f"  {env.task.name}: {'done' if env.success() else 'not done'} at the end ({progress})")
    stem = f"{name}_{args.drive}" if env.task is None else f"{env.task.name}_{name}_{args.drive}"
    out = args.out or SIM_ROOT / "outputs" / "replays" / f"{stem}.mp4"
    write_comparison_video(out, episode, replay, fps=30.0 / args.every)
    print(f"  wrote {out}")
    env.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
