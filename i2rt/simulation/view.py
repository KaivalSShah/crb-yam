"""Open the simulated station in MuJoCo's interactive viewer, with both camera feeds live.

On macOS the viewer needs ``mjpython`` (it ships with the mujoco package)::

    .venv/bin/mjpython -m i2rt.simulation.view                # Linux: python -m i2rt.simulation.view
    .venv/bin/mjpython -m i2rt.simulation.view --episode 40   # replay a recorded episode's commands
    .venv/bin/mjpython -m i2rt.simulation.view --task plug_outlet --episode 40   # ...with that task's objects on the table

Fly around with the mouse (left-drag orbits, right-drag pans, scroll zooms). The two pictures in
the window's lower corners are what the simulated ``overhead`` and ``right_wrist`` cameras record
right now -- lens, focus, noise and all, the same 640x480 frames ``YamStationEnv`` hands a policy.

The simulation runs in real time. A camera frame takes longer to draw than a control period lasts,
so the feeds are redrawn one camera at a time, a few times a second each, and the physics makes up
the time in between.

Without ``--episode`` the arm holds whatever the "Control" sliders in the right-hand panel command
(six joint targets and the gripper's motor), under the real arm's control law. You can also grab a link:
double-click it, then ctrl + right-drag.

With ``--task`` the station carries that task's objects (a folder under ``tasks/``), laid out as
one of its recorded episodes began -- as ``--episode`` began, if given. ``N`` starts over with
another layout, and the terminal says when the task is done.

Keys: ``K`` saves both camera frames to ``outputs/snapshots/``, ``R`` starts and stops recording,
``O`` hides or shows the feeds, ``N`` starts over, ``]`` / ``[`` look through the calibrated cameras
themselves, ``Esc`` returns to the free camera.

A recording is an episode folder in the real recorder's layout (``outputs/recordings/episode_NNNN``
with ``overhead/``, ``right_wrist/``, ``state.npy``, ``action.npy``, ``timestamp.npy``, ``meta.json``),
so everything that reads the real dataset reads it too. Both cameras are then rendered every 1/30 s
of simulated time, which runs the simulation slower than real time while it lasts.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mujoco
import mujoco.viewer
import numpy as np
import tyro

from i2rt.simulation import gripper, scene
from i2rt.simulation.dataset import DEFAULT_DATASET, SIM_ROOT, Episode, load_episodes
from i2rt.simulation.env import IMAGE_KEY, READY, STATE_KEY, EnvConfig, YamStationEnv

KEY_SNAPSHOT, KEY_FEEDS, KEY_RECORD, KEY_RESTART = ord("K"), ord("O"), ord("R"), ord("N")
FEED_SHARE = 0.5  # of the time, at the most, goes into drawing the camera feeds
MAX_LAG = 0.25  # seconds the simulation may fall behind the clock and still make them up


@dataclass
class Args:
    task: str | None = None
    """Put this task's objects on the table (a folder under ``tasks/``, e.g. ``plug_outlet``). Left out: the empty station."""
    episode: int | None = None
    """Replay this recorded episode (its number, as in ``episode_0040``): start from its first pose and send its commands."""
    dataset: Path | None = None
    """Where the recorded episodes are. Left out: the task's own, or the station's."""
    loop: bool = True
    """Start the episode over when it ends."""
    feeds: bool = True
    """Show the two simulated camera feeds in the viewer window."""
    feed_width: int = 400
    """Width in pixels of each feed as drawn in the window (frames are always rendered at 640x480)."""
    feed_hz: float = 15.0
    """How often, at the most, a feed is redrawn. In practice the time drawing takes sets the rate."""
    snapshots: Path = SIM_ROOT / "outputs" / "snapshots"
    recordings: Path = SIM_ROOT / "outputs" / "recordings"
    record: bool = False
    """Start recording as soon as the viewer opens (``R`` still stops and restarts it)."""
    duration: float | None = None
    """Close the viewer by itself after this many seconds (for scripted checks)."""


class _Recording:
    """One episode folder in the real recorder's layout, filled from the simulated arm and cameras."""

    def __init__(self, root: Path, env: YamStationEnv) -> None:
        taken = [int(p.name.split("_")[1]) for p in root.glob("episode_*") if p.name.split("_")[1].isdigit()]
        self.folder = root / f"episode_{max(taken, default=-1) + 1:04d}"
        self.cameras = env.config.cameras
        for camera in self.cameras:
            (self.folder / camera).mkdir(parents=True)
        self.fps = env.config.control_hz
        self.task = env.task.instruction if env.task is not None else "simulated"
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.times: list[float] = []

    def add(self, observation: dict, action: np.ndarray, time_s: float) -> None:
        for camera in self.cameras:
            frame = observation[IMAGE_KEY.format(camera)]
            path = self.folder / camera / f"{len(self.states):06d}.jpg"
            cv2.imwrite(str(path), frame[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.states.append(np.asarray(observation[STATE_KEY], dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.times.append(time_s)

    def finish(self) -> None:
        if not self.states:
            return
        np.save(self.folder / "state.npy", np.stack(self.states))
        np.save(self.folder / "action.npy", np.stack(self.actions))
        np.save(self.folder / "timestamp.npy", np.array(self.times))
        meta = {
            "fps": round(self.fps),
            "task": self.task,
            "joint_names": [f"joint_{i}" for i in range(1, 7)] + ["gripper"],
            "robot_type": "yam",
            "cameras": list(self.cameras),
            "image_size": [640, 480],
            "frames": len(self.states),
            "simulated": True,
        }
        (self.folder / "meta.json").write_text(json.dumps(meta, indent=2))  # last: marks the episode complete
        print(f"recorded {len(self.states)} frames to {self.folder}")


class _Feeds:
    """The camera pictures drawn over the viewer, and the keys that act on them."""

    def __init__(self, env: YamStationEnv, args: Args) -> None:
        self.env = env
        self.args = args
        self.visible = args.feeds
        self.save_requested = False
        self.latest: dict[str, np.ndarray] = {}
        self.record_toggled = args.record
        self.restart_requested = False
        self._saved = 0
        self._turn = 0  # which camera is redrawn next

    def on_key(self, key: int) -> None:
        if key == KEY_SNAPSHOT:
            self.save_requested = True
        elif key == KEY_FEEDS:
            self.visible = not self.visible
        elif key == KEY_RECORD:
            self.record_toggled = True
        elif key == KEY_RESTART:
            self.restart_requested = True

    def update(self, viewer: mujoco.viewer.Handle, frames: dict[str, np.ndarray] | None = None) -> None:
        """Redraw the feeds, from ``frames`` if the cameras were just rendered anyway.

        Otherwise one camera is rendered per call, in turn: the viewer stands still while a frame is
        drawn, and one frame is a shorter halt than two. A snapshot takes both at the same instant.
        """
        if not (self.visible or self.save_requested):
            viewer.clear_images()
            return
        cameras = self.env.config.cameras
        if frames is not None:
            self.latest = frames
        elif self.save_requested or len(self.latest) < len(cameras):
            self.latest = {camera: self.env.render(camera) for camera in cameras}
        else:
            camera = cameras[self._turn % len(cameras)]
            self._turn += 1
            self.latest[camera] = self.env.render(camera)
        if self.save_requested:
            self.save_requested = False
            self.args.snapshots.mkdir(parents=True, exist_ok=True)
            for camera, frame in self.latest.items():
                path = self.args.snapshots / f"{self._saved:04d}_{camera}.png"
                cv2.imwrite(str(path), frame[..., ::-1])
            print(f"saved camera frames {self._saved:04d} to {self.args.snapshots}")
            self._saved += 1
        window = viewer.viewport
        if not self.visible or window is None:
            viewer.clear_images()
            return
        width = min(self.args.feed_width, max(window.width // 2 - 20, 80))
        height = round(width * 0.75)
        images = []
        for i, (camera, frame) in enumerate(self.latest.items()):
            picture = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            cv2.putText(picture, camera, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            if frames is not None:  # being recorded
                cv2.circle(picture, (width - 16, 16), 7, (255, 40, 40), -1, cv2.LINE_AA)
            left = window.left + 10 if i == 0 else window.left + window.width - width - 10
            images.append((mujoco.MjrRect(left, window.bottom + 10, width, height), picture))
        viewer.set_images(images)


def _start(env: YamStationEnv, episode: Episode | None) -> None:
    """Start over: as ``episode`` began; or as the task lays things out; or, with neither, the arm ready over the table."""
    if episode is None and env.task is None:
        env.reset(READY, images=False)
    else:
        env.reset(images=False, episode=episode)


def main(args: Args) -> None:
    env = YamStationEnv(EnvConfig(), task=args.task)
    episode = None
    if args.episode is not None:
        dataset = args.dataset or (env.task.dataset if env.task is not None else None) or DEFAULT_DATASET
        by_name = {e.name: e for e in load_episodes(dataset)}
        name = f"episode_{args.episode:04d}"
        if name not in by_name:
            raise SystemExit(f"{name} not found under {dataset}")
        episode = by_name[name]
    _start(env, episode)
    done = False
    feeds = _Feeds(env, args)
    period = 1.0 / env.config.control_hz
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=feeds.on_key) as viewer:
        with viewer.lock():
            viewer.opt.geomgroup[:] = 0
            for group in scene.VIEWER_GROUPS:
                viewer.opt.geomgroup[group] = 1
            viewer.opt.sitegroup[:] = 0
            # The camera feeds blend the shadows of all the ceiling lights into one soft shadow; the
            # viewer draws shadow maps as they are, where one is cleaner than five overlapping.
            env.model.light_castshadow[1:] = False
            viewer.cam.lookat[:] = [0.45, 0.0, 0.10]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.1, 65.0, -22.0
        step, opened = 0, time.time()
        next_feed, due = 0.0, time.time()  # when the feeds are next redrawn; when the next control period starts
        recording: _Recording | None = None
        while viewer.is_running() and (args.duration is None or time.time() - opened < args.duration):
            start = time.time()
            with viewer.lock():
                if feeds.record_toggled:
                    feeds.record_toggled = False
                    if recording is None:
                        recording = _Recording(args.recordings, env)
                        print(f"recording to {recording.folder} (R stops)")
                    else:
                        recording.finish()
                        recording = None
                if feeds.restart_requested:
                    feeds.restart_requested = False
                    step, done = 0, False
                    _start(env, episode)
                if episode is not None:
                    step += 1
                    if step >= len(episode):
                        if not args.loop:
                            break
                        step, done = 0, False
                        _start(env, episode)
                    target = episode.action[step]
                else:
                    # Whatever the viewer's control sliders say: six joint targets and the gripper's motor angle.
                    ctrl = env.data.ctrl
                    target = np.append(ctrl[:6], gripper.opening_of(ctrl[6]))
                target = np.asarray(target, dtype=float)
                if recording is not None:
                    observation = env.step(target)
                    recording.add(observation, target, env.data.time)
                    feeds.update(
                        viewer, {camera: observation[IMAGE_KEY.format(camera)] for camera in env.config.cameras}
                    )
                else:
                    env.advance(target)
                    if start >= next_feed:
                        feeds.update(viewer)
                        # Drawing a camera frame overruns the control period, so the next one waits
                        # until the physics has had as long again to catch up with the clock.
                        next_feed = start + max(1.0 / args.feed_hz, (time.time() - start) / FEED_SHARE)
                # The gripper's slider shows what was asked for; what its motor is sent is the force limiter's business.
                env.data.ctrl[6] = gripper.angle_of(np.clip(target[6], 0.0, 1.0))
                if env.task is not None and env.success() != done:
                    done = not done
                    print(
                        f"{env.task.name}: {'done' if done else 'undone again'} at {env.data.time:.1f} s", flush=True
                    )
            viewer.sync()
            # Real time, by the clock rather than period by period: after an overrun the next periods
            # start at once until the time is made up. Too far behind (while recording, on a slow
            # machine), the debt is dropped and the simulation simply runs slow.
            due = max(due + period, time.time() - MAX_LAG)
            time.sleep(max(0.0, due - time.time()))
        if recording is not None:
            recording.finish()
    env.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
