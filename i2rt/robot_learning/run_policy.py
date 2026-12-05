"""Run a trained LeRobot policy (ACT, pi0.5, ...) on the real follower arm.

The policy is given what it was trained on -- the follower's joints, the overhead and right-wrist
camera frames and the task string -- 30 times a second, and its actions are sent to the arm as joint
targets, speed-limited the way teleop limits them. Press Enter to start the policy and Enter again
to stop it (the arm holds where it is); Ctrl+C quits (the arm goes limp ~400 ms later -- support it).
Type h then Enter to send the arm back to its starting pose (--home) with the gripper open, ready
for the next attempt; Enter on its own stops that too.

macOS (gs_usb, sudo to claim the USB device):
    sudo .venv/bin/python -m i2rt.robot_learning.run_policy --channel gsusb:<follower serial>

See what the policy would do without moving the arm (it prints each target instead of sending it):
    sudo .venv/bin/python -m i2rt.robot_learning.run_policy --channel gsusb:<follower serial> --dry-run

Have a machine with a faster GPU predict the actions (see ``policy_server`` for starting it there);
the arm, the cameras and every control stay here, and no model is loaded on this computer:
    python -m i2rt.robot_learning.run_policy --server localhost:8765 --channel gsusb:<follower serial>

To try a policy in simulation instead, use ``run_simulation.py``.
"""

import logging
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
import tyro

from i2rt.robot_learning.cameras import Camera, CameraRole, LatestFrames, Orientation
from i2rt.robot_learning.episode_recorder import IMAGE_HEIGHT, IMAGE_WIDTH
from i2rt.robot_learning.read_cameras import close_camera_window, show_cameras
from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.robot import Robot
from i2rt.robots.utils import ArmName, ArmType, GripperType, _load_arm_config

STATE_KEY = "observation.state"
IMAGE_KEY = "observation.images.{}"


@dataclass
class Args:
    policy_path: str = "outputs/yam_pi05_20261123_222406/checkpoints/007000/pretrained_model"
    """Checkpoint folder (the ``pretrained_model`` directory ``lerobot-train`` writes) or a Hub repo id.
    Not used with --server: the server chose its own checkpoint."""
    server: str = ""
    """host:port of a running ``policy_server`` (through an SSH tunnel: localhost:8765). Empty: the
    policy is loaded and run on this computer."""
    task: str = "pick the ball from the yellow cup and place the ball on top of the blue cup. make sure to grab the ball properly so it does not slip."
    """The instruction the policy was trained with."""
    channel: str = "can1"
    """Follower arm's CAN channel: a SocketCAN name, or gsusb:<adapter serial> on macOS."""
    arm: ArmName = "yam"
    gripper: str = "linear_4310"
    device: str = "auto"
    """``cuda``, ``mps`` or ``cpu``; ``auto`` picks the first available."""
    rate_hz: float = 30.0
    """Policy steps per second. Keep it at the rate the demonstrations were recorded at."""
    max_joint_speed: float = 2.0
    """Cap on how fast any arm joint target moves (rad/s), whatever the policy asks for. Same as teleop."""
    max_seconds: float = 30.0
    """The policy is stopped after this long (the demonstrations take about 9 s). Enter starts it again."""
    n_action_steps: int | None = None
    """How many actions of each predicted chunk are carried out before the policy looks again and
    predicts a new one. Left out, the checkpoint's own value is used (pi0.5 here: all 50, 1.7 s blind)."""
    home: tuple[float, ...] = (0.06, 1.12, 0.79, -0.25, -0.07, -0.07)
    """Arm joint angles (rad) that h + Enter returns to: by default the average pose the recorded
    demonstrations started from. The arm moves there in a straight line in joint space, through
    whatever is in the way."""
    home_speed: float = 0.5
    """How fast any joint moves on the way home (rad/s)."""
    dry_run: bool = False
    """Print the policy's targets instead of sending them: the arm holds its pose throughout."""
    overhead_index: int = 1
    overhead_orientation: Literal["ROTATE_0", "ROTATE_90", "ROTATE_180", "ROTATE_270"] = "ROTATE_0"
    right_wrist_index: int = 0
    right_wrist_orientation: Literal["ROTATE_0", "ROTATE_90", "ROTATE_180", "ROTATE_270"] = "ROTATE_180"


def _read_keys(running: threading.Event, homing: threading.Event) -> None:
    """Enter: flip ``running``, or call off a move home. h + Enter: stop the policy and move home."""
    while (line := sys.stdin.readline()) != "":  # "" is stdin closed
        if line.strip().lower() == "h":
            running.clear()
            homing.set()
        elif homing.is_set():
            homing.clear()
        elif running.is_set():
            running.clear()
        else:
            running.set()


def _observation(robot_state: np.ndarray, frames: LatestFrames) -> dict[str, np.ndarray] | None:
    """What the dataset holds for one frame: joints, and both cameras as 640x480 RGB. None until both have a frame."""
    observation = {STATE_KEY: np.asarray(robot_state, dtype=np.float32)}
    for role in (CameraRole.OVERHEAD, CameraRole.RIGHT_WRIST):
        frame = frames.get(role)
        if frame is None:
            return None
        resized = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
        observation[IMAGE_KEY.format(role.value)] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return observation


def run(args: Args, robot: Robot, frames: LatestFrames, policy: Any, n_arm: int) -> None:
    period = 1.0 / args.rate_hz
    max_step = args.max_joint_speed * period
    home = np.asarray(args.home, dtype=float)
    home_step = args.home_speed * period
    running = threading.Event()
    homing = threading.Event()
    threading.Thread(target=_read_keys, args=(running, homing), daemon=True).start()
    print(
        "Ready. Enter = start/stop the policy, h + Enter = move to the starting pose, Ctrl+C = quit."
        + (" DRY RUN: the arm will not move." if args.dry_run else ""),
        flush=True,
    )
    was_running = was_homing = False
    started = 0.0
    step = 0
    command = robot.get_joint_pos().copy()
    while True:
        tick = time.monotonic()
        chain = getattr(robot, "motor_chain", None)
        if chain is not None and not getattr(chain, "running", True):
            raise SystemExit("The arm's control loop stopped (motor fault or lost CAN). Quitting.")
        show_cameras(frames.get(CameraRole.OVERHEAD), frames.get(CameraRole.RIGHT_WRIST))

        if running.is_set() and was_running and tick - started > args.max_seconds:
            print(f"Stopped after {args.max_seconds:.0f} s (--max-seconds).", flush=True)
            running.clear()
        if running.is_set():
            homing.clear()
        if running.is_set() and not was_running:
            print("Policy ON.", flush=True)
            policy.reset()
            command = robot.get_joint_pos().copy()
            started, step = tick, 0
        elif was_running and not running.is_set():
            print("Policy OFF: arm holding.", flush=True)
            command = robot.get_joint_pos().copy()
            if not args.dry_run:
                robot.command_joint_pos(command)
        was_running = running.is_set()

        if homing.is_set() and not was_homing:
            print("Moving to the starting pose (Enter stops)." + (" DRY RUN: not moving." if args.dry_run else ""))
            command = robot.get_joint_pos().copy()
        elif was_homing and not homing.is_set() and not was_running:
            print("Stopped: arm holding.", flush=True)
            command = robot.get_joint_pos().copy()
            if not args.dry_run:
                robot.command_joint_pos(command)
        was_homing = homing.is_set()
        if was_homing:
            command[:n_arm] += np.clip(home - command[:n_arm], -home_step, home_step)
            command[n_arm:] = 1.0  # gripper open
            if not args.dry_run:
                robot.command_joint_pos(command)
            if args.dry_run or np.abs(home - command[:n_arm]).max() < 1e-6:
                print("At the starting pose. Enter starts the policy.", flush=True)
                homing.clear()
                was_homing = False

        if was_running:
            observation = _observation(robot.get_joint_pos(), frames)
            if observation is not None:
                # With an action-chunking policy this call is slow only when a new chunk is computed;
                # the arm holds its last target meanwhile.
                try:
                    action = np.asarray(policy(observation), dtype=np.float64)
                except (ConnectionError, RuntimeError) as error:
                    if not args.server:
                        raise
                    # No new actions from the server: stop the policy (the arm holds) rather than quit.
                    print(f"*** {error}\n*** Policy stopped. Enter tries again.", flush=True)
                    running.clear()
                    continue
                command[:n_arm] += np.clip(action[:n_arm] - command[:n_arm], -max_step, max_step)
                command[n_arm:] = np.clip(action[n_arm:], 0.0, 1.0)
                if args.dry_run:
                    if step % round(args.rate_hz) == 0:
                        print(f"  t={step / args.rate_hz:4.1f}s  target {np.round(action, 3)}", flush=True)
                    command = robot.get_joint_pos().copy()  # nothing was sent: keep the limit relative to the arm
                else:
                    robot.command_joint_pos(command)
                step += 1
        time.sleep(max(0.0, period - (time.monotonic() - tick)))


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO)
    n_arm = len(_load_arm_config(ArmType.from_string_name(args.arm)).motor_list)
    if len(args.home) != n_arm:
        raise SystemExit(f"--home needs {n_arm} joint angles, one per arm joint")
    cameras: dict[CameraRole, Camera] = {}
    frames = None
    try:
        # Everything slow happens before the arm starts: opening cameras and loading the policy hog the
        # GIL for seconds, which starves a running arm's control loop past the motors' 400 ms timeout.
        for role, index, orientation in (
            (CameraRole.OVERHEAD, args.overhead_index, args.overhead_orientation),
            (CameraRole.RIGHT_WRIST, args.right_wrist_index, args.right_wrist_orientation),
        ):
            camera = Camera(role, index, Orientation[orientation])
            if not camera.is_open():
                camera.close()
                raise SystemExit(f"{role.value} camera did not open on index {index}")
            cameras[role] = camera
        frames = LatestFrames(cameras)

        if args.server:
            from i2rt.robot_learning.policy_server import RemotePolicy

            if args.n_action_steps is not None and args.n_action_steps < 1:
                raise SystemExit("--n-action-steps must be at least 1")
            policy: Any = RemotePolicy(args.server, args.task, args.n_action_steps)
            print(f"Using the policy server at {args.server}. Warming up ...", flush=True)
        else:
            from i2rt.simulation.run_policy import LeRobotPolicy  # the same wrapper the simulated rollouts use

            print(f"Loading {args.policy_path} ...", flush=True)
            policy = LeRobotPolicy(args.policy_path, args.task, args.device)
            if args.n_action_steps is not None:
                chunk = getattr(policy.policy.config, "chunk_size", args.n_action_steps)
                if not 1 <= args.n_action_steps <= chunk:
                    raise SystemExit(f"--n-action-steps must be between 1 and the policy's chunk size ({chunk})")
                policy.policy.config.n_action_steps = args.n_action_steps  # read when the policy is reset
            print(f"Policy on {policy.device}. Warming up ...", flush=True)
        deadline = time.monotonic() + 10.0
        while (warmup := _observation(np.zeros(n_arm + 1), frames)) is None:
            if time.monotonic() > deadline:
                raise SystemExit("a camera opened but delivered no frame in 10 s")
            time.sleep(0.05)
        start = time.monotonic()
        policy.reset()
        try:
            policy(warmup)  # the first call compiles kernels and is far slower than the rest
        except ConnectionError as error:
            raise SystemExit(f"{error}\nIs the policy server running, and the SSH tunnel to it open?") from error
        first = time.monotonic() - start
        start = time.monotonic()
        policy.reset()
        policy(warmup)
        print(
            f"Computing one action chunk takes {time.monotonic() - start:.2f} s (first call: {first:.1f} s).",
            flush=True,
        )
        if args.server:
            print(
                f"  Of that the server spent {policy.last_inference:.2f} s predicting; "
                f"{policy.n_action_steps} actions of each chunk are carried out.",
                flush=True,
            )

        robot = get_yam_robot(
            channel=args.channel,
            arm_type=ArmType.from_string_name(args.arm),
            gripper_type=GripperType.from_string_name(args.gripper),
        )
        try:
            run(args, robot, frames, policy, n_arm)
        except KeyboardInterrupt:
            pass
        finally:
            robot.close()
    finally:
        if frames is not None:
            frames.close()
        for camera in cameras.values():
            camera.close()
        close_camera_window()


if __name__ == "__main__":
    main(tyro.cli(Args))
