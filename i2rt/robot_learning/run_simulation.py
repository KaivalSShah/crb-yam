"""Open the simulated station in the viewer, or run a trained LeRobot policy in it.

    .venv/bin/mjpython i2rt/robot_learning/run_simulation.py --task plug_outlet     # no policy: the viewer, both camera feeds live
    .venv/bin/python i2rt/robot_learning/run_simulation.py --task plug_outlet --policy-path outputs/<run>/checkpoints/last/pretrained_model

The station is the one that recorded ``datasets/plug_outlet_task``. ``--task`` puts a task's
objects on its table (a folder under ``i2rt/simulation/tasks``): the rollout then starts the way a
recorded episode of that task did and is scored by the task's own success check. Without it the
station is empty, and the video only shows what the policy does. Everything lives in
``i2rt/simulation`` (see its README); this is a shortcut to two of its entry points, ``view`` and
``run_policy``.
"""

from dataclasses import dataclass
from pathlib import Path

import tyro

from i2rt.simulation import view
from i2rt.simulation.dataset import DEFAULT_DATASET, load_episodes
from i2rt.simulation.env import YamStationEnv
from i2rt.simulation.run_policy import LeRobotPolicy, rollout


@dataclass
class Args:
    policy_path: str | None = None
    """Checkpoint folder (the ``pretrained_model`` directory ``lerobot-train`` writes) or a Hub repo id.
    Left out, no policy runs: the station opens in the interactive viewer (macOS: run with mjpython)."""
    task: str | None = None
    """The task on the table (a folder under ``i2rt/simulation/tasks``, e.g. ``plug_outlet``). Left out: nothing."""
    instruction: str | None = None
    """The sentence the policy is told. Left out: the task's, or the recorded episodes' own."""
    episode: int | None = None
    """The recorded episode the rollout starts like, as in ``episode_0040``. Left out: the first one recorded."""
    max_steps: int = 450
    """Control steps (30 Hz: 450 is 15 s)."""
    device: str = "auto"
    video: Path = Path("run_simulation.mp4")


def main(args: Args) -> None:
    if args.policy_path is None:
        view.main(view.Args(task=args.task))
        return
    env = YamStationEnv(task=args.task)
    task = env.task
    episodes = {episode.name: episode for episode in (task.episodes() if task else load_episodes(DEFAULT_DATASET))}
    name = next(iter(episodes)) if args.episode is None else f"episode_{args.episode:04d}"
    if name not in episodes:
        raise SystemExit(f"{name} was not recorded (have {next(iter(episodes))} .. {list(episodes)[-1]})")
    instruction = args.instruction or (task.instruction if task else episodes[name].meta.get("task"))
    if not instruction:
        raise SystemExit(
            "neither a task nor the recorded episodes say what the policy is to be told: pass --instruction"
        )
    policy = LeRobotPolicy(args.policy_path, instruction, args.device)
    states = rollout(env, policy, max_steps=args.max_steps, video=args.video, episode=episodes[name])
    outcome = f"; {task.name} {'done' if env.success() else 'not done'}" if task else ""
    print(
        f"{len(states) - 1} steps from the start of {name} ({(len(states) - 1) / 30:.1f} s){outcome}; video: {args.video}"
    )
    env.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
