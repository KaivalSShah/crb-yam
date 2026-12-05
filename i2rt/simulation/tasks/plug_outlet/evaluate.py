"""How far each recorded episode gets when its commands are replayed blind, start to end.

Nothing but the commands and the starting layout comes from the recording, so this counts what the
simulation does on its own: whether the plug is taken off the box, whether its blades are set down
on the outlet, and whether it is left standing in it. The README's replay rows are this script's.

    python -m i2rt.simulation.tasks.plug_outlet.evaluate
"""

from __future__ import annotations

import multiprocessing
from dataclasses import dataclass

import numpy as np
import tyro

from i2rt.simulation.env import EnvConfig, YamStationEnv

HOLDING = 0.45  # the gripper reads less than this once it has closed on the plug
LIFTED_AFTER = 45  # frames after the gripper closes by which the plug is in the hand and off the box
AT_THE_TOP = 3.0  # mm: the blade tips this near the height of the outlet's top...
NEAR_THE_SOCKET = 30.0  # ...with the plug this near the socket sideways, is "set down on the outlet"
SETTLE_STEPS = 30  # control periods the last command is held for after the recording ends


@dataclass
class Args:
    workers: int = 4
    episodes: tuple[int, ...] = ()
    """Episode numbers to replay; every episode with a layout when empty."""


def replay(names: list[str]) -> dict[str, dict]:
    """Per episode: taken, set down, seated, and the gripper's reading while holding against the recorded one."""
    env = YamStationEnv(EnvConfig(cameras=()), task="plug_outlet")
    episodes = {episode.name: episode for episode in env.task.episodes()}
    results = {}
    for name in names:
        episode = episodes[name]
        closed = np.flatnonzero(episode.state[:, 6] < HOLDING)
        lifted_at = int(closed[0]) + LIFTED_AFTER if len(closed) else None
        taken, set_down, reading = False, False, None
        env.reset(images=False, episode=episode)
        for k in range(1, len(episode)):
            env.advance(episode.action[k], duration=float(episode.timestamp[k] - episode.timestamp[k - 1]))
            progress = env.progress()
            if k == lifted_at and progress["held"] and progress["off_the_box"]:
                taken = True
                reading = (float(env.joint_state()[6]), float(episode.state[k, 6]))
            if taken and progress["held"]:
                near = progress["sideways_mm"] < NEAR_THE_SOCKET
                set_down = set_down or (abs(progress["blades_in_mm"]) < AT_THE_TOP and near)
        for _ in range(SETTLE_STEPS):
            env.advance(episode.action[-1])
        results[name] = {"taken": taken, "set_down": set_down, "seated": bool(env.success()), "reading": reading}
    return results


def main(args: Args) -> None:
    env = YamStationEnv(EnvConfig(cameras=()), task="plug_outlet")
    names = sorted(episode.name for episode in env.task.episodes() if episode.name in env.task.layouts)
    if args.episodes:
        names = [name for name in names if int(name.split("_")[-1]) in args.episodes]
    workers = max(1, min(args.workers, len(names)))
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(replay, [names[i::workers] for i in range(workers)])
    results = {name: result for part in parts for name, result in part.items()}
    readings = np.array([result["reading"] for result in results.values() if result["reading"] is not None])
    seated = sorted(int(name.split("_")[-1]) for name, result in results.items() if result["seated"])
    print(f"recorded commands replayed, open loop, in {len(results)} episodes:")
    print(f"  the plug is taken off the box and held: {sum(result['taken'] for result in results.values())}")
    print(f"  ...and its blades are set down on the outlet: {sum(result['set_down'] for result in results.values())}")
    print(f"  ...and it is left standing in the outlet:     {len(seated)}  (episodes {seated})")
    if len(readings):
        simulated, recorded = np.median(readings, axis=0)
        print(f"  gripper reading while holding the plug: {simulated:.3f} simulated, {recorded:.3f} recorded")


if __name__ == "__main__":
    main(tyro.cli(Args))
