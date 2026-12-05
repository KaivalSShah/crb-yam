"""Fit the simulated arm's joint mechanics to how the real arm followed its commands.

Every recorded frame holds the command sent to the arm (``action``) and where the arm actually was
(``state``). Replaying the commands through the simulated motors and comparing the resulting joint
angles with the recorded ones identifies, per joint:

* ``frictionloss`` -- dry friction. It is what lets the real joints settle a little short of their
  targets and stay there;
* ``damping`` and ``armature`` -- viscous loss and reflected rotor inertia, which set the lag;
* an effective ``gravity_comp_factor`` (pitch joints only). The real controller scales its gravity
  feed-forward by fixed factors, but what reaches the joint also depends on things the controller's
  model lacks -- the wrist camera and its cable, torque-constant error. One number per joint, chosen
  so the simulated arm rests off its targets the way the real one does, stands in for all of it.

The motor gains (kp, kd) are the real ones and are not fitted. Joints are fitted one at a time, in
parallel, since each mostly affects its own tracking; a second pass picks up the coupling.

What this cannot reproduce: the plug in the gripper and the push against the outlet are not in the
simulation, so the last few millimetres of an insertion track worse than free motion does.

    python -m i2rt.simulation.calibration.dynamics
"""

from __future__ import annotations

import json
import multiprocessing
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro
from scipy.optimize import minimize

from i2rt.simulation import scene
from i2rt.simulation.calibration.common import RESULTS
from i2rt.simulation.dataset import DEFAULT_DATASET, Episode, load_episodes
from i2rt.simulation.env import EnvConfig, YamStationEnv

PITCH_JOINTS = (1, 2, 3)  # joints 2-4: the ones that carry gravity
FITTED = ("frictionloss", "damping", "armature", "gravity_comp_factor")


@dataclass
class Args:
    dataset: Path = DEFAULT_DATASET
    every: int = 3
    """Use every n-th episode."""
    passes: int = 2
    iterations: int = 90


def make_env() -> YamStationEnv:
    """The arm alone: no cameras, no room."""
    return YamStationEnv(EnvConfig(cameras=(), scene=scene.SceneOptions(backdrop=False)))


def simulate(env: YamStationEnv, episode: Episode) -> np.ndarray:
    """Simulated joint states (T, 7) at the recorded frame times, driven by the recorded commands."""
    env.reset(episode.state[0], images=False)
    states = [env.joint_state()]
    for k in range(1, len(episode)):
        env.advance(episode.action[k], duration=float(episode.timestamp[k] - episode.timestamp[k - 1]))
        states.append(env.joint_state())
    return np.array(states)


def tracking_error(env: YamStationEnv, episodes: list[Episode]) -> np.ndarray:
    """RMS of (simulated - recorded) per joint [rad] and for the gripper opening, over all frames."""
    differences = np.concatenate([simulate(env, episode) - episode.state for episode in episodes])
    return np.sqrt((differences**2).mean(axis=0))


def _fit_joint(job: tuple[int, dict, Path, int, int]) -> tuple[int, dict]:
    """Worker: fit one joint's parameters with the others held at ``params``."""
    joint, params, dataset, every, iterations = job
    episodes = load_episodes(dataset)[::every]
    env = make_env()
    fit_gravity = joint in PITCH_JOINTS
    start = [np.log(params[key][joint]) for key in ("frictionloss", "damping", "armature")]
    if fit_gravity:
        start.append(params["gravity_comp_factor"][joint])

    def apply(x: np.ndarray) -> dict:
        trial = json.loads(json.dumps(params))
        for key, value in zip(("frictionloss", "damping", "armature"), x[:3], strict=True):
            trial[key][joint] = float(np.exp(value))
        if fit_gravity:
            trial["gravity_comp_factor"][joint] = float(x[3])
        return trial

    def loss(x: np.ndarray) -> float:
        if np.abs(x[:3] - start[:3]).max() > 4.0:  # keep the search within e^4 of the starting values
            return 1.0
        env.set_dynamics(apply(x))
        return float(tracking_error(env, episodes)[joint])

    steps = [0.5, 0.5, 0.5] + ([0.1] if fit_gravity else [])
    result = minimize(
        loss,
        np.array(start),
        method="Nelder-Mead",
        options={
            "maxiter": iterations,
            "xatol": 1e-3,
            "fatol": 1e-6,
            "initial_simplex": np.vstack([start, np.array(start) + np.diag(steps)]),
        },
    )
    return joint, apply(result.x)


def main(args: Args) -> None:
    started = time.time()
    params = json.loads(json.dumps(scene.dynamics_parameters()))
    notes = params.pop("notes", {})  # the gripper's fit keeps its own notes in the same file: they stay
    episodes = load_episodes(args.dataset)[:: args.every]
    env = make_env()
    env.set_dynamics(params)
    before = tracking_error(env, episodes)
    print(f"{len(episodes)} episodes; tracking error rms before [rad]: {np.round(before[:6], 4).tolist()}", flush=True)
    with multiprocessing.get_context("spawn").Pool(6) as pool:
        for sweep in range(args.passes):
            jobs = [(joint, params, args.dataset, args.every, args.iterations) for joint in range(6)]
            for joint, fitted in pool.map(_fit_joint, jobs):
                for key in FITTED:
                    params[key][joint] = fitted[key][joint]
            env.set_dynamics(params)
            error = tracking_error(env, episodes)
            print(
                f"pass {sweep + 1}: tracking error rms [rad]: {np.round(error[:6], 4).tolist()} "
                f"({time.time() - started:.0f} s)",
                flush=True,
            )
    held_out = load_episodes(args.dataset)[1 :: args.every]
    check = tracking_error(env, held_out)
    params["notes"] = {
        **notes,
        "method": "per-joint Nelder-Mead on command-replay tracking error; kp/kd are the real motor gains",
        "episodes_fitted": len(episodes),
        "tracking_rms_rad_before": [round(float(v), 5) for v in before[:6]],
        "tracking_rms_rad_fitted": [round(float(v), 5) for v in error[:6]],
        "tracking_rms_rad_held_out": [round(float(v), 5) for v in check[:6]],
    }
    (RESULTS / "dynamics.json").write_text(json.dumps(params, indent=2) + "\n")
    for key in FITTED:
        print(f"  {key}: {np.round(params[key], 4).tolist()}")
    print(f"held-out episodes: {np.round(check[:6], 4).tolist()}\nsaved {RESULTS / 'dynamics.json'}")


if __name__ == "__main__":
    main(tyro.cli(Args))
