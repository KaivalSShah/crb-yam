"""Fit the simulated gripper's drive to how the real gripper's reading moved while it held something.

A gripper's reading is its motor's angle. With something rigid between the pads the motor still
turns: in the recordings the reading dips well past the opening at which the pads met the object,
creeps back as the force limiter relaxes the motor, and stays below where a rigid gripper would
stop. How far and how fast is the drive: the give between motor and pads, in its two stages, and
the friction that holds a squeeze the motor is no longer asked for (``gripper.py``).

The fit runs on a bench, not at the station: the gripper alone -- the same motor loop, force limiter,
springs and pad linings, built by the same ``gripper.add_drive`` -- closing on a block between its
pads, driven by each episode's recorded gripper commands. Nothing else in the station matters to
the reading, and a bench steps a hundred times faster. Fitted:

* ``gripper_stiffness`` -- the give of racks and fingers, with the pads' lining pressed solid;
* ``pad_lining``, ``pad_stiffness`` -- how far the lining stands proud, and how soft it starts;
* ``gripper_friction``, ``gripper_load_friction`` -- the drive's friction running free, and how much
  more of it each Nm of squeeze adds;
* the block's width, which is the task's business and only reported here: what the pads felt.

The gains, the torque limit, the gearing and the force limiter are the real gripper's own and are
not fitted. One thing the readings cannot say is where the pads first *touch*: a reading that follows
its command looks the same with or without something lightly held. But in some recordings the
operator closed only just onto the object, the motor never pushed, and the object was carried all
the same. The widest such hold, over every recorded grasp, is a reading at which the pads were
already on the object and pressing enough to carry it, and the fit is held to that: its pads touch
a little before that reading (``CARRYING``).

    python -m i2rt.simulation.calibration.gripper
"""

from __future__ import annotations

import functools
import json
import multiprocessing
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import tyro
from scipy.optimize import minimize

from i2rt.simulation import gripper, robot_visuals, scene
from i2rt.simulation.calibration.common import RESULTS
from i2rt.simulation.dataset import ARM_JOINTS, DEFAULT_DATASET, FINGER_CLOSED, FINGER_TRAVEL, load_episodes, robot_xml

FITTED = ("gripper_stiffness", "pad_lining", "pad_stiffness", "gripper_friction", "gripper_load_friction")
# Where the search starts, how big a first step is, and the range it stays in; the block's width comes last.
START = (16.0, 0.0012, 40000.0, 0.15, 0.3, 0.0318)
STEP = (3.0, 0.0003, 15000.0, 0.05, 0.15, 0.0005)
LOWEST = (4.0, 0.0002, 5000.0, 0.02, 0.0, 0.028)
HIGHEST = (60.0, 0.0030, 300000.0, 0.25, 0.8, 0.036)
CLOSED_BELOW = 0.45  # a reading under this is the gripper closed on something
HELD_AT = 0.140  # m out along the gripper's axis: where the recordings' gripper held its object's middle...
HELD_HALF_SIZE = (0.015, 0.022)  # ...and half the object's size there, across the pads and along them
JAW_STROKE = 2.0 * (FINGER_TRAVEL - FINGER_CLOSED)  # m between the printed pad faces per unit of reading
OBJECT_MASS = 0.040  # kg: what the recordings' gripper held
CARRYING = 0.001  # of reading: the pads meet the object this much before the widest hold that carried it


@dataclass
class Args:
    dataset: Path = DEFAULT_DATASET
    iterations: int = 500
    workers: int = 8


@dataclass
class Grasp:
    """One episode's gripper: what it was told and what it read, from just before it closed to just after it opened."""

    name: str
    time: np.ndarray  # s, per frame
    command: np.ndarray  # opening asked for
    reading: np.ndarray  # opening reported
    closing: np.ndarray  # masks over the frames: the transient as it closes...
    holding: np.ndarray  # ...the hold...
    opening: np.ndarray  # ...and the release

    @property
    def weight(self) -> np.ndarray:
        return (
            2.0 * self.closing
            + 1.0 * self.holding
            + 1.0 * self.opening
            + 0.3 * ~(self.closing | self.holding | self.opening)
        )


def grasps(dataset: Path) -> list[Grasp]:
    found = []
    for episode in load_episodes(dataset):
        reading = episode.state[:, 6]
        closed = np.flatnonzero(reading < CLOSED_BELOW)
        if len(closed) < 60:
            continue  # it never took anything
        # The first time it closed, to when it next opened: closed again later, it has let the object go.
        first = int(closed[0])
        last = first + int(np.argmax(np.append(reading[first:] >= CLOSED_BELOW, True))) - 1
        if last - first < 60:
            continue
        begin, end = max(first - 30, 0), min(last + 30, len(episode))
        frames = np.arange(begin, end)
        found.append(
            Grasp(
                name=episode.name,
                time=np.asarray(episode.timestamp[begin:end], dtype=float),
                command=np.asarray(episode.action[begin:end, 6], dtype=float),
                reading=np.asarray(reading[begin:end], dtype=float),
                closing=(frames >= first - 15) & (frames < first + 40),
                holding=(frames >= first + 40) & (frames < max(last - 15, first + 41)),
                opening=(frames >= last - 15) & (frames < last + 15),
            )
        )
    return found


@functools.cache
def bench() -> tuple[mujoco.MjModel, gripper.GripperControl]:
    """The arm's own gripper, built as the station builds it, on an arm that cannot move; between its pads a
    loose block. One a process: ``replay`` writes the drive and the block's width onto it."""
    source = Path(robot_xml())
    plain = mujoco.MjModel.from_xml_path(str(source))
    data = mujoco.MjData(plain)
    mujoco.mj_forward(plain, data)
    spec = mujoco.MjSpec.from_file(str(source))
    scene.set_solver(spec, scene.SceneOptions())
    spec.option.gravity = [0.0, 0.0, 0.0]  # the fingers slide across it at any pose the arm takes
    robot_visuals.add_materials(spec)
    robot_visuals.paint_robot(spec, source, scene.MESH_CACHE)
    robot_visuals.add_finger_colliders(spec, source, scene.MESH_CACHE)
    # The plain model's own motors and its saved poses go, and the arm's joints with them: what is left of the
    # arm is a stand. ``add_drive`` brings the gripper's real drive.
    for element in (*spec.actuators, *spec.keys, *(spec.joint(name) for name in ARM_JOINTS)):
        spec.delete(element)
    # Loose, and as light as what the recordings held: the lining's softness is set against its mass.
    hand = data.body("gripper")
    block = spec.worldbody.add_body(name="block", quat=hand.xquat)
    block.pos = hand.xpos + hand.xmat.reshape(3, 3) @ [0.0, 0.0, HELD_AT]
    block.add_freejoint()
    block.add_geom(
        name="block", type=mujoco.mjtGeom.mjGEOM_BOX, size=[START[-1] / 2.0, *HELD_HALF_SIZE], mass=OBJECT_MASS
    )
    dynamics = {key: value for key, value in scene.dynamics_parameters().items() if key != "notes"}
    gripper.add_drive(spec, dynamics)
    model = spec.compile()
    return model, gripper.GripperControl(model, dynamics)


def replay(dynamics: dict, width: float, grasp: Grasp) -> np.ndarray:
    """The bench's reading at each of a grasp's frames, driven by its recorded commands as the station drives it."""
    model, control = bench()
    control.dynamics.update(dynamics)
    control.set_dynamics()
    block = model.geom("block").id
    model.geom_size[block, 0] = model.geom_aabb[block, 3] = width / 2.0
    model.geom_rbound[block] = np.linalg.norm(model.geom_size[block])
    data = mujoco.MjData(model)
    control.reset(data, grasp.reading[0])
    mujoco.mj_forward(model, data)
    readings, tick, previous = [control.opening(data)], 0, grasp.command[0]
    for k in range(1, len(grasp.time)):
        steps = max(1, round((grasp.time[k] - grasp.time[k - 1]) / model.opt.timestep))
        for i in range(steps):
            command = previous + (i + 1) / steps * (grasp.command[k] - previous)
            control.step(data, float(np.clip(command, 0.0, 1.0)), tick % gripper.CONTROL_SUBSTEPS == 0)
            tick += 1
            mujoco.mj_step(model, data)
        previous = grasp.command[k]
        readings.append(control.opening(data))
    return np.array(readings)


def _errors(job: tuple[dict, float, list[Grasp]]) -> list[np.ndarray]:
    dynamics, width, some = job
    return [replay(dynamics, width, grasp) - grasp.reading for grasp in some]


def first_touch(every: list[Grasp]) -> float:
    """The widest the jaws are known to have stood with the object carried between them.

    The widest hold in the recordings, by the median reading of each whole hold (a moment of easing
    off over the outlet does not count). It is a fact about the gripper, not a quantity fitted, so
    it is read from every grasp, the half the fit does not otherwise see included.
    """
    return max(float(np.median(g.reading[g.holding])) for g in every if g.holding.sum() > 30)


class Fit:
    def __init__(
        self, base: dict, some: list[Grasp], touch: float, pool: multiprocessing.pool.Pool, workers: int
    ) -> None:
        self.base, self.some, self.pool, self.workers = base, some, pool, workers
        self.touch = touch + CARRYING  # the pads on the object by then, and pressing enough to carry it
        self.evaluations, self.best, self.started = 0, np.inf, time.time()

    def dynamics(self, x: np.ndarray) -> dict:
        return {**self.base, **{key: float(value) for key, value in zip(FITTED, x[:-1], strict=True)}}

    def errors(self, x: np.ndarray, some: list[Grasp] | None = None) -> list[np.ndarray]:
        some = self.some if some is None else some
        jobs = [(self.dynamics(x), float(x[-1]), some[i :: self.workers]) for i in range(self.workers)]
        parts = self.pool.map(_errors, jobs)
        ordered: list[np.ndarray] = [np.empty(0)] * len(some)
        for i, part in enumerate(parts):
            ordered[i :: self.workers] = part
        return ordered

    def loss(self, x: np.ndarray) -> float:
        if np.any(x < LOWEST) or np.any(x > HIGHEST):
            return 1.0
        errors = self.errors(x)
        total = sum(float((g.weight * e**2).sum()) for g, e in zip(self.some, errors, strict=True))
        weight = sum(float(g.weight.sum()) for g in self.some)
        touch = (x[-1] + 2.0 * x[FITTED.index("pad_lining")]) / JAW_STROKE
        loss = total / weight + 100.0 * max(0.0, self.touch - touch) ** 2
        self.evaluations, self.best = self.evaluations + 1, min(self.best, loss)
        if self.evaluations % 50 == 0:
            rms = np.sqrt(self.best)
            print(
                f"  {self.evaluations} tried: weighted rms of the reading {rms:.5f} ({time.time() - self.started:.0f} s)",
                flush=True,
            )
        return loss


def summary(some: list[Grasp], errors: list[np.ndarray]) -> dict:
    """How well a set of replays follows the recordings: rms of the reading per phase, and two readings per grasp."""

    def rms(mask: str) -> float:
        squares = np.concatenate([e[getattr(g, mask)] ** 2 for g, e in zip(some, errors, strict=True)])
        return round(float(np.sqrt(squares.mean())), 5)

    held = [
        float(np.median((e + g.reading)[g.holding]) - np.median(g.reading[g.holding]))
        for g, e in zip(some, errors, strict=True)
    ]
    dips = [
        float((e + g.reading)[g.closing].min() - g.reading[g.closing].min()) for g, e in zip(some, errors, strict=True)
    ]
    return {
        "reading_rms_closing": rms("closing"),
        "reading_rms_holding": rms("holding"),
        "reading_rms_opening": rms("opening"),
        "hold_reading_median_difference": round(float(np.median(held)), 5),
        "hold_reading_median_abs_difference": round(float(np.median(np.abs(held))), 5),
        "lowest_reading_median_difference": round(float(np.median(dips)), 5),
        "lowest_reading_median_abs_difference": round(float(np.median(np.abs(dips))), 5),
    }


def main(args: Args) -> None:
    started = time.time()
    params = json.loads(json.dumps(scene.dynamics_parameters()))
    notes = params.pop("notes", {})
    every = grasps(args.dataset)
    fitted_on, held_out = every[::2], every[1::2]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        fit = Fit(params, fitted_on, first_touch(every), pool, args.workers)
        start = np.array([*(params[key] for key in FITTED), START[-1]], dtype=float)
        start = np.clip(start, LOWEST, HIGHEST)
        before = summary(fitted_on, fit.errors(start))
        print(f"{len(fitted_on)} grasps; pads on the object by reading {fit.touch:.4f}; before: {before}", flush=True)
        result = minimize(
            fit.loss,
            start,
            method="Nelder-Mead",
            options={
                "maxiter": args.iterations,
                "xatol": 1e-5,
                "fatol": 1e-9,
                "initial_simplex": np.vstack([start, start + np.diag(STEP)]),
            },
        )
        after = summary(fitted_on, fit.errors(result.x))
        check = summary(held_out, fit.errors(result.x, held_out))
    for key, value in zip(FITTED, result.x[:-1], strict=True):
        params[key] = float(value)
        print(f"  {key}: {value:.6g}")
    width = float(result.x[-1])
    print(
        f"  the block: {1000 * width:.2f} mm wide; the pads touch it at reading {(width + 2 * params['pad_lining']) / JAW_STROKE:.4f}"
    )
    print(
        f"fitted on {len(fitted_on)} grasps: {after}\nthe other {len(held_out)}: {check}  ({time.time() - started:.0f} s)"
    )
    for stale in ("finger_kp", "finger_kv", "finger_force", "finger_armature", "finger_damping"):
        params.pop(stale, None)  # the fingers' own position loops, from before the drive was modelled
    notes["gripper"] = {
        "method": "Nelder-Mead on the reading of a bench gripper closing on a loose block, driven by recorded commands",
        "grasps_fitted": len(fitted_on),
        "object_width_m": round(width, 5),
        "pads_touch_by_reading": round(fit.touch, 4),
        "before": before,
        "fitted": after,
        "held_out": check,
    }
    params["notes"] = notes
    (RESULTS / "dynamics.json").write_text(json.dumps(params, indent=2) + "\n")
    print(f"saved {RESULTS / 'dynamics.json'}")


if __name__ == "__main__":
    main(tyro.cli(Args))
