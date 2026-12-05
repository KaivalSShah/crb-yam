"""Rebuild every calibration result and baked asset from the recorded dataset, in dependency order.

    python -m i2rt.simulation.calibration.run_all                 # everything (about an hour and a quarter)
    python -m i2rt.simulation.calibration.run_all --only lighting appearance

Each step is its own script and can be run alone; this just knows the order. A step reads the
results of the steps before it from ``results/`` and ``assets/textures/``:

1. ``wrist_camera``     where the wrist camera sits on the gripper, and its lens
2. ``overhead_camera``  where the overhead camera hangs (tied to the wrist camera's map of the table)
3. ``bake_textures``    the photographs of the room each camera draws
4. ``dynamics``         joint friction, damping, rotor inertia and effective gravity compensation
5. ``gripper``          what gives between the gripper's motor and its pads, and the drive's friction
6. ``lighting``         which way the arm's shadow falls, and how dark and soft it is
7. ``appearance``       the arm's and the table's paints as each camera sees them
8. ``sheen``            what the glossy table mirrors, as the wrist camera sees it move
9. ``image_model``      each camera's noise, sharpness, focus, flicker and latency
"""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import tyro

from i2rt.simulation.dataset import DEFAULT_DATASET

STEPS = (
    "wrist_camera",
    "overhead_camera",
    "bake_textures",
    "dynamics",
    "gripper",
    "lighting",
    "appearance",
    "sheen",
    "image_model",
)


@dataclass
class Args:
    dataset: Path = DEFAULT_DATASET
    only: tuple[str, ...] = ()
    """Run just these steps (in the order above); all of them when empty."""


def main(args: Args) -> None:
    unknown = set(args.only) - set(STEPS)
    if unknown:
        raise SystemExit(f"unknown step(s) {sorted(unknown)}; the steps are {', '.join(STEPS)}")
    for step in STEPS:
        if args.only and step not in args.only:
            continue
        started = time.time()
        print(f"\n=== {step} ===", flush=True)
        command = [sys.executable, "-m", f"i2rt.simulation.calibration.{step}", "--dataset", str(args.dataset)]
        if subprocess.run(command, check=False).returncode != 0:
            raise SystemExit(f"{step} failed; the steps after it were not run")
        print(f"=== {step} done in {time.time() - started:.0f} s ===", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
