# Tasks

One folder per thing the arm is asked to do at the simulated station. A task folder holds everything
about that task — its objects, where they start, the operator's instruction, what counts as done,
the scripts that measured all of that, its tests and its notes — and nothing about the station. The
station (everything in `i2rt/simulation/` outside this folder) holds nothing about any task.

```bash
.venv/bin/mjpython -m i2rt.simulation.view --task plug_outlet                    # look at it, drive the arm
.venv/bin/python -m i2rt.simulation.replay --task plug_outlet --episode 160       # a demonstration's commands, replayed
.venv/bin/python -m i2rt.simulation.run_policy --task plug_outlet --policy-path <checkpoint>/pretrained_model
```

```python
from i2rt.simulation.env import YamStationEnv

env = YamStationEnv(task="plug_outlet")   # the folder's name
obs = env.reset()                         # a layout the task draws; env.reset(episode=...) for a recorded one
...
env.success(), env.progress()
```

| Task | |
| --- | --- |
| [`plug_outlet`](plug_outlet/README.md) | take the pink plug off the cardboard box and push it into the outlet |

## What keeps the two apart

* **A task reaches the station through one class.** `i2rt/simulation/task.py`'s `Task` is the whole
  contract (below). `YamStationEnv`, `view`, `replay` and `run_policy` only ever call those methods.
* **Imports go one way.** A task imports from the station; nothing in the station imports a task —
  tasks are found by folder name at run time. `tests/test_tasks.py` fails if a station module
  imports a task, or one task imports another.
* **A task's numbers live in its folder.** Its measurements are in `<task>/calibration/results/`,
  written by its own scripts. Re-measuring a task never re-runs the station's calibration, and the
  station's calibration never reads a task's results.
* **The station is the same model with or without a task.** A task's `build` is handed the finished
  station and adds bodies to it. The same test file checks that every body, shape, joint and camera
  of the empty station is unchanged with a task on the table, and that the arm follows the same
  commands the same way.

So: to change a task, edit its folder and run its tests. To change the station, edit the station and
run everything (`.venv/bin/python -m pytest i2rt/simulation -q`); the task folders do not change.

## What a task is

A Python package whose `__init__.py` sets `TASK` to a subclass of `Task`:

| | |
| --- | --- |
| `name` | the folder's name |
| `instruction` | the sentence the demonstrations were recorded under, word for word — what a language-conditioned policy is told |
| `dataset` | where the task's recorded demonstrations are, if there are any |
| `build(spec)` | add the task's bodies, materials and sites to the station's `MjSpec` |
| `reset(model, data, rng, episode=None)` | put the objects where an episode starts, and return where the arm starts (seven values) or `None`. With `episode`, as that recorded episode began; without, a layout drawn with `rng` (so a seeded environment repeats) |
| `success(model, data)` | whether it is done, as things stand |
| `progress(model, data)` | named measurements of how far along it is, for logs and debugging |
| `paints()` | per camera, the paint of each of the task's materials as that camera records it |

Everything has a default, so a task overrides only what it needs. `task.py` also has the helpers that
build objects the way the station expects them:

* `add_object(spec, name, pos, quat, free=True)` — a body, loose on the table or fixed in place;
* `add_collider(body, name, mass, friction, **shape)` — what is felt: it collides with the arm, the
  table and other objects, carries the mass, and is not drawn;
* `add_visual(body, name, material, **shape)` — what is drawn: every camera and the viewer show it,
  nothing touches it;
* `add_material(spec, name, rgb, ...)`, `set_pose(model, data, name, pos, quat)`, `pose(data, name)`,
  `yaw_quat(yaw)`.

Felt and drawn shapes are separate on purpose, as on the arm: the cameras draw only the drawn
ones, and physics sees only the felt ones.

## Adding a task

1. **Make the folder**: `tasks/<name>/__init__.py` with `TASK = <YourTask>`, and the task in
   `tasks/<name>/task.py`. The smallest useful one:

   ```python
   import mujoco
   import numpy as np

   from i2rt.simulation import room
   from i2rt.simulation.task import Task, add_collider, add_material, add_object, add_visual, pose, set_pose

   BOX = mujoco.mjtGeom.mjGEOM_BOX


   class PushBlock(Task):
       name = "push_block"
       instruction = "push the red block to the far edge of the table"

       def build(self, spec):
           add_material(spec, "block_red", (0.8, 0.1, 0.1))
           block = add_object(spec, "block")
           add_collider(block, "block_body", mass=0.1, type=BOX, size=[0.02, 0.02, 0.02])
           add_visual(block, "block_visual", "block_red", type=BOX, size=[0.02, 0.02, 0.02])

       def reset(self, model, data, rng, episode=None):
           x, y = rng.uniform(0.30, 0.45), rng.uniform(-0.10, 0.20)
           set_pose(model, data, "block", [x, y, room.TABLE_Z + 0.02], [1, 0, 0, 0])
           return None if episode is None else np.asarray(episode.state[0], dtype=float)

       def success(self, model, data):
           return bool(pose(data, "block")[0][0] > 0.65)
   ```

   `YamStationEnv(task="push_block")` and `--task push_block` now work. The world frame is the
   arm's base: +X the way it reaches, +Y to its left, +Z up; the table top is at `room.TABLE_Z`.

2. **If the task has demonstrations**, set `dataset` and make `reset(episode=...)` lay the objects
   out as that episode began. `plug_outlet` shows one way: a calibration script fits each object's
   place in every episode's first frames (`calibration/measure.py`), writes them to
   `calibration/results/layouts.json`, and `reset` looks the episode up by name. Its `footage.py`
   has the pieces that are not specific to plugs — colour masks, outline fits through both
   calibrated cameras, a ruler from an object of known size — and is a fair place to copy from.

3. **Paints.** An object is built in one colour, but each real camera records colour its own way.
   Return the per-camera versions from `paints()`; `plug_outlet/calibration/paints.py` fits them
   by matching simulated to recorded pixels.

4. **Tests and notes.** Put the task's tests in `tasks/<name>/tests/` (they are collected with the
   rest) and a `README.md` saying what was measured, what was guessed, and how well it holds. The
   station's `tests/test_tasks.py` already runs every task folder through the basics: it loads,
   builds, resets to rest, repeats under a seed, is not done before anything is done, and has a
   README.

A task that should not live in this repository can be any importable package: pass its dotted
path (`YamStationEnv(task="my_package.my_task")`) or a `Task` object.
