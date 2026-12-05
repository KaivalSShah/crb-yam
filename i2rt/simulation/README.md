# Simulated YAM station

A MuJoCo replica of the real YAM station that recorded `datasets/plug_outlet_task`: the follower
arm with its linear gripper and wrist camera, clamped to the dark table; the overhead camera; the
workbench behind the table, the partition beside it and the floor. Everything that could be
measured from the 97 recorded episodes was measured from them rather than modelled by hand — both
camera models, the room's layout, joint friction, paints, light direction, the table's sheen,
camera noise and latency.

The station itself is simulated **empty**. What the arm is asked to do at it — the objects on the
table, where they start, the sentence the operator was given, what counts as done — is a **task**:
one self-contained folder under [`tasks/`](tasks/README.md), plugged in by name. The first is
[`tasks/plug_outlet`](tasks/plug_outlet/README.md), the pink plug, the cardboard box it starts on
and the taped-up outlet of the recordings. Changing or adding a task touches nothing outside its
folder; see "Tasks" below.

It speaks the dataset's format. Observations are `observation.state` (six joint angles and the
gripper opening) plus `observation.images.overhead` and `observation.images.right_wrist`
(480x640 RGB); actions are seven joint/gripper targets.

![real frames next to simulated ones](docs/real_vs_sim.jpg)

*Each row: overhead real, overhead simulated, wrist real, wrist simulated — the arm posed as in a
recorded frame, the station empty: the plug, box and outlet appear on the real side only.*

## Quick start

Run everything from the repo root with the repo's virtualenv (`.venv/bin/python`, not `uv run`).
Beyond the package's own dependencies the simulation needs OpenCV (as the teleop recorder does),
SciPy for the calibration scripts and PyAV to write videos — all present once LeRobot is installed.
On a headless Linux machine set `MUJOCO_GL=egl` so the cameras can render without a display.

```bash
# Look around interactively, with both camera feeds live (macOS needs mjpython; on Linux plain python)
.venv/bin/mjpython -m i2rt.simulation.view                 # the empty station; drive the arm with the Control sliders
.venv/bin/mjpython -m i2rt.simulation.view --task plug_outlet                # ...with a task's objects on the table
.venv/bin/mjpython -m i2rt.simulation.view --task plug_outlet --episode 40   # replay a recorded episode's commands
.venv/bin/mjpython -m i2rt.simulation.view --episode 40 --record --no-loop   # ...and record what the simulated cameras see

# Side-by-side video (real | simulated, both cameras) of one episode replayed through the physics
.venv/bin/python -m i2rt.simulation.replay --episode 40                      # -> outputs/replays/episode_0040_actions.mp4
.venv/bin/python -m i2rt.simulation.replay --episode 160 --task plug_outlet  # with the task: says how far the task got
.venv/bin/python -m i2rt.simulation.replay --episode 40 --drive states       # cameras only, no physics

# How close is the station? Replays every recorded episode and compares images.
.venv/bin/python -m i2rt.simulation.evaluate               # -> outputs/evaluation.json, docs/real_vs_sim.jpg

# Let a trained LeRobot policy do a task: starts as recorded episodes did, scored by the task's own check
.venv/bin/python -m i2rt.simulation.run_policy --task plug_outlet --policy-path <checkpoint>/pretrained_model   # -> outputs/policy_rollouts/

.venv/bin/python -m pytest i2rt/simulation -q              # the station's tests and every task's
```

**In the viewer:** left-drag orbits, right-drag pans, scroll zooms. The two pictures in the lower
corners are what the simulated `overhead` and `right_wrist` cameras record at that moment — the
same 640x480 frames a policy would get, redrawn about four times a second each so that the arm
itself moves in real time (`O` hides them, and the view then orbits more smoothly). Without
`--episode` the arm follows the "Control" sliders in the right-hand panel under the real arm's
control law; you can also double-click a link and ctrl + right-drag to pull on it.

| Key | |
| --- | --- |
| `K` | save both camera frames to `outputs/snapshots/` |
| `R` | start / stop recording both cameras and the joints to `outputs/recordings/episode_NNNN/`, in the real recorder's folder layout |
| `O` | hide / show the camera feeds |
| `N` | start over (with a task: another of its recorded layouts) |
| `]` `[` | look through the calibrated cameras themselves; `Esc` returns to the free camera |

From Python:

```python
import numpy as np
from i2rt.simulation.env import READY, YamStationEnv

env = YamStationEnv(task="plug_outlet")           # leave the task out for the empty station
obs = env.reset()                                 # laid out as one of the recorded episodes began, the arm where it began
for _ in range(300):
    action = obs["observation.state"]            # your policy here: 6 joint targets + gripper in [0, 1]
    obs = env.step(action)                       # 1/30 s of physics, then both cameras
obs["observation.images.overhead"], obs["observation.images.right_wrist"]   # 480x640x3 uint8 RGB
env.success(), env.progress()                    # the task's own verdict, and its measurements of how far along it is
```

`env.reset(READY)` puts the arm at seven values of your own (six joint angles [rad] and the gripper
opening, 1 = open); `env.reset(episode=episode)` starts as a recorded episode did.
`dataset.load_episodes()` reads the recorded episodes (and anything recorded from the viewer).

`run_policy.LeRobotPolicy` turns a LeRobot checkpoint into that `policy(obs)` function. It is the
wrapper `i2rt/robot_learning/run_policy.py` loads to drive the real arm, so a checkpoint is fed the
same way in both places. With `--task`, `run_policy` tells the policy the task's instruction, starts
each rollout as a recorded episode began and reports how many the task counts as done; without one
it only writes a video of what the policy does.

## Tasks

The station is everything in this folder outside `tasks/`. A task is a folder under `tasks/` that
holds everything about one thing to do here and nothing about the station:

```
tasks/plug_outlet/
    __init__.py      names the task: TASK = PlugOutlet
    task.py          the Task: builds its objects into the station, lays out an episode, says when it is done
    objects.py       the plug, the box and the outlet as bodies
    calibration/     measures those objects from the task's demonstrations; results/ holds the numbers
    tests/           its own tests
    README.md        what was measured, what was estimated, how well it holds
```

The two meet in one place, `task.py`'s `Task` class: `build(spec)` adds objects to the finished
station, `reset(...)` puts them where an episode starts and says where the arm starts,
`success(...)` and `progress(...)` judge the outcome, `paints()` gives each camera its own colours
for the task's materials, and `instruction` / `dataset` name the sentence and the demonstrations.
`YamStationEnv(task="plug_outlet")`, and `--task plug_outlet` on `view`, `replay` and `run_policy`,
load the folder of that name. Nothing in the station imports a task (a test keeps it so), so a
task can be changed, re-measured or deleted without the station noticing, and the station's
calibration is never re-run for a task's sake. [`tasks/README.md`](tasks/README.md) walks through
adding one.

## How close it is

`python -m i2rt.simulation.evaluate`, over all 97 recorded episodes (47,269 frames), with the
calibration in this folder:

| Measurement | Result |
| --- | --- |
| **Open-loop replay.** Each episode's recorded commands are run through the simulated arm from the real starting pose; nothing else comes from the recording. Simulated minus real joint angle, RMS | 0.18°, 0.50°, 0.32°, 0.66°, 0.50°, 0.37° for joints 1–6 |
| The same, 95th percentile | 0.35°, 0.99°, 0.63°, 1.24°, 0.88°, 0.72° |
| Overhead camera: the simulated arm's outline against the real one, on frames the calibration was not fitted to | 4.7 px |
| Wrist camera: the simulated fingers' outline against the real ones, likewise | 3.3 px |
| Overhead camera, simulated vs real frame, where the real frame shows no plug, box or outlet (93 % of it) | mean abs. error 7.9 / 255, SSIM 0.89 |
| Wrist camera, likewise (86 % of the frame) | mean abs. error 16.3 / 255, SSIM 0.84 |

How to read these. The joint numbers are the arm's dynamics alone, and they hold for motion like
the demonstrations' (the fit and the check use the same kind of motion; every third episode was
fitted, the rest were not). The gripper is not in the table: these are the empty station's numbers,
where the real gripper closes on a plug and the simulated one on nothing, so it closes further
(with the task on the table the two read the same: see its README). Its own check is on a bench,
`calibration/gripper.py`: closing on a block as wide as the plug, the simulated reading follows
the recorded one within 0.005 of full travel while closing, 0.003 while holding and 0.004 while
opening (rms, 48 grasps fitted; 0.006, 0.003 and 0.005 on the other 47). The image numbers are dominated by things the
simulation does not try to reproduce — see "What is not simulated" — and the wrist camera's is the
weaker of the two, because that camera sees the room from a different place in every frame.

## What is in the scene and where each number came from

The world frame is the arm's base frame: +X the way the arm reaches, +Y to its left, +Z up.

| Part | How it was obtained |
| --- | --- |
| Arm and gripper | The repo's own YAM + `linear_4310` model (`get_yam_robot`'s MJCF), painted black like the real arm, with the adapter plate it stands on and the two clamps holding it to the table's back edge (`robot_visuals.py`). |
| Wrist camera's bracket | No drawing of the printed part exists, so it is shaped after the overhead footage: a deck over the gripper's motor housing, a wall either side from the housing up to the camera board, the board's back bare. Its measures — 39 mm wide, the deck 50 mm above the gripper's axis — are the ones whose outline best covers the real pale-blue one over 86 frames. Only the overhead camera and the viewer draw it. |
| Wrist camera | `calibration/wrist_camera.py`. The arm carries the camera through thousands of logged poses, so the room itself is the calibration target: 3,888 points tracked through 260 frames must each sit still in the world, which fixes the lens and the camera's orientation (2.1 px); the fingers' outlines fix where it sits on the gripper. It is 67 mm above the gripper's axis looking 36° down; fx 285, fy 380 px (a 16:9 sensor squashed to 640x480) with slight barrel distortion. |
| Overhead camera | `calibration/overhead_camera.py`. The arm is the target: the camera pose is the one that makes the rendered arm outline match the real one over 60 still frames. Outlines alone leave the camera free to slide a few centimetres along its line of sight, so it is also tied to the wrist camera: the blue tape on the table, which the wrist camera maps to the millimetre, has to appear where the overhead camera sees it (0.05 px). It hangs 0.61 m above the table, 0.75 m in front of the arm's base, looking back and down. Focal length carried over from the same camera's earlier calibration (fy = 508 px, no measurable distortion). |
| Table, bench, partition, floor | `room.py`. Read off the wrist camera's reconstruction of the room: the table top is 4 mm below the arm's base frame (the adapter plate), 0.77 m deep and at least 1.6 m wide; the butcher-block bench behind it stands 6 cm higher across a gap of floor; a partition runs along the table's left edge — a white beam standing 16 cm above the table top, dark panes above it and a white post where the table ends. Good to a centimetre or two. |
| What the cameras see of the room | `calibration/bake_textures.py`. The overhead camera never moves, so it gets one photograph of its whole view: the median of the frames in which nothing covered each pixel, with the outlet and its shadow painted out. What never moves at the arm's foot — its base plate, status light and cable, the table's back edge — is part of that photograph. The wrist camera's footage is re-projected onto the bench top and onto one upright sheet behind it (the monitor, the chair and the laptop end up on that sheet), keeping only the solid region that more than one view saw; the rest of what it sees — table, floor, partition — is modelled geometry in measured colours. |
| Table sheen | `calibration/sheen.py`. The satin table mirrors a blurred image of the ceiling, and the highlight moves as the wrist camera does. It is measured as a map from where a line of sight ends up overhead after bouncing off the table to how much brighter the table looks there — from bare, colourless table only, so that neither the outlet nor the cardboard gets into it — and added to the wrist camera's table pixels. At its brightest the highlight lifts the table by about 130 grey levels out of 255. |
| Joint dynamics | `calibration/dynamics.py`. The real motor gains (kp/kd from `yam_v1.yml`) with joint friction, damping, rotor inertia and an effective gravity-compensation factor fitted so the simulated arm follows the recorded commands as the real one did. Dry friction came out at 0.7–1.5 N·m on the three big joints. Commands are clipped to the joint limits plus 0.15 rad and torques to the motors' 28 / 10 N·m, as on the real arm. |
| Gripper | `gripper.py`, `calibration/gripper.py`. Driven as the real one is, not positioned: the DM4310's own position loop (kp 20, kd 0.5 at its shaft, 10 N·m limit, from `linear_4310.yml`), the arm's `GripperForceLimiter` (the class itself, on the simulation's clock) and the rack's gearing (7.3 mm of finger per radian) are the real gripper's. What gives between motor and pads is fitted to how the recorded reading moves through 95 grasps: the drive's stiffness (19.7 N·m/rad at the motor), its friction (0.23 N·m running free and 0.49 N·m more per N·m of squeeze), and a soft lining on the pads that stands 1.3 mm proud and presses with 35 N/mm until it is flush. The pads' friction (0.4) is not in the readings; see below. |
| Paints | `calibration/appearance.py`. Per material and per camera, scaled until simulated and real pixels of the same surface agree. |
| Light | `calibration/lighting.py`. Fitted to how the arm's shadow moves across the table between frames of the same episode: it leans 28° from overhead, coming from behind the arm, so shadows fall away from the base and a little to the arm's left; 72 % of what lights a surface comes from everywhere and casts no shadow; a shadow's edge is about 5 cm soft. |
| Camera pipeline | `rendering.py`, values in `calibration/results/image_models.json`: soft shadows, lens distortion, the wrist camera's fixed focus, sensor noise, flicker, JPEG. |
| Camera latency | `calibration/image_model.py`. Frames are older than the joint reading saved with them — 87 ms for the overhead camera, 49 ms for the wrist camera — measured from frames taken while the arm moved fast. `env.step` hands out frames that stale. |

`python -m i2rt.simulation.calibration.run_all` redoes all of it from a dataset (about an hour and
a quarter on this laptop, most of it the two dynamics fits; `--only lighting appearance` runs a subset). Each script's docstring says what it
measures and how; each writes its result to `calibration/results/` or `assets/`.

## Things worth knowing

**The station holds nothing of any task.** The plug, box and outlet of the recordings are painted
out of the overhead photograph and never enter the wrist photographs (`room.OUTLET_VOLUME` records
where the outlet stood, for that purpose only). They come back as the `plug_outlet` task's own
bodies, drawn in front of the same photographs.

**The room is a film set.** Walls are one-sided: opaque from the workspace, see-through from
behind, so the viewer can look in from anywhere. The room ends 1.15 m in front of the arm, at the
depth of the screens on the bench; what the footage never showed is plain.

**Each camera has its own backdrop and its own paints.** A photographed surface only lines up from
where it was photographed, and the two cameras disagree about colour and exposure. The overhead
camera draws its own photograph of the table and nothing else of the room; the wrist camera and the
viewer draw the modelled room. The renderer swaps a camera's paints in while it draws and the
scene's own back afterwards; those are what the viewer shows.

**Observations are as stale as the real ones.** `env.step` pairs each joint state with camera
frames rendered a latency earlier, because that is what the recordings pair them with. Turn it off
with `EnvConfig(camera_latency=False)`.

**The real room's light drifts.** The recordings span hours, and the overhead camera's exposure of
the bare table varies by about 3 % (one standard deviation) from episode to episode. The simulation
renders the average. `env.randomize_appearance(rng)` jitters both cameras' poses, the paints and the
exposure by about the size of the calibration's own residuals; `randomize_appearance(None)` undoes it.

**Speed.** On this laptop (Apple M5) the physics alone runs about 90 times faster than real time.
The cameras are what costs: a step with both takes about 80 ms — 27 ms for the overhead frame,
54 ms for the wrist frame with its sheen and depth of field — so `env.step` runs at 0.4 of real
time. `EnvConfig(supersample=1)` trades anti-aliasing for a fifth of that, `EnvConfig(cameras=())`
skips rendering altogether. The viewer stays in real time by redrawing its feeds only about four
times a second each; while recording it renders every frame and runs slow.

**The gripper is driven, and gives under load.** A gripper command is not a jaw opening. As on
the real arm it goes to a motor that holds an angle, through a force limiter that takes over once
the motor has pushed for a tenth of a second without getting anywhere, into a drive and pads that
give. So the simulated reading does what the recorded one does around a grasp: it dips past where
the pads met the object and creeps back as the limiter relaxes the motor to 1.03 N·m. Closed hard
on something as wide as the plug, each pad then presses with about 170 N (the motor's 70 N and what
the drive's friction keeps of the first push) and each finger stands 0.9 mm outside where the
reading puts it. Those two numbers are the fitted model's, not measurements: the recordings hold
the reading and nothing else. What they leave open:

* *The pads' friction.* 0.4, and only bounded. A plug taken 7° askew is square to the real jaws
  within a third of a second; between flat pads it can only get there by sliding on them, and with
  friction of 0.5 or more it stays wedged and then leaves all at once. Much below 0.35 it would
  not be carried. Nothing in the recordings says where in between.
* *The dip while closing* is 0.006 to 0.01 of full travel shallower than the real one in the
  median, and up to 0.03 to 0.04 in the fastest closes. A softer drive, damping across it and
  friction that saturates were each tried and none closed the gap without opening another.
* *The real fingers also bend.* In the wrist view their outlines stand 18 px further apart around
  a held plug than the reading puts them, about 3 mm each; the simulated fingers move 0.9 mm each,
  as slides. A printed finger bending and tilting on its slide is not modelled.
* *A held object creeps* along the fingers at about 0.1 mm/s while the arm swings: the solver's
  friction rows leave out a term that goes with the arm's turning, in proportion to the timestep.
  Harder friction settings do not remove it and bring the wedging back.

**What is not simulated.** The operator and the leader arm at the left end
of the table. The cables, chargers and screens on the bench are a flat picture, sharp only from
about where they were photographed. The table's reflection of the arm itself, and the scuffs on the
table in the wrist camera's view. Whatever holds the overhead camera up. The room beyond what the
two cameras saw.

## Files

```
view.py             interactive viewer with live camera feeds, snapshots and recording
replay.py           replay an episode (through the physics, or camera-only) into a side-by-side video
evaluate.py         the measurements in the table above
run_policy.py       a LeRobot checkpoint as an observation -> action function, and rollouts of it in the simulation
env.py              YamStationEnv: reset / step / observe in the dataset's format, with the real control law
gripper.py          the gripper as the real one is driven: its motor's loop, the force limiter, a drive and pads that give
task.py             what a task is (the Task class), how one is found by name, helpers for building objects
tasks/              one folder per task, each self-contained; plug_outlet is the first
scene.py            builds the MuJoCo model (arm, room, cameras, lights) and lets a task add to it
room.py             where the table, bench, partition and floor are
rendering.py        the two cameras as the real ones record: lens, shadows, sheen, focus, noise, 640x480
cameras.py          pinhole + distortion camera model shared by calibration and rendering
robot_visuals.py    paint, wrist-camera bracket, table mount, finger colliders
mesh_utils.py       small mesh helpers (cutting a link in two for its paint, textured sheets)
dataset.py          reads the recorded episodes
calibration/        the scripts that measured everything; results/ holds what they measured
assets/             the photographs the cameras draw, and the table's sheen map
docs/               the picture above
tests/              pytest suite (physics and geometry run anywhere; rendering needs OpenGL;
                    tests against the recordings are skipped without them). test_tasks.py checks the
                    task layer with a made-up task, and every task folder against what a task must do
outputs/            videos, snapshots, recordings, calibration debug pictures (git-ignored)
```
