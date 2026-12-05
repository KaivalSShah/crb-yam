# Plug outlet

> *"grab the pink plug from the top of the brown box and insert the pink plug into the outlet"*

The task of `datasets/plug_outlet_task` (97 recorded episodes), on the simulated station: a pink USB
charger lies on a cardboard box, the box stands somewhere on the table, and the arm is to push the
charger's blades into a taped-down stand-in outlet. Everything about it is in this folder; the
station knows none of it ([how tasks plug in](../README.md)).

![a demonstration replayed](docs/real_vs_sim.jpg)

*Episode 160's recorded commands replayed, nothing else taken from the recording. Each row:
overhead real, overhead simulated, wrist real, wrist simulated — the start, the grasp, the approach,
and the plug left standing in the outlet.*

```bash
.venv/bin/mjpython -m i2rt.simulation.view --task plug_outlet                 # N: another recorded layout
.venv/bin/python -m i2rt.simulation.replay --task plug_outlet --episode 160    # the video the picture is from
.venv/bin/python -m i2rt.simulation.run_policy --task plug_outlet --policy-path <checkpoint>/pretrained_model
.venv/bin/python -m i2rt.simulation.tasks.plug_outlet.evaluate                # all 95 demonstrations replayed: ten seconds
.venv/bin/python -m pytest i2rt/simulation/tasks/plug_outlet -q
```

```python
from i2rt.simulation.env import YamStationEnv
from i2rt.simulation.tasks.plug_outlet.task import PlugOutlet

env = YamStationEnv(task="plug_outlet")
obs = env.reset()                      # box, plug and arm as one of the recorded episodes began (drawn at random)
obs = env.reset(episode=episode)       # ...as this recorded episode began
env.success()                          # the plug stands in the outlet and the gripper is off it
env.progress()                         # held, off_the_box, blades_in_mm, gap_mm, sideways_mm, tilt_deg, seated, released

env = YamStationEnv(task=PlugOutlet(jitter=0.02))   # each drawn layout moved by up to 2 cm, for variety
```

## What is in the folder

```
task.py             PlugOutlet: builds the three objects, lays out an episode, says when it is done
objects.py          the plug, the box and the outlet as bodies; the numbers footage cannot show
evaluate.py         every recorded episode's commands replayed blind, and how far each gets
calibration/
    measure.py      sizes and places of the objects from the demonstrations, the grip   -> results/objects.json, layouts.json
    paints.py       each camera's paints for the objects' materials                      -> results/paints.json
    footage.py      what both use: colour masks, outline fits through the calibrated cameras, the USB-port ruler
    results/by_the_arm.json   where the arm finds the socket and the two tops, against where the cameras see them
    by_hand.json    (yours to add) numbers measured on the real objects; they win over objects.json
tests/              24 tests; the ones that replay or compare with recordings skip without the dataset
docs/               the picture above
outputs/            overlays the calibration draws for checking by eye (git-ignored)
```

## The objects, and where each number came from

Nothing here was measured by hand: sizes and places come from the footage, the rest is marked as a standard or a guess.

| | Measured | How |
| --- | --- | --- |
| **Outlet** | a block 58 x 82 mm, 86 mm tall, centred 0.348 m in front of the arm's base and 36 mm to its left; a green face 36 x 31 mm in its top | The green face is fitted to the overhead view and 25 wrist views together (overlap 0.82); the block's sides are read off its corners in the overhead view. It is taped down and never moves. |
| **Socket** | (0.3561, 0.0372), in the face | Where the plug stands at the end of 88 episodes (spread 0.7 mm). Two independent checks: the slots themselves, visible as two dark slits in the averaged overhead view, are 1.6 mm from there; and the recorded arm, just before it lets go, has the socket 0.6 mm (median) off the centre line between its fingers. |
| **Box** | 141 x 82 mm, 154 mm tall | Median of free fits to 17 episodes (spread 2, 1 and 4 mm). Its place and turn in every episode are then fitted with that size (outline overlap 0.87). Check: with the arm placed at its recorded joints around the grasp, the fingers stand inside the box as measured by 0 mm (median), 2.4 mm at the 95th percentile — they came down to its top and no further. |
| **Plug** | 32.2 mm through its blades, 30.0 mm across; 43.7 mm long, the last 7.5 mm a white cap | Cross-section by a ruler that needs no camera distance: the two USB-A ports in its end face are 12.5 mm wide, and the face is in their plane (63 episodes, spread 0.2 and 0.3 mm). Length from its outline standing in the outlet, with that cross-section fixed (88 episodes, spread 1 mm). |
| **Blades** | 1.5 x 6.35 mm, 16 mm long, 12.7 mm apart | Not measured: the NEMA 1-15 standard the charger's plug is made to. The slits in the overhead view are 13.6 mm apart at 1.7 mm a pixel, which agrees as far as half a pixel can. |
| **Grip** | the plug is 31.1 mm wide to the fingers | The simulated gripper gives under load as the real one does (the station's `calibration/gripper.py`), so it can weigh in on the plug's width: the recorded commands are replayed up to the lift and the plug's contact shape between the fingers is set to the width at which the simulated gripper reads what the real one read while holding it (0.326 against 0.327, 16 episodes). That is 31.1 mm where the cameras make it 32.2 mm; the millimetre between them is give the fitted drive does not have, or the cameras' ruler. Only what is felt is narrowed; what is drawn keeps its size. |
| **Paints** | per camera | `calibration/paints.py`: each material scaled until simulated and recorded pixels of it agree (within 5 grey levels of 255 in the overhead view, within 1 in the wrist view, the plug's white cap 7). The overhead camera records the cardboard far paler than the wrist camera does, and the pink face turned to the ceiling lights nearly white; that gloss is fitted too, in the overhead view. |

**Where an episode starts.** `calibration/results/layouts.json` has, for 95 of the 97 recorded
episodes, where the box stood (x, y, turn), where the plug lay on it (x, y, the way its blades
pointed) and the arm's first pose. (Episodes 64 and 165 are a second or two long and never take the
plug.) The plug's pose is fitted to the first overhead frame and the wrist frames of the approach,
together with two things known without a camera: it lay on the box, and it lay where the gripper
then closed — within 11 mm of the centre line between the fingers, which is half their spare
opening plus what arm and overhead camera disagree by. That second constraint matters: without it
three episodes came out between 8 mm and half a metre off, and the plug is nearly square from above,
so its outline alone cannot say which way the blades point.

**Where the arm finds things.** The cameras place the objects in the room. The arm reaches them
through its own joints, and the two disagree by a few millimetres, which is an arm's absolute
accuracy and more than the slots' play. The simulated arm is driven by joint commands, so what
decides a grasp or an insertion is where things are *to the arm*. The three surfaces the plug
meets, and where it lies at the start, were therefore measured a second time, by following the
plug's outline in the wrist camera and carrying it into the room through the recorded joints:

| | The arm finds it | From |
| --- | --- | --- |
| The socket | 2.8 mm nearer the arm's base and 2.6 mm to its right of where the cameras put it | the seated plug's blade tips, held just before the release (86 episodes) and standing after it (83). Sideways the other ways of asking give 1.5 mm (the held plug's face), 2.3 mm (the standing plug's face) and 3.4 mm (the tips as they drop in): it is known to about a millimetre, which is the slots' own play |
| The outlet's top | 1.6 mm lower | the standing plug's face (83 episodes, spread 1.4 mm) |
| The box's top | 2.75 mm higher | the plug lying on it just before the fingers close |
| The plug on the box, per episode | 4.6 mm (median) from the cameras' place, 9 mm at the 95th percentile | the plug lying there in the last wrist frames before the fingers close |

`calibration/results/by_the_arm.json` holds the first three and `objects.measured()` applies them;
`layouts.json` holds the last as `plug_by_wrist`, and `objects.layouts()` starts the plug there,
moving the box it lies on by the same amount. What is *drawn* moves with them: a pixel or two for
the outlet, three (median) for the plug in the overhead view. The tracker that made these
measurements is not part of the package: `measure.py` neither writes nor overwrites them, and
without the file (or without an episode's `plug_by_wrist`) the cameras' numbers are used as they
are. After re-measuring from other footage, delete them.

`reset(episode=...)` uses that episode's layout; `reset()` draws one of the 95 (seeded by
`EnvConfig.seed`) and starts the arm where that episode did.

**Done** (`task.py`): the plug's face within 3 mm of the outlet's, within 4 mm of the socket
sideways, within 10° of upright, and neither finger touching it.

## How close it is

| Measurement | Result |
| --- | --- |
| The plug at the start, overhead view, placed as the cameras saw it: centre of the simulated plug against the recorded one, same colour test on both (95 episodes) | 4.7 px median, 9 px at the 90th percentile — about 5 mm; the colour test misses part of the washed-out face in each picture, so this is an upper bound |
| The plug in the wrist view during the approach: recorded size over simulated | 1.05 to 1.09: the real plug looks 5–8 % larger |
| Gripper reading while holding the plug, simulated against real | 0.326 against 0.327 |
| A plug taken askew: how long until it is square to the jaws | real 4 to 12 frames; simulated 0.1 to 0.3 s sooner |
| The plug in the hand during the carry, simulated against real (by its outline in the wrist view) | 1.5 mm apart along the fingers, 2.1 mm across them, 2.2° in tilt (medians) |
| **Recorded commands replayed, open loop, in all 95 episodes**: the plug is taken off the box and still held 1.5 s later | **92** |
| ...and its blades are set down on the outlet, within 30 mm of the socket | **89** |
| ...and it is left standing in the outlet (`success`) | **19** (in the recordings: 88) |

The last three rows are `evaluate.py`'s. How to read them. Reaching for the plug, taking it and carrying it to the outlet replay
well. Seating it mostly does not, and that is a statement about open-loop replay more than about
the task:

* The blades have to arrive within about a millimetre of the slots: the play is 0.8 mm across a
  blade's thickness and 1.5 mm along its width, with 1.2 mm more at the mouth.
* The simulated blade tips arrive within a few millimetres of where the real ones did, not within
  one. Coming down over the outlet they are 3.1 mm from the real tips along the blades' width,
  1.4 mm across it and 2.6 mm in height (median; on average 0.9 and 1.2 mm to one side and 1.9 mm
  low).
* Each source of that is at its own floor. The plug sits in the simulated fingers within 2 mm and
  2° of how it sat in the real ones, and the wrist view has the real plug turning in the hand by
  some 3° during the carry, which nothing here predicts. The wrist joints hold their commands
  through 0.15 to 0.23 N·m of dry friction against gains of 10 N·m/rad: anywhere within about a
  degree of the command is a resting place, the real joint and the simulated one settle 0.2 to
  0.4° apart, and a degree at the wrist is 3 mm at the blade tips. And where the plug lay on the
  box is known to a millimetre or two.
* The demonstrations did not arrive within a millimetre either. The real tips first touch the
  outlet 2.6 mm (median) from the slots along the blades' width and 1.2 mm across it, slide for
  about a second, and drop in; the green face beside one slot is scuffed white where tips have been
  set down and slid. The operator felt and watched the blades in. The recorded commands hold the
  corrections for the real plug's errors, not for the simulated one's.

So a replay is a fair test of everything up to the outlet, and for the insertion a policy has to do
what the operator did: look, and correct. The episodes that do seat (26, 30, 42, 61, 67, 71, 79, 87,
116, 124, 134, 146, 160, 164, 173, 187, 189, 208, 210) show the whole chain working — grasp, carry,
blades into the slots at a tilt, the plug righting itself when let go — and five of them (30, 61,
67, 116, 146) are a regression test. Which nineteen is not stable: moving the box's top by 0.75 mm
kept the count and swapped three of them. Treat the count as "about one in five", not as a list.

How forgiving the insertion is hangs on two numbers that footage cannot give, the blades'
friction on the outlet's top and the play in the slots:

| Changed from what `objects.py` has | Replays that seat, of 95 |
| --- | --- |
| nothing (friction 0.25; slot play 1.5 and 0.8 mm) | 19 |
| blade friction 0.5 | 15 |
| blade friction 0.1 | 30 |
| blade friction 0.03 | 40 |
| slots a millimetre wider each side (play 2.5 and 2.0 mm) | 32 |
| the socket a millimetre further to the arm's right | 22 |
| the socket a millimetre back towards where the cameras put it | 13 |
| the socket and the two tops where the cameras put them (no `by_the_arm.json`) | 10 |

The friction matters this much because the arm is soft sideways: at the blade tips its joints'
gains give 110 to 160 N/m across and 390 N/m downwards, so a newton of friction on the top holds
the tips back by 6 to 9 mm. The recordings cannot settle it. Read as a force sensor, the joints
resolve about 4 N at the tips (the dry friction in the two big pitch joints is 1.4 N·m), and the
push on the outlet is 3 to 5 N. By that reading the real tips slid no harder than the simulated
ones do at 0.25, and the real push was about half the simulated one; neither is firm enough to
change a number on.

## What is estimated, and worth measuring on the real thing

Put what you measure into `calibration/by_hand.json`, shaped like `results/objects.json` and holding
only what it corrects — for instance `{"plug": {"mass": 0.046, "body": [0.0330, 0.0305, 0.0370]},
"box": {"mass": 0.110}}`. It wins over the footage's numbers and is never overwritten. The rest are
constants at the top of `objects.py`.

| | Now | Where | Matters for |
| --- | --- | --- | --- |
| Plug's weight | 40 g, a guess. The arm cannot weigh it: how much further it sags with the plug in hand is inside its joints' dry friction | `by_hand.json`: `plug.mass` | how it sits in the fingers, how easily it tips |
| Box's weight | 90 g, a guess | `by_hand.json`: `box.mass` | whether a clumsy grasp knocks it over |
| Plug's size | 32.2 x 30.0 x (36.2 + 7.5 cap) mm; the wrist view says it may be 5 % larger | `by_hand.json`: `plug.body`, `plug.cap` | everything about the grasp |
| Blade length | 16 mm, nominal | `objects.BLADE_LENGTH` | how deep "in" is |
| Slot size | each slot 1.5 mm longer than a blade is wide and 0.8 mm wider than it is thick, each side | `objects.SLOT_PLAY` | how forgiving the insertion is |
| Blade friction on the outlet's top | 0.25, a guess the recordings cannot check (see the table above) | `objects.BLADE_FRICTION` | whether tips set down beside a slot can be slid into it: the number the replays are most sensitive to |
| The pads' friction on the plug | 0.4: bounded by the recordings, not measured (the station's README) | the station's `calibration/results/dynamics.json`: `pad_friction` | whether a plug taken askew squares itself in the jaws or wedges |
| Where the arm finds the socket | 2.8 and 2.6 mm from where the cameras see it, to about a millimetre | `calibration/results/by_the_arm.json` | whether replayed blades find the slots |
| The outlet's top | 4 mm thick over a 24 mm deep hollow | `objects.TOP_THICKNESS`, `CAVITY_DEPTH` | see below |
| Outlet's height | 86 mm | `by_hand.json`: `outlet.size` (all three) | where the blades meet it |

**The outlet is modelled hollow.** In the demonstrations the plug goes in held 10 to 15° off
upright and stands straight once let go. A deep slot that fits a blade would not let it in at that
angle, so the stand-in outlet is modelled as what it looks like, a box: two slots cut through a
thin top with room behind, the plug standing on its own face. If the real one grips the blades,
this is the first thing to change.

## Known differences

* The box and the outlet are rigid; cardboard gives.
* A plug taken askew is square to the simulated jaws 0.1 to 0.3 s sooner than to the real ones, and
  then stays as it is; the wrist view has the real one turning in the hand by a few degrees during
  the carry.
* While the arm swings, a held plug creeps along the simulated fingers at about 0.1 mm/s. That is
  the solver's friction at this timestep, not the pads; over a long carry it comes to a
  millimetre or so.
* The plug's edges are rounded in the picture and square to the touch. Its blades are plain
  rectangles: no holes, no rounded tips.
* The wrist camera's view of the plug's lit face is not as bright as recorded (the gloss is fitted
  in the overhead view; in the wrist view it falls 37 grey levels short).
* The outlet is turned about 3° from the table's axes in the footage (by the USB ports of plugs
  standing in it); it is modelled square. The tape holding it down is three flat strips; the
  scuff on its face is not drawn.
* In episode 164 the operator moved the box after the recording had begun. Its layout is where the
  arm found things, not what the first frame shows.

## Re-measuring

```bash
.venv/bin/python -m i2rt.simulation.tasks.plug_outlet.calibration.measure                # outlet, box, plug, grip
.venv/bin/python -m i2rt.simulation.tasks.plug_outlet.calibration.measure --only plug grip
.venv/bin/python -m i2rt.simulation.tasks.plug_outlet.calibration.paints                 # after measure
```

Both read `datasets/plug_outlet_task` and the station's calibration (its cameras), and write only
into this folder. On a laptop `measure` takes about three minutes and `paints` one; run again on the
same recordings they give the same numbers. `outputs/calibration/fitted_objects.jpg` draws every fitted shape over the footage
it was fitted to, and `paints_before_after.jpg` the paints; look at both after a run.
