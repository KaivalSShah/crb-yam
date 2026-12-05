"""Measure the task's objects from the recorded demonstrations: how large each is and where each stood.

Three steps fit a shape to outlines in the overhead view and in wrist frames together
(``footage.py``); the fourth runs the simulation:

* **outlet** -- the taped-down block never moves, so it is measured once: the height and place of
  its green face from 25 or so wrist views and the overhead view, and its sides from the corners
  of its top in the overhead view.
* **box** -- the cardboard box is moved between episodes. Its size is the median over a sample of
  episodes fitted freely; its place and turn in every episode are then fitted with that size.
* **plug** -- its size comes from the ends of the episodes, where it stands in the outlet and both
  cameras see it whole, and that is also where the socket is. Where it lay on the box at each start
  is fitted with that size -- and has to lie where the gripper then closed.
* **grip** -- how wide the plug is where the pads take it. The cameras give its cross-section to a
  few tenths of a millimetre; the gripper measures it better, since its reading while it holds the
  plug is the plug's width less the give of its drive, and the simulated drive gives as the real
  one does (``i2rt/simulation/calibration/gripper.py``). The recorded commands are replayed up to
  the lift, and the plug's contact shape narrowed between the fingers until both grippers read
  the same.

    python -m i2rt.simulation.tasks.plug_outlet.calibration.measure

Writes ``results/objects.json`` (sizes, the outlet, the socket) and ``results/layouts.json`` (per
recorded episode: where the box and the plug started), and overlays to check them by eye under
``outputs/``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tyro

from i2rt.simulation import room
from i2rt.simulation.calibration.common import box_hull
from i2rt.simulation.dataset import FINGER_CLOSED, FINGER_TRAVEL, Episode, load_episodes
from i2rt.simulation.tasks.plug_outlet.calibration import footage
from i2rt.simulation.tasks.plug_outlet.calibration.footage import Cameras, View

TASK_ROOT = Path(__file__).resolve().parents[1]
RESULTS = TASK_ROOT / "calibration" / "results"
DEBUG = TASK_ROOT / "outputs" / "calibration"
DATASET = TASK_ROOT.parents[3] / "datasets" / "plug_outlet_task"

# The corners of the outlet block's top in the overhead view [px], read off the median first frame
# enlarged eight times: the arm's side left and right, then the camera's side right and left.
OUTLET_TOP_CORNERS = ((331.0, 156.0), (379.0, 155.0), (380.0, 191.0), (333.0, 192.0))
OUTLET_REGION = (150, 200, 335, 380)  # rows and columns of the overhead view that hold the green face
SHADE_WEIGHT = 0.3  # the say of a box's faces (``View.faces_misfit``) next to that of its outline
# The gripper closed on the plug, so the plug lay between its fingers: this far to either side of
# the gripper's centre line when it began to close, at most [m]. Half the fingers' spare opening
# at that moment (5.5 mm), and as much again for what the arm and the overhead camera disagree by.
GRASP_REACH = 0.011
GRASP_WEIGHT = 30.0  # misfit per metre beyond it
GRASP_YAW = np.radians(40.0)  # the plug's blades point the way the gripper reaches, to within this
# The plug lay on the box, so its centre of mass was over the box's top: this far in from the edge, at least [m].
ON_THE_BOX = 0.004


@dataclass
class Args:
    dataset: Path = DATASET
    only: tuple[str, ...] = ()
    """Steps to run, of ``outlet``, ``box``, ``plug``, ``grip``; all of them if left empty. Later steps read earlier results."""
    sample: int = 6
    """The box's size is fitted on every n-th episode."""
    wrist_frames: int = 5
    """Wrist views per episode in a fit, next to the overhead view."""


def _load(name: str) -> dict:
    path = RESULTS / name
    return json.loads(path.read_text()) if path.is_file() else {}


def _save(name: str, content: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(content, indent=2) + "\n")


def _round(values: np.ndarray | list, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in values]


def _spread(values: np.ndarray) -> np.ndarray:
    """Median absolute deviation, per column."""
    return np.median(np.abs(values - np.median(values, axis=0)), axis=0)


# ---------------------------------------------------------------------------------------------------
# The outlet
# ---------------------------------------------------------------------------------------------------


def measure_outlet(episodes: list[Episode], cameras: Cameras) -> dict:
    """The block's green face (place, height, size), its sides, and the uncovered overhead view it was read from."""
    still = np.median(np.stack([e.image("overhead", 0) for e in episodes[::3]]), axis=0).astype(np.uint8)
    region = np.zeros(still.shape[:2], bool)
    region[OUTLET_REGION[0] : OUTLET_REGION[1], OUTLET_REGION[2] : OUTLET_REGION[3]] = True
    overhead = View.make(cameras.overhead, None, footage.outlet_green(still, "overhead"), region)
    wrist = []
    fingers = cameras.fingers()
    for episode in episodes[::4]:
        frames = (0, 8, 16)
        for frame, pose in zip(frames, cameras.wrist_poses(episode, frames), strict=True):
            green = footage.outlet_green(episode.image("right_wrist", frame), "right_wrist") & ~fingers
            patch = footage.largest(cv2.morphologyEx(green.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0)
            ys, xs = np.nonzero(patch)
            # Only views that show the whole face: clear of the frame's border and of the fingers.
            if len(xs) < 500 or xs.min() < 3 or ys.min() < 3 or xs.max() > 636 or ys.max() > 476:
                continue
            if (footage.grown(patch, 4) & fingers).any():
                continue
            care = np.zeros(patch.shape, bool)
            care[max(ys.min() - 40, 0) : ys.max() + 40, max(xs.min() - 40, 0) : xs.max() + 40] = True
            wrist.append(View.make(cameras.wrist, pose, patch, care))

    def misfit(p: np.ndarray) -> float:
        points = footage.rectangle_points(p[0], p[1], p[2], p[3], p[4:6])
        return 0.5 * overhead.misfit(points) + 0.5 * float(np.mean([v.misfit(points) for v in wrist]))

    best = None
    for height in (0.05, 0.07, 0.09, 0.11):  # the overhead view alone cannot tell height from distance: try several
        guess = cameras.overhead.pixel_to_plane(np.array([[356.0, 180.0]]), height)[0]
        found = footage.fit(
            misfit, [guess[0], guess[1], height, 0.0, 0.035, 0.028], [0.01, 0.01, 0.015, 0.15, 0.008, 0.008]
        )
        if best is None or found[1] < best[1]:
            best = found
    (x, y, top, yaw, along, across), error = best
    corners = cameras.overhead.pixel_to_plane(np.array(OUTLET_TOP_CORNERS), top)
    x_range = (corners[[0, 1], 0].mean(), corners[[2, 3], 0].mean())
    y_range = (corners[[0, 3], 1].mean(), corners[[1, 2], 1].mean())
    outlet = {
        "centre": _round([np.mean(x_range), np.mean(y_range)]),
        "size": _round([x_range[1] - x_range[0], y_range[1] - y_range[0], top - room.TABLE_Z]),
        "face": {"centre": _round([x, y]), "size": _round([along, across]), "yaw": round(float(yaw), 4)},
        "notes": f"green face fitted to the overhead view and {len(wrist)} wrist views, mean overlap {1 - error:.2f}",
    }
    print(
        f"outlet: block {outlet['size'][0] * 1000:.0f} x {outlet['size'][1] * 1000:.0f} mm, "
        f"{outlet['size'][2] * 1000:.0f} mm tall, centred at {outlet['centre']}; green face "
        f"{along * 1000:.0f} x {across * 1000:.0f} mm at {outlet['face']['centre']} ({outlet['notes']})"
    )
    DEBUG.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DEBUG / "overhead_outlet.png"), still)
    return outlet


def _outlet_volume(outlet: dict, margin: float = 0.03) -> tuple:
    """A world box around the outlet, its tape and a plug standing in it."""
    (x, y), (w, d, h) = outlet["centre"], outlet["size"]
    return (
        (x - w / 2 - margin, x + w / 2 + margin),
        (y - d / 2 - margin, y + d / 2 + margin),
        (room.TABLE_Z, room.TABLE_Z + h + 0.07),
    )


# ---------------------------------------------------------------------------------------------------
# The box
# ---------------------------------------------------------------------------------------------------


def _box_views(episode: Episode, cameras: Cameras, outlet: dict, wrist_frames: int) -> list[View]:
    """The box in the overhead view at the episode's start (and at its end, if it stood still), and from the wrist."""
    volume = _outlet_volume(outlet)
    not_outlet = ~box_hull(cameras.overhead, volume, None, None, grow=4)
    first, last = episode.image("overhead", 0), episode.image("overhead", len(episode) - 1)
    care = [not_outlet & ~footage.grown(footage.plug_pink(image, "overhead"), 8) for image in (first, last)]
    brown = [footage.cardboard(image, "overhead") for image in (first, last)]
    views = [View.make(cameras.overhead, None, footage.largest(brown[0] & care[0]), care[0], first)]
    both = care[0] & care[1]
    moved = 1.0 - (brown[0] & brown[1] & both).sum() / max((brown[0] | brown[1])[both].sum(), 1)
    if moved < 0.12:  # with the plug gone from its top, the box shows whole
        views.append(View.make(cameras.overhead, None, footage.largest(brown[1] & care[1]), care[1], last))
    frames = footage.frames_before_the_grasp(episode, wrist_frames)
    fingers = cameras.fingers()
    for frame, pose in zip(frames, cameras.wrist_poses(episode, frames), strict=True):
        image = episode.image("right_wrist", int(frame))
        care_wrist = ~fingers & ~cameras.beyond_the_table(*pose)
        care_wrist &= ~footage.grown(footage.plug_pink(image, "right_wrist"), 10)
        care_wrist &= ~footage.grown(footage.tape_blue(image), 20)  # the outlet's own sides are cardboard
        views.append(View.make(cameras.wrist, pose, footage.cardboard(image, "right_wrist"), care_wrist))
    return views


def _fit_box(views: list[View], cameras: Cameras, size: list[float] | None) -> tuple[np.ndarray, float] | None:
    """The box's (x, y, yaw) -- and its (w, d, h), unless ``size`` gives them -- from its views."""
    ys, xs = np.nonzero(views[0].target)
    if len(xs) < 100:
        return None
    centre = np.array([[xs.mean(), ys.mean()]]) / footage.SCALE
    guess = cameras.overhead.pixel_to_plane(centre, room.TABLE_Z + 0.08)[0]

    def misfit(p: np.ndarray) -> float:
        dims = p[3:6] if size is None else size
        if min(dims) < 0.03 or max(dims) > 0.4:
            return 2.0
        points = footage.box_points(p[0], p[1], p[2], dims, room.TABLE_Z)
        corners = footage.upright_box(p[0], p[1], p[2], dims, room.TABLE_Z)
        shade = [view.faces_misfit(*corners) for view in views if view.grey is not None]
        return float(np.mean([view.misfit(points) for view in views])) + SHADE_WEIGHT * float(np.mean(shade))

    best = None
    for yaw in np.radians(np.arange(0, 180, 30)):
        start = [guess[0], guess[1], yaw] + ([0.14, 0.08, 0.155] if size is None else [])
        found = footage.fit(misfit, start, [0.02, 0.02, 0.3, 0.02, 0.02, 0.02][: len(start)])
        if best is None or found[1] < best[1]:
            best = found
    return best


def measure_box(
    episodes: list[Episode], cameras: Cameras, outlet: dict, sample: int, wrist_frames: int
) -> tuple[dict, dict[str, list[float]]]:
    """The box's size, and its (x, y, yaw) at the start of every episode."""
    views = {episode.name: _box_views(episode, cameras, outlet, wrist_frames) for episode in episodes}
    sizes = []
    for episode in episodes[::sample]:
        found = _fit_box(views[episode.name], cameras, None)
        if found is None:
            continue
        w, d, h = found[0][3:6]
        sizes.append([max(w, d), min(w, d), h])
        print(
            f"  {episode.name}: {sizes[-1][0] * 1000:.0f} x {sizes[-1][1] * 1000:.0f} x {h * 1000:.0f} mm", flush=True
        )
    sizes = np.array(sizes)
    size = _round(np.median(sizes, axis=0))
    print(
        f"box: {size[0] * 1000:.0f} x {size[1] * 1000:.0f} mm, {size[2] * 1000:.0f} mm tall "
        f"(spread over {len(sizes)} episodes: {np.round(_spread(sizes) * 1000, 1).tolist()} mm)"
    )
    poses, overlaps = {}, []
    for episode in episodes:
        found = _fit_box(views[episode.name], cameras, size)
        if found is None:
            print(f"  {episode.name}: no box in view")
            continue
        (x, y, yaw), _ = found
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2  # a box turned half way round is the same box
        points = footage.box_points(x, y, yaw, size, room.TABLE_Z)
        overlaps.append(1.0 - float(np.mean([view.misfit(points) for view in views[episode.name]])))
        poses[episode.name] = _round([x, y, yaw])
    print(
        f"box: placed in {len(poses)} episodes, mean outline overlap {np.mean(overlaps):.2f} (worst {min(overlaps):.2f})"
    )
    box = {"size": size, "notes": f"median of {len(sizes)} episodes; mean outline overlap {np.mean(overlaps):.2f}"}
    return box, poses


# ---------------------------------------------------------------------------------------------------
# The plug
# ---------------------------------------------------------------------------------------------------


def _plug_views(
    episode: Episode, cameras: Cameras, frames: np.ndarray, overhead_frame: int, whole: bool
) -> list[View]:
    """The plug in the overhead view (all of it if ``whole``, else its pink part) and its pink part from the wrist."""
    image = episode.image("overhead", overhead_frame)
    seen = footage.plug_whole(image) if whole else footage.plug_pink(image, "overhead")
    views = [View.make(cameras.overhead, None, seen)]
    fingers = cameras.fingers()
    for frame, pose in zip(frames, cameras.wrist_poses(episode, frames), strict=True):
        pink = footage.plug_pink(episode.image("right_wrist", int(frame)), "right_wrist")
        if pink.sum() >= 300:
            views.append(View.make(cameras.wrist, pose, pink, ~fingers))
    return views


def _plug_misfit(views: list[View], points: np.ndarray, overhead_points: np.ndarray | None = None) -> float:
    """The overhead view against ``overhead_points`` (``points`` if not given), the wrist views against ``points``."""
    overhead = views[0].misfit(points if overhead_points is None else overhead_points)
    wrist = [view.misfit(points) for view in views[1:]]
    return 0.4 * overhead + 0.6 * footage.trimmed_mean(wrist) if wrist else overhead


def _standing(p: np.ndarray, body: np.ndarray | list[float]) -> np.ndarray:
    """The pink body upright in the outlet, blades down: (x, y, the height of its lower end).

    ``body`` is its extent through both blades, across them, and along them (``objects.py``'s plug
    frame). The outlet's slots lie along the world's Y, and so does a plug standing in them.
    """
    return footage.box_points(p[0], p[1], 0.0, (body[1], body[0], body[2]), p[2])


def _lying(p: np.ndarray, body: np.ndarray | list[float], base: float, cap: float = 0.0) -> np.ndarray:
    """The pink body on its side on a surface at height ``base``, blades level: (x, y, the way its blades point).

    ``cap`` lengthens it at the blades' end by the white cap, for views that show the whole plug.
    """
    x, y = p[0] + np.cos(p[2]) * cap / 2.0, p[1] + np.sin(p[2]) * cap / 2.0
    return footage.box_points(x, y, p[2], (body[2] + cap, body[0], body[1]), base)


def measure_plug(
    episodes: list[Episode],
    cameras: Cameras,
    outlet: dict,
    box: dict,
    stands: dict[str, list[float]],
    wrist_frames: int,
) -> tuple[dict, dict, dict[str, list[float]]]:
    """The plug's size, the socket it ends up in, and where it lay at the start of every episode.

    ``stands``: where the box stood in each episode (x, y, turn), from ``measure_box``.
    """
    top = room.TABLE_Z + outlet["size"][2]

    # Its cross-section, by the USB ports in the face it shows the wrist camera once it stands in the outlet.
    faces = []
    for episode in episodes:
        frames = footage.frames_after_the_release(episode, 12, margin=6, within=40)
        readings = [
            footage.usb_ruler(episode.image("right_wrist", int(frame)), cameras.wrist, pose)
            for frame, pose in zip(frames, cameras.wrist_poses(episode, frames), strict=True)
        ]
        readings = [[r[key] for key in ("through", "across", "pitch", "top")] for r in readings if r is not None]
        if len(readings) >= 3:
            faces.append(np.median(readings, axis=0))
    faces = np.array(faces)
    through, across, pitch, ruled_top = np.median(faces, axis=0)
    print(
        f"plug: by its USB ports ({footage.USB_PORT * 1000:.1f} mm wide), in {len(faces)} episodes, the face is "
        f"{through * 1000:.1f} mm through the blades and {across * 1000:.1f} mm across "
        f"(spread {np.round(_spread(faces)[:2] * 1000, 1).tolist()} mm), {(ruled_top - top) * 1000:.1f} mm above the outlet"
    )

    # Its length and where it stands, by its outline at the end of each episode with that cross-section.
    ends = []
    for episode in episodes:
        frames = footage.frames_after_the_release(episode, wrist_frames)
        views = _plug_views(episode, cameras, frames, len(episode) - 1, whole=False)
        ys, xs = np.nonzero(views[0].target)
        if len(views) < 3 or len(xs) < 20:
            continue
        guess = cameras.overhead.pixel_to_plane(np.array([[xs.mean(), ys.mean()]]) / footage.SCALE, top + 0.025)[0]
        near = np.hypot(guess[0] - outlet["face"]["centre"][0], guess[1] - outlet["face"]["centre"][1]) < 0.03
        if not near:
            continue  # the plug did not end up in the outlet

        def misfit(p: np.ndarray, views: list[View] = views) -> float:
            if not 0.015 < p[3] < 0.07:
                return 2.0
            return _plug_misfit(views, _standing(p, (through, across, p[3])))

        found, error = footage.fit(misfit, [guess[0], guess[1], top + 0.008, 0.036], [0.006, 0.006, 0.006, 0.006])
        if error < 0.35:
            ends.append(found)
    ends = np.array(ends)
    middle, spread = np.median(ends, axis=0), _spread(ends)
    cap, length = float(middle[2] - top), float(middle[3])
    openings = [opening for opening in map(footage.held_opening, episodes) if opening is not None]
    plug = {
        "body": _round([through, across, length]),
        "cap": round(cap, 4),
        "port_pitch": round(float(pitch), 4),
        "held_opening": round(float(np.median(openings)), 3),
        "notes": (
            f"cross-section by its USB ports in {len(faces)} episodes (spread "
            f"{np.round(_spread(faces)[:2] * 1000, 1).tolist()} mm); pink part {length * 1000:.1f} mm long and starting "
            f"{cap * 1000:.1f} mm above the outlet's face (the white cap), by its outline at the end of {len(ends)} "
            f"episodes (spread {np.round(spread[2:] * 1000, 1).tolist()} mm). The ports put its end "
            f"{(ruled_top - top) * 1000:.1f} mm above the outlet, the outline {(cap + length) * 1000:.1f} mm. "
            f"held_opening: what the gripper read while holding it, the median of {len(openings)} episodes"
        ),
    }
    socket = {
        "centre": _round(middle[:2]),
        "notes": f"where the plug stood at the end of {len(ends)} episodes (spread {np.round(spread[:2] * 1000, 1).tolist()} mm)",
    }
    print(f"plug: {plug['notes']}")
    print(f"socket: {socket['centre']} -- {socket['notes']}")

    # Where it lay at each start: on the box's top, on one of its long faces, blades level and
    # pointing the way the gripper later came at it (it is taken by its other end). Two things are
    # known of it besides what the cameras show: it lay on the box, and where the gripper closed.
    body = plug["body"]
    base = room.TABLE_Z + box["size"][2]
    middle_height = base + body[1] / 2.0
    poses, errors, aside = {}, [], []
    for episode in episodes:
        grasp = footage.grasp_frame(episode)
        first = episode.image("overhead", 0)
        ys, xs = np.nonzero(footage.plug_whole(first))
        stand = stands.get(episode.name)
        if grasp is None or len(xs) < 60 or stand is None:
            print(f"  {episode.name}: no plug or box in view at the start, or the plug never taken")
            continue
        frames = footage.frames_before_the_grasp(episode, wrist_frames + 2, margin=6)
        views = _plug_views(episode, cameras, frames, 0, whole=True)
        hand, hand_axes = cameras.wrist_poses(episode, [grasp])[0]  # the gripper as it began to close
        approach, sideways = hand_axes[:, 2], hand_axes[:, 0]  # its reach axis and the one its fingers close along
        heading = float(np.arctan2(approach[1], approach[0]))

        def beside(p: np.ndarray, hand: np.ndarray = hand, sideways: np.ndarray = sideways) -> float:
            """How far [m] to the side of the gripper's centre line the plug's middle lay when the fingers closed."""
            return abs(float(sideways @ (np.array([p[0], p[1], middle_height]) - hand)))

        def overhang(p: np.ndarray, stand: list[float] = stand) -> float:
            """How far [m] past the edge of the box's top the plug's centre of mass lay (negative: on it)."""
            forward = np.array([np.cos(p[2]), np.sin(p[2])])
            heavy = np.array([p[0], p[1]]) + (cap / 2.0 + 0.002) * forward  # the blades' end weighs a little more
            along = np.array([np.cos(stand[2]), np.sin(stand[2])])
            offset = heavy - stand[:2]
            return max(
                abs(offset @ along) - box["size"][0] / 2.0, abs(offset @ [-along[1], along[0]]) - box["size"][1] / 2.0
            )

        def misfit(p: np.ndarray, views: list[View] = views, heading: float = heading) -> float:
            if abs((p[2] - heading + np.pi) % (2 * np.pi) - np.pi) > GRASP_YAW:
                return 2.0
            seen = _plug_misfit(views, _lying(p, body, base), _lying(p, body, base, cap))
            known = max(beside(p) - GRASP_REACH, 0.0) + max(overhang(p) + ON_THE_BOX, 0.0)
            return seen + GRASP_WEIGHT * known

        # Started from where the first overhead frame shows pink, and from between the fingers at the
        # grasp (the plug's middle is about a finger's length out), in case the pink was something else.
        seen = cameras.overhead.pixel_to_plane(np.array([[xs.mean(), ys.mean()]]), middle_height)[0]
        seen = seen[:2] - cap / 2.0 * np.array([np.cos(heading), np.sin(heading)])
        reach = (middle_height - hand[2]) / approach[2] if approach[2] < -0.2 else 0.14
        held = (hand + reach * approach)[:2]
        best = None
        for start in (seen, held):
            for turn in np.radians((-20.0, 0.0, 20.0)):
                found = footage.fit(misfit, [start[0], start[1], heading + turn], [0.008, 0.008, 0.3])
                if best is None or found[1] < best[1]:
                    best = found
        (x, y, yaw), error = best
        if beside(best[0]) > GRASP_REACH + 0.005 or overhang(best[0]) > -ON_THE_BOX / 2.0:
            print(
                f"  {episode.name}: no pose looks like the footage, lies on the box and is where the gripper closed "
                "(was the box moved after the recording began?) -- left out"
            )
            continue
        poses[episode.name] = _round([x, y, (yaw + np.pi) % (2 * np.pi) - np.pi])
        errors.append(error)
        aside.append(beside(best[0]))
    print(
        f"plug: placed in {len(poses)} episodes, mean misfit {np.mean(errors):.2f} (worst {max(errors):.2f}); "
        f"at the grasp it lay {np.median(aside) * 1000:.1f} mm (median) to the side of the gripper's centre line, "
        f"{np.max(aside) * 1000:.1f} mm at most"
    )
    return plug, socket, poses


def measure_grip(episodes: list[Episode], sample: int) -> dict:
    """How wide the plug is between the pads: with it, the simulated gripper reads what the real one read holding it."""
    from i2rt.simulation.env import EnvConfig, YamStationEnv  # the simulated station reads this package's results
    from i2rt.simulation.tasks.plug_outlet.task import PlugOutlet

    layouts = PlugOutlet().layouts
    taken = [e for e in episodes if e.name in layouts and footage.grasp_frame(e) is not None][::sample]
    grip = width = float(PlugOutlet().measured["plug"]["body"][0])
    excess = 0.0
    for _ in range(5):
        task = PlugOutlet()
        task.measured["plug"]["grip"] = grip
        env = YamStationEnv(EnvConfig(cameras=()), task=task)
        wider = []
        for episode in taken:
            grasp = footage.grasp_frame(episode)
            last = min(grasp + 60, len(episode) - 1)
            env.reset(episode=episode, images=False)
            readings = []
            for k in range(1, last + 1):
                env.advance(episode.action[k], duration=float(episode.timestamp[k] - episode.timestamp[k - 1]))
                if k >= grasp + 30:  # closed and lifting
                    readings.append(env.joint_state()[6] - episode.state[k, 6])
            if readings and env.progress()["held"]:
                wider.append(float(np.median(readings)))
        env.close()
        if len(wider) < 3:
            raise SystemExit("grip: the replayed commands take the plug in too few episodes to compare the grippers")
        excess = float(np.median(wider))
        if abs(excess) < 0.002:
            break
        grip -= 2.0 * (FINGER_TRAVEL - FINGER_CLOSED) * excess  # the jaws' travel per unit of reading
    notes = (
        f"the cameras make the plug {width * 1000:.1f} mm through its blades, where the fingers take it; with its "
        f"contact shape {grip * 1000:.1f} mm there the simulated gripper reads within {abs(excess):.3f} of the real "
        f"one while holding it (replays of {len(wider)} episodes up to the lift)"
    )
    print(f"grip: {notes}")
    return {"grip": round(grip, 4), "grip_notes": notes}


# ---------------------------------------------------------------------------------------------------


def _draw_overlays(episodes: list[Episode], cameras: Cameras, objects: dict, layouts: dict) -> None:
    """Each object's fitted shape drawn over the footage it was fitted to, for a look."""
    outlet, box, plug = objects["outlet"], objects["box"], objects["plug"]
    body = plug["body"]
    tiles = []
    for episode in episodes[:: max(len(episodes) // 8, 1)][:8]:
        layout = layouts.get(episode.name)
        if layout is None or "box" not in layout or "plug_body" not in layout:
            continue
        shapes = [
            (footage.box_points(*outlet["centre"], 0.0, outlet["size"], room.TABLE_Z), (0, 255, 255)),
            (footage.box_points(*layout["box"], box["size"], room.TABLE_Z), (0, 255, 0)),
            (_lying(np.array(layout["plug_body"]), body, room.TABLE_Z + box["size"][2]), (255, 0, 255)),
        ]
        frame = int(footage.frames_before_the_grasp(episode, 3)[1])
        pose = cameras.wrist_poses(episode, [frame])[0]
        row = []
        for camera, where, image in (
            (cameras.overhead, None, episode.image("overhead", 0)),
            (cameras.wrist, pose, episode.image("right_wrist", frame)),
        ):
            image = image.copy()
            for points, colour in shapes:
                uvz = camera.project(points, *(where or (None, None)))
                if (uvz[:, 2] > 0.03).all():
                    hull = cv2.convexHull(uvz[:, :2].astype(np.float32)).astype(np.int32)
                    cv2.polylines(image, [hull], True, colour, 1, cv2.LINE_AA)
            row.append(image)
        tiles.append(np.hstack(row))
    if tiles:
        DEBUG.mkdir(parents=True, exist_ok=True)
        sheet = np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles) - 1, 2)])
        cv2.imwrite(str(DEBUG / "fitted_objects.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"wrote {DEBUG / 'fitted_objects.jpg'}")


def main(args: Args) -> None:
    episodes = load_episodes(args.dataset)
    cameras = Cameras()
    steps = args.only or ("outlet", "box", "plug", "grip")
    objects, layouts = _load("objects.json"), _load("layouts.json")
    if "outlet" in steps:
        objects["outlet"] = {**objects.get("outlet", {}), **measure_outlet(episodes, cameras)}
        _save("objects.json", objects)
    if "box" in steps:
        objects["box"], poses = measure_box(episodes, cameras, objects["outlet"], args.sample, args.wrist_frames)
        for episode in episodes:  # an episode not placed this time loses the pose an earlier run gave it
            layouts.setdefault(episode.name, {}).pop("box", None)
        for name, pose in poses.items():
            layouts[name]["box"] = pose
        _save("objects.json", objects)
        _save("layouts.json", layouts)
    if "plug" in steps:
        grip = {key: value for key, value in objects.get("plug", {}).items() if key.startswith("grip")}
        stands = {name: layout["box"] for name, layout in layouts.items() if "box" in layout}
        plug, socket, poses = measure_plug(
            episodes, cameras, objects["outlet"], objects["box"], stands, args.wrist_frames
        )
        objects["plug"] = {**plug, **grip}  # the grip is its own step, below
        objects["outlet"]["socket"] = socket
        for episode in episodes:
            layouts.setdefault(episode.name, {}).pop("plug_body", None)
        for name, pose in poses.items():
            layouts[name]["plug_body"] = pose
        _save("objects.json", objects)
        _save("layouts.json", layouts)
    for episode in episodes:  # the arm's first pose, so that a layout can be started from without the recordings
        layouts.setdefault(episode.name, {})["arm"] = _round(episode.state[0], 5)
    _save("layouts.json", layouts)
    if "grip" in steps:
        objects["plug"].update(measure_grip(episodes, args.sample))
        _save("objects.json", objects)
    if all(name in objects for name in ("outlet", "box", "plug")):
        _draw_overlays(episodes, cameras, objects, layouts)


if __name__ == "__main__":
    main(tyro.cli(Args))
