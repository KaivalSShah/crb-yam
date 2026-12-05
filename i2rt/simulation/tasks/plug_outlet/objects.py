"""The plug, the cardboard box it starts on and the taped-down outlet, as bodies on the station's table.

Sizes and places are measured from the demonstrations (``calibration/measure.py`` writes
``calibration/results/objects.json``). A number read off the real thing with a caliper or a scale
goes into ``calibration/by_hand.json``, laid out like that file, and wins over it. What footage
cannot show is set here, from the standard a US plug is made to or as a plain estimate, and marked
as such: weights, the blades, how tightly the blades fit their slots.

Frames. The **plug**'s origin is the middle of the face its blades stand on; +Z runs out along the
blades, +X through both of them, +Y across. The **socket** is the matching frame on the outlet: the
middle of the two slots at the outlet's face, +Z down into it, +X through both slots. A plug pushed
home has its frame on the socket's.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from i2rt.simulation import room
from i2rt.simulation.task import add_collider, add_material, add_object, add_visual, yaw_quat

TASK_ROOT = Path(__file__).resolve().parent
RESULTS = TASK_ROOT / "calibration" / "results"

_BOX, _MESH = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH

# ---- not visible in the footage: estimates, to be replaced by a scale's and a caliper's readings ----
PLUG_MASS = 0.040  # kg: a two-port USB charger of this size ("mass" under "plug" in by_hand.json replaces it)
BOX_MASS = 0.090  # kg: an empty mailer box of this size (likewise under "box")
PLUG_EDGE_RADIUS = 0.004  # m: how round the charger's edges are
# The blades of a NEMA 1-15 plug, which the charger's are: 1.5 mm thick, 6.35 mm wide, 12.7 mm apart.
BLADE_THICKNESS, BLADE_WIDTH, BLADE_SPACING = 0.0015, 0.00635, 0.0127
BLADE_LENGTH = 0.0160
# The outlet's top. The demonstrations show the plug going in held some 10 to 15 degrees off
# upright and standing straight once it is let go, which a deep, close slot would not allow: so the
# stand-in outlet is modelled hollow, its slots cut through a thin top with room behind them, and
# the plug stands on its own face. In the overhead view each slot is a dark slit about a pixel
# (1.7 mm) wide, so across a blade's thickness there is little play; and the green beside one slot
# is scuffed white, where blade tips have been set down and slid to it.
TOP_THICKNESS = 0.004  # m: card, tape and the green face
CAVITY_DEPTH = 0.024  # m of room under the top: more than a blade is long
CAVITY = (0.015, 0.019)  # m: its half extents along and across the blades' width, about the socket
SLOT_PLAY = (0.0015, 0.0008)  # m of room each side of a blade: along its width, across its thickness
SLOT_MOUTH_PLAY = 0.0012  # m more than that at the slot's mouth: the edge of a cut in card is not sharp
SLOT_MOUTH_DEPTH = 0.0015
USB_PORT = (0.0125, 0.0032)  # m: a USB-A socket's opening is 12.5 mm wide; the cameras see 3 mm of its height as dark
PLUG_FRICTION = (0.8, 0.01, 0.0001)  # smooth plastic on card (in the fingers, their rubber's friction counts)
BLADE_FRICTION = (
    0.25,
    0.002,
    0.0001,
)  # metal on tape and card, whatever it touches: the tips are slid over the top to the slots
BOX_FRICTION = (0.5, 0.005, 0.0001)  # cardboard on the laminate table


def _merged(base: dict, over: dict) -> dict:
    """``base`` with ``over``'s entries put over it, dictionaries within dictionaries likewise."""
    merged = dict(base)
    for key, value in over.items():
        both = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = _merged(merged[key], value) if both else value
    return merged


def measured() -> dict:
    """Sizes and places from ``calibration/measure.py``, with whatever was measured by hand put over them,
    and the surfaces the plug meets put where the arm finds them (``by_the_arm``).

    ``calibration/by_hand.json`` holds only the entries it corrects, for instance
    ``{"plug": {"body": [0.033, 0.031, 0.037], "mass": 0.045}, "box": {"mass": 0.11}}``. Nothing
    writes that file but its owner: re-measuring from footage leaves it alone.
    """
    path = RESULTS / "objects.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: run python -m i2rt.simulation.tasks.plug_outlet.calibration.measure"
        )
    from_footage = json.loads(path.read_text())
    by_hand = RESULTS.parent / "by_hand.json"
    return by_the_arm(_merged(from_footage, json.loads(by_hand.read_text())) if by_hand.is_file() else from_footage)


def by_the_arm(seen: dict) -> dict:
    """``seen`` with the outlet's socket, its top and the box's top moved to where the arm finds them.

    The cameras place the objects in the room. The arm reaches them through its own joints, and the
    two disagree by a few millimetres: an arm's absolute accuracy. The simulated arm is driven by
    joint commands, so whether a blade finds its slot is decided by where the slot is to the arm,
    and a slot is 2 mm wide. ``calibration/results/by_the_arm.json`` holds the disagreement at the
    three surfaces the plug meets, each measured by following the held plug in the wrist camera
    and carrying it into the room through the recorded joints (its notes say on how many episodes).
    Without the file nothing is moved.
    """
    path = RESULTS / "by_the_arm.json"
    if not path.is_file():
        return seen
    moved, arm = json.loads(json.dumps(seen)), json.loads(path.read_text())
    socket = moved["outlet"]["socket"]
    socket["centre"] = [centre + shift for centre, shift in zip(socket["centre"], arm["socket"], strict=True)]
    moved["outlet"]["size"][2] += arm["outlet_top"]
    moved["box"]["size"][2] += arm["box_top"]
    return moved


def layouts() -> dict[str, dict]:
    """Per recorded episode, where the box and the plug started and the arm's first pose.

    ``box`` and ``plug_body`` are where the two cameras saw them before the arm moved. Where an
    episode also has ``plug_by_wrist``, the plug's start is that instead: the plug as the wrist
    camera saw it lying just before the fingers closed, placed through the recorded joints -- so
    where it lay to the arm (``by_the_arm``), which is what decides how it is taken. The box it
    lies on is moved along with it. ``calibration/measure.py`` writes the cameras' two and leaves
    the wrist camera's alone.

    Episodes in which one of them could not be placed (the plug never taken, or not in view at the start) are left out.
    """
    recorded = json.loads((RESULTS / "layouts.json").read_text())
    usable = {}
    for name, layout in recorded.items():
        if not {"box", "plug_body", "arm"} <= layout.keys():
            continue
        usable[name] = {key: value for key, value in layout.items() if key != "plug_by_wrist"}
        if "plug_by_wrist" in layout:
            (x, y, yaw), seen, found = layout["box"], layout["plug_body"], layout["plug_by_wrist"]
            usable[name]["box"] = [x + found[0] - seen[0], y + found[1] - seen[1], yaw]
            usable[name]["plug_body"] = list(found)
    return usable


# ---------------------------------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------------------------------


def rounded_box(size: tuple[float, float, float], radius: float, flat: tuple[int, ...] = ()) -> np.ndarray:
    """Points whose convex hull is a box of ``size`` with rounded edges; ``flat`` lists z ends (-1, 1) left square."""
    half = np.asarray(size) / 2.0
    radius = min(radius, half.min())
    angles = np.linspace(0.0, np.pi / 2.0, 5)
    octant = np.array(
        [[np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)] for a in angles for b in angles]
    )  # an eighth of a unit sphere
    points = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                signs = np.array([sx, sy, sz])
                corner = octant * radius if sz not in flat else octant * [radius, radius, 0.0]
                inset = half - [radius, radius, 0.0 if sz in flat else radius]
                points.append(signs * (inset + corner))
    return np.concatenate(points)


def _hull(spec: mujoco.MjSpec, name: str, points: np.ndarray) -> str:
    mesh = spec.add_mesh(name=name)  # no faces given: the points' convex hull
    mesh.uservert = np.asarray(points, dtype=float).flatten()
    return name


# ---------------------------------------------------------------------------------------------------
# The plug
# ---------------------------------------------------------------------------------------------------


def plug_length(plug: dict) -> float:
    """From the blades' face to the face with the USB ports."""
    return plug["body"][2] + plug["cap"]


def add_plug(spec: mujoco.MjSpec, plug: dict) -> mujoco.MjsBody:
    """The charger: a pink body, a white cap, two blades out of the cap and two USB ports in the far face."""
    (width, depth, pink), cap = plug["body"], plug["cap"]
    # Between the fingers it is narrower than it looks: see ``calibration/measure.py``'s grip step.
    grip = plug.get("grip", width)
    add_material(spec, "plug_pink", (0.93, 0.42, 0.45), specular=0.25, shininess=0.3)
    add_material(spec, "plug_white", (0.92, 0.92, 0.90), specular=0.25, shininess=0.3)
    # Plated blades mirror the room, so they read pale from every side; a glow stands in for that.
    add_material(spec, "plug_blade", (0.62, 0.62, 0.60), specular=0.8, shininess=0.6).emission = 0.45
    add_material(spec, "plug_port", (0.10, 0.10, 0.11), specular=0.3, shininess=0.3)
    body = add_object(spec, "plug")
    length = pink + cap
    add_collider(
        body, "plug_body", plug.get("mass", PLUG_MASS) - 0.004, PLUG_FRICTION, type=_BOX,
        size=[grip / 2, depth / 2, length / 2],
        pos=[0, 0, -length / 2],
    )  # fmt: skip
    add_visual(
        body, "plug_pink", "plug_pink", type=_MESH, pos=[0, 0, -cap - pink / 2],
        meshname=_hull(spec, "plug_pink", rounded_box((width, depth, pink), PLUG_EDGE_RADIUS, flat=(1,))),
    )  # fmt: skip
    add_visual(
        body, "plug_cap", "plug_white", type=_MESH, pos=[0, 0, -cap / 2],
        meshname=_hull(spec, "plug_cap", rounded_box((width, depth, cap), PLUG_EDGE_RADIUS, flat=(-1,))),
    )  # fmt: skip
    for side, sign in (("left", -1.0), ("right", 1.0)):
        blade = dict(
            type=_BOX,
            size=[BLADE_THICKNESS / 2, BLADE_WIDTH / 2, BLADE_LENGTH / 2],
            pos=[sign * BLADE_SPACING / 2, 0, BLADE_LENGTH / 2],
        )
        add_collider(body, f"plug_blade_{side}", 0.002, BLADE_FRICTION, own_friction=True, **blade)
        add_visual(body, f"plug_blade_{side}_visual", "plug_blade", **blade)
        # The two USB ports, one above the other across the blades' line: what shows of each is a dark slot.
        add_visual(
            body, f"plug_port_{side}", "plug_port", type=_BOX, size=[USB_PORT[0] / 2, USB_PORT[1] / 2, 0.0003],
            pos=[0, sign * plug.get("port_pitch", 0.0082) / 2, -length - 0.0002],
        )  # fmt: skip
    return body


def plug_pose_lying(plug: dict, box_top: float, body_centre: tuple[float, float], yaw: float) -> tuple:
    """World (position, quaternion) of the plug lying on a surface at ``box_top``, blades level and pointing along ``yaw``.

    ``body_centre`` is the middle of its pink part, which is what the footage shows of it.
    """
    (_, depth, pink), cap = plug["body"], plug["cap"]
    forward = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    origin = np.array([*body_centre, box_top + depth / 2]) + (pink / 2 + cap) * forward
    # Plug axes in the world: +Z along the blades, +Y up, +X level across.
    rotation = np.column_stack([np.cross([0.0, 0.0, 1.0], forward), [0.0, 0.0, 1.0], forward])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.flatten())
    return origin, quat


# ---------------------------------------------------------------------------------------------------
# The box
# ---------------------------------------------------------------------------------------------------


def add_box(spec: mujoco.MjSpec, box: dict) -> mujoco.MjsBody:
    """The cardboard box the plug starts on: loose on the table, light enough to be knocked over."""
    add_material(spec, "box_cardboard", (0.66, 0.47, 0.31))
    half = [v / 2 for v in box["size"]]
    body = add_object(spec, "box")
    add_collider(body, "box_body", box.get("mass", BOX_MASS), BOX_FRICTION, type=_BOX, size=half)
    add_visual(body, "box_visual", "box_cardboard", type=_BOX, size=half)
    return body


def box_pose(box: dict, x: float, y: float, yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """World (position, quaternion) of the box standing on the table."""
    return np.array([x, y, room.TABLE_Z + box["size"][2] / 2]), yaw_quat(yaw)


# ---------------------------------------------------------------------------------------------------
# The outlet
# ---------------------------------------------------------------------------------------------------

# The strips of tape that hold the block down, flat on the table, as the overhead view shows them:
# (x0, x1, y0, y1) in metres from the block's centre. The arm's side of the block is hidden from that camera.
TAPE_ON_TABLE = (
    (-0.012, 0.014, 0.041, 0.078),  # out to the arm's left
    (-0.008, 0.016, -0.080, -0.041),  # out to its right
    (0.029, 0.052, -0.070, 0.050),  # along the block's far side
)


def add_outlet(spec: mujoco.MjSpec, outlet: dict) -> mujoco.MjsBody:
    """The stand-in outlet: a cardboard box under blue tape, taped to the table, with a green face that takes the plug.

    Solid below, then hollow under a thin top with the two slots cut through it -- a little wider
    at the mouth. A ``socket`` site marks where a plug pushed home has its frame.
    """
    add_material(spec, "outlet_tape", (0.20, 0.42, 0.85))
    add_material(spec, "outlet_cardboard", (0.62, 0.44, 0.29))
    add_material(spec, "outlet_green", (0.22, 0.52, 0.30))
    add_material(spec, "outlet_slot", (0.05, 0.05, 0.05))
    (cx, cy), (width, depth, height) = outlet["centre"], outlet["size"]
    body = add_object(spec, "outlet", pos=(cx, cy, room.TABLE_Z), free=False)
    socket = np.array(outlet["socket"]["centre"]) - [cx, cy]  # in the block's frame; the blades stand in a row along Y
    under, floor = height - TOP_THICKNESS, height - TOP_THICKNESS - CAVITY_DEPTH

    def fill(name: str, z0: float, z1: float, holes: list[tuple[float, float, float, float]]) -> None:
        """Boxes filling the block between two heights but for ``holes`` (x0, x1, y0, y1), which lie in a row along Y."""
        pieces, y = [], -depth / 2
        for x0, x1, y0, y1 in sorted(holes, key=lambda hole: hole[2]):
            pieces += [(-width / 2, width / 2, y, y0), (-width / 2, x0, y0, y1), (x1, width / 2, y0, y1)]
            y = y1
        pieces.append((-width / 2, width / 2, y, depth / 2))
        for i, (x0, x1, y0, y1) in enumerate(pieces):
            if x1 - x0 > 1e-6 and y1 - y0 > 1e-6:
                add_collider(
                    body, f"{name}_{i}", 0.0, type=_BOX, size=[(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2],
                    pos=[(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2],
                )  # fmt: skip

    def slots(more: float) -> list[tuple[float, float, float, float]]:
        along, across = BLADE_WIDTH / 2 + SLOT_PLAY[0] + more, BLADE_THICKNESS / 2 + SLOT_PLAY[1] + more
        centres = [socket[1] + sign * BLADE_SPACING / 2 for sign in (-1.0, 1.0)]
        return [(socket[0] - along, socket[0] + along, centre - across, centre + across) for centre in centres]

    fill("outlet_block", 0.0, floor, [])
    cavity = (socket[0] - CAVITY[0], socket[0] + CAVITY[0], socket[1] - CAVITY[1], socket[1] + CAVITY[1])
    fill("outlet_walls", floor, under, [cavity])
    fill("outlet_top", under, height - SLOT_MOUTH_DEPTH, slots(0.0))
    fill("outlet_mouth", height - SLOT_MOUTH_DEPTH, height, slots(SLOT_MOUTH_PLAY))

    add_visual(
        body,
        "outlet_visual",
        "outlet_tape",
        type=_BOX,
        size=[width / 2, depth / 2, height / 2],
        pos=[0, 0, height / 2],
    )
    # The side facing the overhead camera is bare cardboard, but for a strip of tape at its right.
    add_visual(
        body, "outlet_bare_side", "outlet_cardboard", type=_BOX, size=[0.0004, depth * 0.36, height * 0.40],
        pos=[width / 2, depth * 0.14, height * 0.55],
    )  # fmt: skip
    face = outlet["face"]
    add_visual(
        body, "outlet_face", "outlet_green", type=_BOX, size=[face["size"][0] / 2, face["size"][1] / 2, 0.0004],
        pos=[face["centre"][0] - cx, face["centre"][1] - cy, height],
    )  # fmt: skip
    for side, sign in (("left", -1.0), ("right", 1.0)):
        add_visual(
            body, f"outlet_slot_{side}", "outlet_slot", type=_BOX,
            size=[BLADE_WIDTH / 2 + SLOT_PLAY[0], BLADE_THICKNESS / 2 + SLOT_PLAY[1], 0.0002],
            pos=[socket[0], socket[1] + sign * BLADE_SPACING / 2, height + 0.0005],
        )  # fmt: skip
    for i, (x0, x1, y0, y1) in enumerate(TAPE_ON_TABLE):
        add_visual(
            body, f"outlet_tape_{i}", "outlet_tape", type=_BOX,
            size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.0002], pos=[(x0 + x1) / 2, (y0 + y1) / 2, 0.0018],
        )  # fmt: skip
    # +Z down into the outlet, +X through both slots (the block's Y): a half turn about the line between X and Y.
    body.add_site(name="socket", pos=[socket[0], socket[1], height], quat=[0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
    return body
