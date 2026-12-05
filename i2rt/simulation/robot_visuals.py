"""Make the simulated arm look like the real one: black links, its table mount, the wrist camera.

The shipped arm model has one debug-coloured STL per link. The real follower is black from base to
fingertips, carries a light-blue printed bracket with the wrist camera on top of the gripper, and
stands on a black adapter plate held to the table's back edge by two clamps.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import mujoco
import numpy as np

from i2rt.simulation.cameras import PinholeCamera
from i2rt.simulation.mesh_utils import save_stl, split_by_plane

ROBOT_LINKS = ("base", "link1", "link2", "link3", "link4", "link5", "gripper", "tip_left", "tip_right")

# Geom groups. MuJoCo's viewer draws groups 0-2 by default.
NOT_WRIST_GROUP = 1  # hardware the wrist camera cannot see: its own bracket, right behind the lens
VISUAL_GROUP = 2  # drawn by every camera
COLLISION_GROUP = 3  # never drawn
ROBOT_CONTYPE = 2

BASE_FLANGE_TOP = 0.020  # metres: where the modelled base's mounting flange ends and its housing begins


def add_materials(spec: mujoco.MjSpec) -> None:
    """Paints for the arm and its hardware; per-camera colours come from ``calibration/appearance.py``."""
    for name, rgba, specular, shininess in (
        # The black housings are satin: faces turned up to the ceiling lights read distinctly lighter
        # than their sides. A strong, very broad specular lobe gives that.
        ("robot_black", (0.085, 0.085, 0.09, 1.0), 0.9, 0.06),
        ("robot_finger", (0.07, 0.07, 0.075, 1.0), 0.5, 0.08),
        ("camera_bracket", (0.42, 0.56, 0.74, 1.0), 0.1, 0.1),
        ("camera_body", (0.06, 0.06, 0.065, 1.0), 0.4, 0.5),
        ("mount_plate", (0.07, 0.07, 0.075, 1.0), 0.6, 0.1),
        ("clamp_steel", (0.72, 0.73, 0.75, 1.0), 0.8, 0.6),
        ("clamp_pad", (0.90, 0.90, 0.88, 1.0), 0.1, 0.1),
    ):
        material = spec.add_material(name=name)
        material.rgba = rgba
        material.specular = specular
        material.shininess = shininess


def _visual(body: mujoco.MjsBody, name: str, material: str, group: int, **shape: object) -> mujoco.MjsGeom:
    geom = body.add_geom(name=name, material=material, contype=0, conaffinity=0, group=group, mass=0.0, **shape)
    geom.density = 0.0  # every robot body carries an explicit <inertial>: visuals must add no mass
    return geom


def paint_robot(spec: mujoco.MjSpec, source_xml: Path, mesh_cache: Path) -> None:
    """Give every link a painted visual and turn the original geom into its hidden collider.

    The base is the exception: its visual is the housing alone. The model's base has a 70 x 200 mm
    mounting flange, the real arm instead stands on the adapter plate ``add_table_mount`` draws.
    """
    mesh_cache.mkdir(parents=True, exist_ok=True)
    housing = _cut_base(source_xml, mesh_cache)
    mesh = spec.add_mesh(name="base_housing", file=str(housing))
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL  # an open surface after the cut
    for geom in list(spec.geoms):
        link = geom.meshname
        if link not in ROBOT_LINKS:
            continue
        paint = "robot_finger" if link.startswith("tip_") else "robot_black"
        if link == "base":
            _visual(
                geom.parent,
                "base_visual",
                paint,
                VISUAL_GROUP,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="base_housing",
            )
        else:
            visual = _visual(
                geom.parent,
                f"{link}_visual",
                paint,
                VISUAL_GROUP,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=link,
                pos=geom.pos,
                quat=geom.quat,
            )
            # The gripper's housing sits in a <frame> inside the arm's last body (that is how the arm
            # and gripper models are joined), and its pose is given in that frame, not in the body.
            if geom.frame is not None:
                visual.set_frame(geom.frame)
        geom.name = f"{link}_collision"
        geom.group = COLLISION_GROUP
        geom.rgba = [0.5, 0.5, 0.5, 0.0]
        # The colliders are convex hulls of whole links, which overlap their neighbours at every
        # joint. Type 2 / affinity 1 makes the arm collide with the world (type 1) but not itself.
        if geom.contype or geom.conaffinity:
            geom.contype = ROBOT_CONTYPE
            geom.conaffinity = 1


def _world_mesh(model: mujoco.MjModel, data: mujoco.MjData, body: str) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (world frame, at the pose in ``data``) and faces of a body's one mesh geom."""
    geom_id = next(g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name == body)
    mesh_id = model.geom_dataid[geom_id]
    start, count = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
    vertices = model.mesh_vert[start : start + count].astype(float)
    faces = model.mesh_face[model.mesh_faceadr[mesh_id] : model.mesh_faceadr[mesh_id] + model.mesh_facenum[mesh_id]]
    return data.geom_xpos[geom_id] + vertices @ data.geom_xmat[geom_id].reshape(3, 3).T, faces


def _cut_base(source_xml: Path, mesh_cache: Path) -> Path:
    """The base link's housing without its flange, as an STL in the base body's own frame."""
    path = mesh_cache / "base_housing.stl"
    stamp = mesh_cache / "base_housing.stamp"
    key = f"{Path(source_xml).stat().st_mtime_ns}:{BASE_FLANGE_TOP}"
    if path.is_file() and stamp.is_file() and stamp.read_text() == key:
        return path
    plain = mujoco.MjModel.from_xml_path(str(source_xml))
    data = mujoco.MjData(plain)
    mujoco.mj_forward(plain, data)
    vertices, faces = _world_mesh(plain, data, "base")  # the base body is the world frame
    (above, above_faces), _ = split_by_plane(
        vertices, faces, np.array([0.0, 0.0, BASE_FLANGE_TOP]), np.array([0.0, 0.0, 1.0])
    )
    save_stl(path, above, above_faces)
    stamp.write_text(key)
    return path


FINGER_ROOT_Z = 0.074  # metres along the gripper's forward axis where a finger leaves its rack
FINGER_PAD_Z = 0.1282  # ...and where its inner face stops sloping away from the centre line and runs flat: the pad
FINGER_SHANKS = ("tip_left_finger", "tip_right_finger")
FINGER_PADS = ("tip_left_pad_near", "tip_left_pad_far", "tip_right_pad_near", "tip_right_pad_far")
# What a pad is lined with, as so many pieces: spheres on the finger, soft to the touch.
LINING_PIECES = 5  # a pad's four corners and its middle
PAD_LININGS = tuple(f"{tip}_lining_{i}" for tip in ("tip_left", "tip_right") for i in range(LINING_PIECES))
FINGER_COLLIDERS = (*FINGER_SHANKS, *FINGER_PADS, *PAD_LININGS)
LINING_RADIUS = 0.0025  # m: of a piece's sphere


def add_finger_colliders(spec: mujoco.MjSpec, source_xml: Path, mesh_cache: Path) -> None:
    """Give each finger colliders of the finger alone: its shank, its pad's printed face, and the pad's lining.

    A ``tip_*`` mesh is the finger *and* the toothed rack that drives it, and the rack reaches across
    the gripper's centre line. MuJoCo collides meshes by their convex hull, and the hull of finger
    plus rack is a wedge that fills the very gap an object is grasped in. So the rack is cut off (it
    never touches anything: it lives inside the gripper body) and only the finger collides.

    The finger itself is a wedge whose inner face slopes towards the centre line and then, for its
    last 16 mm, runs flat: the pad, narrowing towards the tip. Up to the pad the hull of the mesh is
    the finger. The pad's printed face is two boxes, each as wide as the pad is in the middle of that
    box's length.

    The real pads are lined with something soft that stands proud of that face, and the lining is what
    an object meets. It is ``LINING_PIECES`` spheres here (``PAD_LININGS``): one in each corner of the
    face and one in the middle, built with their tops in the printed face; ``gripper.add_drive`` stands
    them proud of it, and their softness is in how they touch (``gripper.lining``): an object sinks
    into them as it would press the lining in. Spheres, and soft, for two reasons that are one. A
    lining gives where it is pressed: under a tilted object one edge sinks and the other stays on it.
    And MuJoCo only keeps a contact while the shapes overlap: of a hard flat pad on a flat face it
    finds the corners of the shared patch, a corner that lifts by a micrometre is gone for a step,
    and a 40 g plug under a hundred newtons turns several degrees about the corners that are left
    before the next step looks again -- it rattled from one diagonal to the other until it was
    thrown out. Five soft spheres are on the object, every step, for as long as the real lining is.

    Like the rest of the arm the two pads do not collide with each other: shut on nothing, the
    fingers stop where the printed faces meet (the slides' own limit), which is where the real
    gripper reads nought.
    """
    plain = mujoco.MjModel.from_xml_path(str(source_xml))
    data = mujoco.MjData(plain)
    mujoco.mj_forward(plain, data)
    mount_pos = data.body("gripper").xpos
    mount_rot = data.body("gripper").xmat.reshape(3, 3)
    forward = np.array([0.0, 0.0, 1.0])
    mesh_cache.mkdir(parents=True, exist_ok=True)
    for tip in ("tip_left", "tip_right"):
        world, faces = _world_mesh(plain, data, tip)
        # Cut in the gripper's frame, where "forward" is +Z whatever the finger's own frame is.
        in_mount = (world - mount_pos) @ mount_rot
        (finger, finger_faces), _ = split_by_plane(in_mount, faces, np.array([0.0, 0.0, FINGER_ROOT_Z]), forward)
        (pad, pad_faces), (shank, shank_faces) = split_by_plane(
            finger, finger_faces, np.array([0.0, 0.0, FINGER_PAD_Z]), forward
        )
        body_pos, body_rot = data.body(tip).xpos, data.body(tip).xmat.reshape(3, 3)
        to_body = body_rot.T @ mount_rot  # the gripper's axes, seen from the finger's body
        in_body = (mount_pos + shank @ mount_rot.T - body_pos) @ body_rot
        path = mesh_cache / f"{tip}_finger.stl"
        save_stl(path, in_body, shank_faces)
        mesh = spec.add_mesh(name=f"{tip}_finger", file=str(path))
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        whole = next(g for g in spec.geoms if g.name == f"{tip}_collision")
        whole.contype, whole.conaffinity = 0, 0
        common = dict(rgba=[0.5, 0.5, 0.5, 0.0], contype=ROBOT_CONTYPE, conaffinity=1, group=COLLISION_GROUP, mass=0.0)
        spec.body(tip).add_geom(
            name=f"{tip}_finger", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{tip}_finger", **common
        ).density = 0.0
        # The pad: its face is the finger's innermost plane, its end the finger's tip.
        inward = -np.sign(pad[:, 0].mean())  # +1 for the finger on the -X side
        face = (pad[:, 0] * inward).max()
        end = pad[:, 2].max()
        middle = (FINGER_PAD_Z + end) / 2
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, to_body.flatten())
        # A point of the gripper's frame, in this finger's: rows of ``placed`` are those axes seen from the finger.
        placed, offset = mount_rot.T @ body_rot, (mount_pos - body_pos) @ body_rot
        pieces = []  # where the lining's pieces stand on the face: across and along it
        for half, (z0, z1) in (("near", (FINGER_PAD_Z, middle)), ("far", (middle, end))):
            (_, _), (below, below_faces) = split_by_plane(pad, pad_faces, np.array([0.0, 0.0, z1]), forward)
            (slab, _), _ = split_by_plane(below, below_faces, np.array([0.0, 0.0, z0]), forward)
            # Half-way along the slab: as wide as the face is there, as thick as the finger is there.
            at_ends = [slab[np.abs(slab[:, 2] - z) < 1e-6] for z in (z0, z1 - (1e-4 if half == "far" else 0.0))]
            if half == "far":  # the tip is chamfered: measure just short of it
                (_, _), (short, _) = split_by_plane(pad, pad_faces, np.array([0.0, 0.0, z1 - 4e-4]), forward)
                at_ends[1] = short[np.abs(short[:, 2] - (z1 - 4e-4)) < 1e-6]
            on_face = [section[(section[:, 0] * inward) > face - 5e-5] for section in at_ends]
            width = np.mean([section[:, 1].max() - section[:, 1].min() for section in on_face])
            centre_y = np.mean([(section[:, 1].max() + section[:, 1].min()) / 2 for section in on_face])
            back = np.mean([(section[:, 0] * inward).min() for section in at_ends])
            spec.body(tip).add_geom(
                name=f"{tip}_pad_{half}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[(face - back) / 2, width / 2, (z1 - z0) / 2],
                pos=offset + np.array([inward * (face + back) / 2, centre_y, (z0 + z1) / 2]) @ placed,
                quat=quat,
                **common,
            ).density = 0.0
            # This half's two outer corners, a sphere's radius in from the face's edges.
            along = z0 + LINING_RADIUS if half == "near" else z1 - LINING_RADIUS
            pieces += [(centre_y + side * (width / 2 - LINING_RADIUS), along) for side in (-1.0, 1.0)]
        pieces.append((float(np.mean([across for across, _ in pieces])), middle))
        for i, (across, along) in enumerate(pieces):
            spec.body(tip).add_geom(
                name=f"{tip}_lining_{i}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[LINING_RADIUS, 0.0, 0.0],
                pos=offset + np.array([inward * (face - LINING_RADIUS), across, along]) @ placed,
                **common,
            ).density = 0.0


WRIST_HARDWARE_MASS = 0.08  # camera, bracket and the cable's share: carried by the arm, unknown to its controller
MOTOR_RADIUS = 0.0285  # metres: the gripper's round motor housing, which the camera's bracket sits astride
MOTOR_FRONT = 0.045  # where that housing ends and the fingers' racks begin, along the gripper's forward axis
BOARD_HALF = (0.016, 0.016)  # metres: half the camera board's width and height
BOARD_FACES = (-0.024, -0.014)  # the board's back and front, along the view axis from the lens
BRACKET_WALL = 0.003  # metres: thickness of the printed bracket
BRACKET_SPAN = (0.028, 0.064)  # where the bracket's deck starts and ends, along the gripper's forward axis
BRACKET_DECK = 0.050  # how high above the gripper's axis that deck is


def add_wrist_camera_hardware(spec: mujoco.MjSpec, camera: PinholeCamera) -> None:
    """Draw the wrist camera and its printed bracket where the calibration found the lens, and add their weight.

    The camera's body has the camera's optical frame (+Z along the view, +X right, +Y down the
    image): the lens barrel ends at its origin and the board sits behind it, its back bare. The
    bracket is what the overhead footage shows of the real one, laid out in the gripper's frame (+X
    right, +Y down, +Z forward) so that it stands on the gripper: a deck over the gripper's motor
    housing, and a wall either side that comes up off the housing's flank, past the deck, to the
    board's edge. Its measures are the ones whose outline best covers the real bracket's in that
    footage. All of it is drawn in ``NOT_WRIST_GROUP``: it is right behind the lens and the wrist
    camera must not draw it.
    """
    rvec, centre = camera.opencv_pose()
    rotation = cv2.Rodrigues(rvec)[0]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.flatten())
    gripper = spec.body(camera.parent_body)
    body = gripper.add_body(name="wrist_camera_hardware", pos=centre, quat=quat)
    body.mass = WRIST_HARDWARE_MASS
    body.ipos = [0.0, 0.0, -0.018]
    body.inertia = [3e-5, 3e-5, 3e-5]
    body.explicitinertial = True
    box, cylinder = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    group = NOT_WRIST_GROUP
    _visual(
        body, "wrist_camera_lens", "camera_body", group, type=cylinder, size=[0.0075, 0.007, 0], pos=[0, 0, -0.007]
    )
    (half_width, half_height), (back, front) = BOARD_HALF, BOARD_FACES
    _visual(
        body,
        "wrist_camera_board",
        "camera_body",
        group,
        type=box,
        size=[half_width, half_height, (front - back) / 2],
        pos=[0, 0, (front + back) / 2],
    )
    inner = half_width + 0.0005
    outer = inner + BRACKET_WALL
    rear, fore = BRACKET_SPAN
    _visual(
        gripper,
        "wrist_camera_deck",
        "camera_bracket",
        group,
        type=box,
        size=[outer, BRACKET_WALL / 2, (fore - rear) / 2],
        pos=[centre[0], -BRACKET_DECK - BRACKET_WALL / 2, (fore + rear) / 2],
    )
    for side, sign in (("left", -1.0), ("right", 1.0)):
        corners = []
        for x in (sign * inner, sign * outer):
            # This side's edge of the board, of the deck, and the line along which the wall meets the housing.
            corners += [centre + rotation @ [x, y, z] for y in (-half_height, half_height) for z in BOARD_FACES]
            corners += [[centre[0] + x, -BRACKET_DECK - BRACKET_WALL, z] for z in BRACKET_SPAN]
            flank = -np.sqrt(MOTOR_RADIUS**2 - (centre[0] + x) ** 2)
            corners += [[centre[0] + x, flank, z] for z in (rear, MOTOR_FRONT)]
        mesh = spec.add_mesh(name=f"wrist_camera_wall_{side}")  # no faces given: the points' convex hull
        mesh.uservert = np.asarray(corners, dtype=float).flatten()
        _visual(
            gripper,
            f"wrist_camera_wall_{side}",
            "camera_bracket",
            group,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"wrist_camera_wall_{side}",
        )


def add_overhead_camera_body(spec: mujoco.MjSpec, camera: PinholeCamera, group: int) -> None:
    """Draw the overhead webcam where the calibration found it, so the viewer shows where it looks from.

    What holds it up is not modelled: nothing in the footage shows it. ``group`` is one the overhead
    camera itself does not draw.
    """
    body = spec.worldbody.add_body(name="overhead_camera_body", pos=camera.pos, quat=camera.quat)
    box, cylinder = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    # MuJoCo camera frame: it looks along -Z, so the housing sits on +Z behind the lens.
    _visual(
        body, "overhead_camera_lens", "camera_body", group, type=cylinder, size=[0.011, 0.004, 0], pos=[0, 0, 0.004]
    )
    _visual(
        body, "overhead_camera_housing", "camera_body", group, type=box, size=[0.050, 0.015, 0.014], pos=[0, 0, 0.022]
    )


def add_table_mount(spec: mujoco.MjSpec, table_z: float, group: int) -> None:
    """The adapter plate the arm stands on and the two clamps that hold it to the table's back edge.

    ``group`` is a group the overhead camera does not draw: that camera's photograph of the table
    already shows the real plate and clamps, flattened where it saw them.
    """
    world = spec.worldbody
    box, cylinder = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    plate_x, plate_half_y = (-0.036, 0.076), 0.060
    _visual(
        world,
        "mount_plate",
        "mount_plate",
        group,
        type=box,
        size=[(plate_x[1] - plate_x[0]) / 2, plate_half_y, (BASE_FLANGE_TOP - table_z) / 2],
        pos=[(plate_x[0] + plate_x[1]) / 2, 0.0, (BASE_FLANGE_TOP + table_z) / 2],
    )
    for side, y in (("left", 0.043), ("right", -0.043)):
        _visual(
            world,
            f"clamp_pad_{side}",
            "clamp_pad",
            group,
            type=cylinder,
            size=[0.011, 0.004, 0],
            pos=[-0.022, y, BASE_FLANGE_TOP + 0.004],
        )
        _visual(
            world,
            f"clamp_post_{side}",
            "clamp_steel",
            group,
            type=cylinder,
            size=[0.005, 0.045, 0],
            pos=[-0.022, y, BASE_FLANGE_TOP + 0.045],
        )
        _visual(
            world,
            f"clamp_arm_{side}",
            "clamp_steel",
            group,
            type=box,
            size=[0.030, 0.006, 0.008],
            pos=[-0.050, y, BASE_FLANGE_TOP + 0.085],
        )
        _visual(
            world,
            f"clamp_spine_{side}",
            "clamp_steel",
            group,
            type=box,
            size=[0.004, 0.008, 0.075],
            pos=[-0.078, y, BASE_FLANGE_TOP + 0.018],
        )
        _visual(
            world,
            f"clamp_jaw_{side}",
            "clamp_steel",
            group,
            type=box,
            size=[0.030, 0.006, 0.006],
            pos=[-0.050, y, table_z - 0.050],
        )
