"""Build the MuJoCo replica of the real teleop station.

The world frame is the follower arm's base frame: origin under the base, +X the way the arm
reaches, +Y to its left, +Z up.

Everything measured from the real setup lives in three places: ``room.py`` (where the table, the
bench, the floor and the partition are), ``calibration/results/`` (camera models, dynamics,
lighting, image models) and ``assets/textures/`` (the surfaces as the real cameras photographed
them, re-projected onto the model). ``build_spec`` only assembles them; to change what the
simulation looks like or how it moves, re-run the calibration scripts rather than editing numbers here.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from i2rt.simulation import gripper, robot_visuals, room
from i2rt.simulation.cameras import PinholeCamera
from i2rt.simulation.dataset import ARM_JOINTS, FINGER_JOINTS, FINGER_TRAVEL, SIM_ROOT, robot_xml
from i2rt.simulation.mesh_utils import grid_sheet, save_obj

if TYPE_CHECKING:
    from i2rt.simulation.task import Task

__all__ = ["ARM_JOINTS", "FINGER_JOINTS", "FINGER_TRAVEL", "SceneOptions", "build_model", "build_spec"]

ASSETS = SIM_ROOT / "assets"
TEXTURES = ASSETS / "textures"
RESULTS = SIM_ROOT / "calibration" / "results"
# Meshes derived at build time (the base without its flange, finger colliders, the textured sheets).
# They are regenerated whenever their source changes, so they live outside the package.
MESH_CACHE = Path(tempfile.gettempdir()) / "i2rt_simulation_meshes"

# Geom groups. Each real camera photographed the room itself, and a photograph only lines up from
# the viewpoint it was taken from, so each simulated camera draws the surfaces baked from its own
# footage. The interactive viewer shows the wrist camera's set: that camera looked all around.
GROUP_NOT_WRIST = robot_visuals.NOT_WRIST_GROUP  # the wrist camera's own bracket
GROUP_VISUAL = robot_visuals.VISUAL_GROUP  # seen by every camera
GROUP_COLLISION = robot_visuals.COLLISION_GROUP  # never drawn
GROUP_OVERHEAD_ONLY = 4  # the overhead camera's photograph of its view
GROUP_ROOM = 5  # the room as the wrist camera photographed it; everything but the overhead camera draws it
VIEWER_GROUPS = (0, GROUP_NOT_WRIST, GROUP_VISUAL, GROUP_ROOM)
CAMERA_GROUPS = {
    "overhead": (0, GROUP_NOT_WRIST, GROUP_VISUAL, GROUP_OVERHEAD_ONLY),
    "right_wrist": (0, GROUP_VISUAL, GROUP_ROOM),
}

_JSON_CACHE: dict[Path, tuple[int, dict]] = {}


def load_json(name: str, default: dict | None = None) -> dict:
    """A calibration result from ``calibration/results/`` (re-read only when the file changes)."""
    path = RESULTS / name
    if not path.is_file():
        if default is None:
            raise FileNotFoundError(f"{path} is missing: run the calibration scripts (see README.md)")
        return default
    modified = path.stat().st_mtime_ns
    cached = _JSON_CACHE.get(path)
    if cached is None or cached[0] != modified:
        _JSON_CACHE[path] = cached = (modified, json.loads(path.read_text()))
    return cached[1]


@dataclass
class SceneOptions:
    backdrop: bool = True
    """The photographed surfaces. Off leaves the plain solids (faster, and what the bake itself uses)."""
    wrist_camera_hardware: bool = True
    """Draw the wrist camera and its bracket on the gripper, and add their weight."""
    timestep: float = 1.0 / 480.0
    """Physics step [s]: sixteen of them make exactly one 1/30 s frame of the recorded data."""


def load_cameras() -> dict[str, PinholeCamera]:
    """The calibrated cameras, keyed by the names the dataset uses."""
    return {name: PinholeCamera.load(RESULTS / f"{name}_camera.json") for name in ("overhead", "right_wrist")}


def _add_camera(body: mujoco.MjsBody, camera: PinholeCamera) -> None:
    cam = body.add_camera(name=camera.name)
    cam.pos = camera.pos
    cam.quat = camera.quat
    cam.resolution = [camera.width, camera.height]
    cam.sensor_size = [0.0064, 0.0048]
    cam.focal_pixel = [camera.fx, camera.fy]
    cam.principal_pixel = [camera.width / 2.0 - (camera.cx + 0.5), camera.height / 2.0 - (camera.cy + 0.5)]


# ---------------------------------------------------------------------------------------------------
# The room
# ---------------------------------------------------------------------------------------------------

_UNLIT_RGBA = 1e-3
_BOX = mujoco.mjtGeom.mjGEOM_BOX


def _sheet_mesh(sheet: room.Sheet, cell: float = 0.25) -> Path:
    """An OBJ of ``sheet``, cut into cells so per-vertex lighting stays even across a large surface."""
    path = MESH_CACHE / f"sheet_{sheet.name}.obj"
    stamp = path.with_suffix(".stamp")
    key = json.dumps(sheet.to_json(), sort_keys=True) + f"{cell}"
    if path.is_file() and stamp.is_file() and stamp.read_text() == key:
        return path
    MESH_CACHE.mkdir(parents=True, exist_ok=True)
    cols, rows = max(round(sheet.width / cell), 1) + 1, max(round(sheet.height / cell), 1) + 1
    u, v = np.meshgrid(np.linspace(0.0, 1.0, cols), np.linspace(0.0, 1.0, rows))
    points = sheet.origin + (u * sheet.width)[..., None] * sheet.u + (v * sheet.height)[..., None] * sheet.v
    save_obj(path, *grid_sheet(points, np.stack([u, v], axis=-1)))
    stamp.write_text(key)
    return path


def _add_sheet(spec: mujoco.MjSpec, sheet: room.Sheet, texture: Path, group: int, lit: bool) -> None:
    """A photographed surface: a sheet carrying a texture re-projected from real footage."""
    name = f"{sheet.name}_photo"
    spec.add_texture(name=f"{name}_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(texture))
    material = spec.add_material(name=f"{name}_mat")
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{name}_tex"
    material.specular = 0.0
    material.shininess = 0.0
    # A lit sheet receives the scene's lights, which are balanced to sum to one on a horizontal
    # surface, so it shows its photograph plus simulated shadows. An unlit sheet must show its
    # photograph exactly whatever the lights do: MuJoCo's emission is ``emission * rgba`` while
    # ambient and diffuse are ``rgba``, so a near-zero rgba with a matching large emission leaves
    # the emitted texture at full strength and the lit terms at nothing.
    if lit:
        material.emission = 0.0
        material.rgba = [1.0, 1.0, 1.0, 1.0]
    else:
        material.emission = 1.0 / _UNLIT_RGBA
        material.rgba = [_UNLIT_RGBA, _UNLIT_RGBA, _UNLIT_RGBA, 1.0]
    mesh = spec.add_mesh(name=f"{name}_mesh", file=str(_sheet_mesh(sheet)))
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    spec.worldbody.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=f"{name}_mesh",
        material=f"{name}_mat",
        contype=0,
        conaffinity=0,
        group=group,
    )


def _solid(
    spec: mujoco.MjSpec,
    name: str,
    x: tuple[float, float],
    y: tuple[float, float],
    z: tuple[float, float],
    paint: tuple[float, float, float] | str,
    collide: bool = False,
) -> mujoco.MjsGeom:
    """A box of furniture, painted a plain colour or a named material.

    Drawn for the viewer and the wrist camera; the overhead camera has its photograph.
    """
    lo, hi = np.array([x[0], y[0], z[0]]), np.array([x[1], y[1], z[1]])
    geom = spec.worldbody.add_geom(name=name, type=_BOX, size=(hi - lo) / 2.0, pos=(hi + lo) / 2.0, group=GROUP_ROOM)
    if isinstance(paint, str):
        geom.material = paint
    else:
        geom.rgba = [*paint, 1.0]
    if collide:
        geom.friction = [0.45, 0.003, 0.0002]
        geom.solref = [0.004, 1.0]
    else:
        geom.contype, geom.conaffinity = 0, 0
    return geom


def _add_wall(spec: mujoco.MjSpec, sheet: room.Sheet, rgb: tuple[float, float, float], specular: float = 0.0) -> None:
    """A plain one-sided wall: opaque from the side it faces, invisible from behind."""
    material = spec.add_material(name=f"{sheet.name}_mat")
    material.rgba = [*rgb, 1.0]
    material.specular, material.shininess = specular, 0.3
    mesh = spec.add_mesh(name=f"{sheet.name}_mesh", file=str(_sheet_mesh(sheet)))
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    spec.worldbody.add_geom(
        name=sheet.name,
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=f"{sheet.name}_mesh",
        material=f"{sheet.name}_mat",
        contype=0,
        conaffinity=0,
        group=GROUP_ROOM,
    )


def _add_furniture(spec: mujoco.MjSpec) -> None:
    """Table, bench, floor and partition as solid geometry in the real things' colours."""
    colours = load_json("room_colours.json", default={})
    steel = (0.13, 0.13, 0.14)
    tx, ty, tz = room.TABLE_X, room.TABLE_Y, room.TABLE_Z
    # The table top is a dark laminate with a soft sheen. It has no detail of its own, so it is one
    # colour (as the wrist camera sees it; ``calibration/appearance.py`` fits colour and gloss) and
    # the lights do the rest.
    laminate = spec.add_material(name="table_top")
    laminate.rgba = [*colours.get("table", (0.25, 0.26, 0.27)), 1.0]
    laminate.specular, laminate.shininess = 0.3, 0.05
    _solid(spec, "table", tx, ty, (tz - room.TABLE_THICKNESS, tz), "table_top", collide=True)
    legs = [(x, y) for x in (tx[0] + 0.05, tx[1] - 0.05) for y in (ty[0] + 0.05, ty[1] - 0.05)]
    for i, (x, y) in enumerate(legs):
        z = (room.FLOOR_Z, tz - room.TABLE_THICKNESS)
        _solid(spec, f"table_leg{i}", (x - 0.025, x + 0.025), (y - 0.025, y + 0.025), z, steel)

    bench_rgb = tuple(colours.get("bench", (0.74, 0.62, 0.45)))
    bx, by, bz = room.BENCH_X, room.BENCH_Y, room.BENCH_Z
    _solid(spec, "bench", bx, by, (bz - room.BENCH_THICKNESS, bz), bench_rgb, collide=True)
    for i, y in enumerate(np.linspace(by[0] + 0.05, by[1] - 0.05, 3)):
        z = (room.FLOOR_Z, bz - room.BENCH_THICKNESS)
        _solid(spec, f"bench_leg{i}", (bx[0] + 0.03, bx[0] + 0.08), (y - 0.025, y + 0.025), z, steel)

    floor = spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[6.0, 6.0, 0.1],
        pos=[1.0, 0.0, room.FLOOR_Z],
        rgba=[*room.CARPET_COLOUR, 1.0],
        group=GROUP_ROOM,
    )
    floor.friction = [0.6, 0.003, 0.0002]
    carpet = TEXTURES / "floor_carpet.png"
    if carpet.is_file():
        spec.add_texture(name="carpet_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(carpet))
        material = spec.add_material(name="carpet")
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "carpet_tex"
        material.texrepeat = [1.0 / room.CARPET_TILE, 1.0 / room.CARPET_TILE]
        material.texuniform = True
        material.specular, material.shininess = 0.0, 0.0
        floor.material = "carpet"
        floor.rgba = [1.0, 1.0, 1.0, 1.0]

    # The partition along the table's +Y edge: a white beam, posts, and a dark pane above the beam.
    # Both are materials so that each camera can have them as it exposes them (calibration/appearance.py).
    white = spec.add_material(name="partition_white")
    white.rgba = [*room.PARTITION_COLOUR, 1.0]
    white.specular, white.shininess = 0.0, 0.0
    py = room.PARTITION_Y
    ends = room.PARTITION_X
    beam = (tz - 0.30, tz + room.PARTITION_BEAM_TOP)
    _solid(spec, "partition_beam", ends, py, beam, "partition_white", collide=True)
    for i, x in enumerate((ends[0] + 0.03, ends[1] - 0.03)):
        height = (room.FLOOR_Z, room.PARTITION_TOP)
        _solid(spec, f"partition_post{i}", (x - 0.03, x + 0.03), py, height, "partition_white")
    _add_wall(spec, room.partition_pane(), room.PARTITION_PANE_COLOUR, specular=0.3)


def _add_room(spec: mujoco.MjSpec, options: SceneOptions) -> None:
    """The solid furniture, and on top of it the photographs of how it really looks."""
    _add_furniture(spec)
    back = room.wrist_sheets()["back"]
    if not options.backdrop or not (TEXTURES / "wrist_back.png").is_file():
        _add_wall(spec, back, room.WALL_COLOUR)  # the room still ends where the photograph would hang
    if not options.backdrop:
        return
    for name, sheet in room.wrist_sheets().items():
        texture = TEXTURES / f"wrist_{name}.png"
        if texture.is_file():
            _add_sheet(spec, sheet, texture, GROUP_ROOM, lit=False)
    texture = TEXTURES / "overhead_view.png"
    if texture.is_file():
        _add_sheet(spec, room.overhead_sheet(), texture, GROUP_OVERHEAD_ONLY, lit=True)


# ---------------------------------------------------------------------------------------------------
# Lighting
# ---------------------------------------------------------------------------------------------------

DEFAULT_LIGHTING = {
    "ambient": 0.62,  # share of a horizontal surface's light that comes from everywhere
    "count": 5,  # directional lights in the cluster
    "spread_deg": 16.0,  # how far the cluster's lights fan out around its main direction
    "lean_deg": 0.0,  # how far the main direction leans from straight down...
    "heading_deg": 0.0,  # ...and towards which way shadows then fall (0 = +X, 90 = +Y)
    "specular": 0.25,
    "shadow_strength": 1.0,  # 1: shadows as dark as the lights make them
    "shadow_blur": 0.014,  # width (sigma) of a shadow's soft edge on the table [m]
}


def lighting_parameters() -> dict:
    return {**DEFAULT_LIGHTING, **load_json("lighting.json", default={})}


def light_directions(lighting: dict) -> np.ndarray:
    """Unit travel directions of the light cluster (count, 3): one along the main direction, the rest fanned around it."""
    lean, heading, spread = (np.radians(lighting[k]) for k in ("lean_deg", "heading_deg", "spread_deg"))
    main = np.array([np.sin(lean) * np.cos(heading), np.sin(lean) * np.sin(heading), -np.cos(lean)])
    side = np.cross(main, [0.0, 1.0, 0.0] if abs(main[1]) < 0.9 else [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    other = np.cross(main, side)
    count = int(lighting["count"])
    directions = [main]
    for i in range(1, count):
        around = 2.0 * np.pi * i / max(count - 1, 1)
        fanned = np.cos(spread) * main + np.sin(spread) * (np.cos(around) * side + np.sin(around) * other)
        directions.append(fanned / np.linalg.norm(fanned))
    return np.array(directions)


def light_strengths(lighting: dict, directions: np.ndarray) -> np.ndarray:
    """Diffuse intensity of each light such that ambient plus all of them is exactly 1 on a horizontal surface."""
    share = (1.0 - lighting["ambient"]) / len(directions)
    return share / np.maximum(-directions[:, 2], 0.2)


def _add_lights(spec: mujoco.MjSpec) -> None:
    """Soft office lighting: mostly ambient, plus a cluster of ceiling lights whose shadows blend into a penumbra.

    The components are balanced so a horizontal, upward-facing surface receives exactly 1.0: the
    photographed table then reproduces its photograph wherever nothing shades it. Where the cluster
    points -- which way shadows fall -- is fitted to the footage (``calibration/lighting.py``).
    """
    lighting = lighting_parameters()
    spec.visual.headlight.ambient = [lighting["ambient"]] * 3
    spec.visual.headlight.diffuse = [0.0] * 3
    spec.visual.headlight.specular = [0.0] * 3
    directions = light_directions(lighting)
    for i, (direction, strength) in enumerate(zip(directions, light_strengths(lighting, directions), strict=True)):
        light = spec.worldbody.add_light(name=f"ceiling{i}", pos=[0.3, 0.0, 2.5], dir=direction.tolist())
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        light.diffuse = [float(strength)] * 3
        light.specular = [lighting["specular"] / len(directions)] * 3
        light.castshadow = True


def apply_lighting(model: mujoco.MjModel, lighting: dict) -> None:
    """Re-aim and re-balance the light cluster of a compiled model (the count must not change)."""
    directions = light_directions(lighting)
    strengths = light_strengths(lighting, directions)
    model.vis.headlight.ambient[:] = lighting["ambient"]
    for i, (direction, strength) in enumerate(zip(directions, strengths, strict=True)):
        light = model.light(f"ceiling{i}").id
        model.light_dir[light] = direction
        model.light_diffuse[light] = strength
        model.light_specular[light] = lighting["specular"] / len(directions)


# ---------------------------------------------------------------------------------------------------
# Robot dynamics
# ---------------------------------------------------------------------------------------------------

COMMAND_LIMIT_BUFFER = 0.15  # rad beyond a joint limit that i2rt.robots.get_robot lets a position command reach

DEFAULT_DYNAMICS = {
    # Motor-side PD gains the real arm runs (i2rt/robots/config/yam_v1.yml) and joint-space
    # mechanical parameters. The mechanical ones are fitted to recorded command/response pairs by
    # calibration/dynamics.py; these are the starting values.
    "kp": [80.0, 80.0, 80.0, 10.0, 10.0, 10.0],
    "kd": [5.0, 5.0, 5.0, 1.5, 1.5, 1.5],
    "gravity_comp_factor": [1.0, 1.1, 1.1, 1.2, 1.0, 1.0],
    "armature": [0.05, 0.05, 0.05, 0.005, 0.005, 0.005],
    "damping": [0.5, 0.5, 0.5, 0.05, 0.05, 0.05],
    "frictionloss": [0.3, 0.3, 0.3, 0.06, 0.06, 0.06],
    "torque_limit": [28.0, 28.0, 28.0, 10.0, 10.0, 10.0],
    # The gripper's drive (gripper.py). Its gains, torque limit and gearing are the real gripper's, read
    # from its config; these are the rest, fitted to how its reading moves in recordings (calibration/gripper.py).
    "gripper_inertia": 0.0018,  # kg m^2 at the motor's output: a DM4310's rotor through its 10:1 gear
    "gripper_friction": 0.228,  # Nm at the motor with the jaws free: rack, pinion and slides
    "gripper_load_friction": 0.494,  # Nm more of it per Nm the jaws squeeze with: the slides bind under load
    "gripper_damping": 0.0,  # Nm s/rad at the motor, beyond its own kd
    "gripper_stiffness": 19.7,  # Nm/rad the motor feels with both pads pressed flush against something rigid
    "gripper_give_damping": 300.0,  # N s/m at each finger across that give
    "pad_lining": 0.00131,  # m each pad's soft lining stands proud of the printed finger's face
    "pad_stiffness": 35200.0,  # N/m of that lining while it is soft; pressed nearly flush it goes solid
    # Of the pads on what they hold. Not fitted, and the recordings cannot give it; they do bound it. A
    # plug taken askew is square to the real jaws within a third of a second (the tilt of its USB ports
    # in the wrist view), and between flat pads this far apart it can only turn square by sliding on
    # them, which friction above 0.51 forbids: it stays wedged, then leaves all at once.
    "pad_friction": 0.4,
}


def dynamics_parameters() -> dict:
    params = dict(DEFAULT_DYNAMICS)
    params.update(load_json("dynamics.json", default={}))
    return params


def _add_robot_dynamics(spec: mujoco.MjSpec) -> None:
    """Joint mechanics and the motors' own PD loops.

    The real arm sends each motor a position target, kp, kd and a feed-forward torque; the motor
    closes the PD loop itself at kHz rates. A MuJoCo position actuator with ``kv`` is that loop
    (integrated implicitly, so it is stable at the simulation step). The gravity feed-forward is
    added by the controller in ``env.py``, as on the real arm. The gripper's motor is one more such
    loop, behind the force limiter and in front of fingers that give: ``gripper.py``.
    """
    dyn = dynamics_parameters()
    for i, name in enumerate(ARM_JOINTS):
        joint = spec.joint(name)
        joint.armature = dyn["armature"][i]
        joint.damping = [dyn["damping"][i], 0.0, 0.0]  # linear term of MuJoCo's damping polynomial
        joint.frictionloss = dyn["frictionloss"][i]
        actuator = spec.add_actuator(name=f"motor{i + 1}", target=name)
        actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
        actuator.set_to_position(kp=dyn["kp"][i], kv=dyn["kd"][i])
        actuator.forcelimited = True
        actuator.forcerange = [-dyn["torque_limit"][i], dyn["torque_limit"][i]]
        # Targets are limited as the real controller limits them (and the viewer's sliders span this).
        actuator.ctrllimited = True
        actuator.ctrlrange = [joint.range[0] - COMMAND_LIMIT_BUFFER, joint.range[1] + COMMAND_LIMIT_BUFFER]
    gripper.add_drive(spec, dyn)


# ---------------------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------------------


def set_solver(spec: mujoco.MjSpec, options: SceneOptions) -> None:
    """How the station's physics is stepped (and the bench's, on which ``calibration/gripper.py`` fits the gripper)."""
    spec.option.timestep = options.timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0  # stiffer friction, so grasped objects do not creep out of the fingers


def build_spec(options: SceneOptions | None = None, task: Task | None = None) -> mujoco.MjSpec:
    """The station, and on its table whatever ``task`` puts there (nothing, without one)."""
    options = options or SceneOptions()
    source_xml = Path(robot_xml())
    spec = mujoco.MjSpec.from_file(str(source_xml))
    spec.modelname = "yam_station"
    set_solver(spec, options)
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1440
    spec.visual.quality.shadowsize = 4096
    spec.visual.quality.offsamples = 4
    spec.visual.map.znear = 0.002  # the wrist camera sits a few centimetres from the fingers
    spec.visual.map.zfar = 12.0
    spec.stat.extent = 1.0
    spec.stat.center = [0.3, 0.0, 0.15]
    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.86, 0.87, 0.88],
        rgb2=[0.55, 0.56, 0.58],
        width=64,
        height=384,
    )

    cameras = load_cameras()
    robot_visuals.add_materials(spec)
    robot_visuals.paint_robot(spec, source_xml, MESH_CACHE)
    robot_visuals.add_finger_colliders(spec, source_xml, MESH_CACHE)
    robot_visuals.add_table_mount(spec, room.TABLE_Z, GROUP_ROOM)
    if options.wrist_camera_hardware:
        robot_visuals.add_wrist_camera_hardware(spec, cameras["right_wrist"])
    _add_robot_dynamics(spec)
    _add_room(spec, options)
    _add_lights(spec)
    _add_camera(spec.worldbody, cameras["overhead"])
    robot_visuals.add_overhead_camera_body(spec, cameras["overhead"], GROUP_ROOM)
    _add_camera(spec.body(cameras["right_wrist"].parent_body), cameras["right_wrist"])
    if task is not None:
        task.build(spec)
    for site in spec.sites:
        site.rgba = [0.0, 0.0, 0.0, 0.0]  # markers: the gripper model's tool centre, a task's reference points
    return spec


def build_gravity_model() -> mujoco.MjModel:
    """The plain arm + gripper model the real controller computes its gravity feed-forward from."""
    return mujoco.MjModel.from_xml_path(robot_xml())


def build_model(options: SceneOptions | None = None, task: Task | None = None) -> mujoco.MjModel:
    return build_spec(options, task).compile()
