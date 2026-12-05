"""Tests for the simulated station. Physics and geometry run anywhere; rendering needs an OpenGL context."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

# The simulation needs OpenCV, which the package's core dependencies do not include (the teleop
# recorder in i2rt.robot_learning needs it too). Without it there is nothing to test here.
pytest.importorskip("cv2", reason="i2rt.simulation needs opencv-python (uv pip install opencv-python-headless)")

import cv2

from i2rt.simulation import gripper, mesh_utils, robot_visuals, room, scene
from i2rt.simulation.calibration import gripper as gripper_bench
from i2rt.simulation.cameras import PinholeCamera, look_at_quat
from i2rt.simulation.dataset import (
    ARM_JOINTS,
    DEFAULT_DATASET,
    FINGER_CLOSED,
    FINGER_JOINTS,
    FINGER_TRAVEL,
    load_episodes,
    not_simulated,
)
from i2rt.simulation.env import COMMAND_LIMIT_BUFFER, IMAGE_KEY, STATE_KEY, EnvConfig, YamStationEnv
from i2rt.simulation.run_policy import rollout

REACHING = np.array([0.2, 0.9, 0.8, -0.3, 0.1, 0.0, 1.0])  # the gripper out over the table, open
WORKING = np.array([0.14, 1.59, 1.09, -0.79, 0.09, 0.0, 1.0])  # the recordings' typical pose: in both cameras' view


@pytest.fixture(scope="module")
def env() -> YamStationEnv:
    return YamStationEnv(EnvConfig(cameras=()))


@pytest.fixture(scope="module")
def camera_env() -> YamStationEnv:
    """An environment with both cameras, or a skip where nothing can be rendered."""
    environment = YamStationEnv(EnvConfig())
    try:
        environment.render("overhead")
    except Exception as error:  # no display / GL backend on this machine
        pytest.skip(f"no OpenGL context for offscreen rendering: {error}")
    return environment


@pytest.fixture(scope="module")
def episodes() -> list:
    if not DEFAULT_DATASET.is_dir():
        pytest.skip(f"the recorded dataset is not at {DEFAULT_DATASET}")
    return load_episodes()


# ---- geometry ------------------------------------------------------------------------------------------


def test_plane_cut_keeps_every_bit_of_surface() -> None:
    vertices, faces = mesh_utils.frustum(0.04, 0.03, 0.08, segments=24)

    def area(v: np.ndarray, f: np.ndarray) -> float:
        t = v[f]
        return float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())

    (upper, upper_faces), (lower, lower_faces) = mesh_utils.split_by_plane(
        vertices, faces, np.array([0, 0, 0.031]), np.array([0, 0, 1.0])
    )
    assert area(upper, upper_faces) + area(lower, lower_faces) == pytest.approx(area(vertices, faces), rel=1e-9)
    assert upper[:, 2].min() >= 0.031 - 1e-9 and lower[:, 2].max() <= 0.031 + 1e-9


def test_camera_projection_round_trip() -> None:
    position = np.array([0.7, -0.03, 0.6])
    camera = PinholeCamera(
        "probe",
        position.tolist(),
        look_at_quat(position, np.array([0.3, 0.0, 0.0])).tolist(),
        380.0,
        505.0,
        322.0,
        238.0,
    )
    points = np.array([[0.3, 0.0, 0.0], [0.1, 0.25, 0.0], [0.55, -0.3, 0.0]])
    pixels = camera.project(points, np.zeros(3), np.eye(3))
    assert np.allclose(pixels[0, :2], [322.0, 238.0], atol=1e-6)  # it looks straight at the first point
    assert np.all(pixels[:, 2] > 0)
    assert np.allclose(camera.pixel_to_plane(pixels[:, :2], 0.0), points, atol=1e-9)


def test_opencv_pose_round_trip() -> None:
    rvec, tvec = np.array([-0.63, 0.01, 0.02]), np.array([0.001, -0.067, 0.078])
    camera = PinholeCamera.from_opencv("probe", rvec, tvec, (285.0, 380.0, 333.0, 271.0, -0.03, 0.0), "gripper")
    back_rvec, back_tvec = camera.opencv_pose()
    assert np.allclose(back_rvec, rvec, atol=1e-9) and np.allclose(back_tvec, tvec, atol=1e-12)
    # OpenCV looks along +Z with +Y down; MuJoCo cameras look along -Z with +Y up.
    assert np.allclose(camera.rotation[:, 2], -cv2.Rodrigues(rvec)[0][:, 2])


def test_sheets_face_the_workspace_and_match_their_textures() -> None:
    workspace = np.array([0.35, 0.0, 0.25])
    sheets = {f"wrist_{name}": sheet for name, sheet in room.wrist_sheets().items()}
    sheets["overhead_view"] = room.overhead_sheet()
    for name, sheet in sheets.items():
        assert np.isclose(np.linalg.norm(sheet.normal), 1.0)
        assert (workspace - sheet.origin) @ sheet.normal > 0, f"{name} is drawn facing away from the arm"
        corners = sheet.corners()
        assert np.allclose(corners[2] - corners[0], sheet.width * sheet.u + sheet.height * sheet.v)
        texture = cv2.imread(str(scene.TEXTURES / f"{name}.png"))
        assert texture is not None, f"{name}.png has not been baked"
        assert texture.shape[1] / texture.shape[0] == pytest.approx(sheet.width / sheet.height, rel=0.02)


def test_overhead_photograph_keeps_the_arm_s_foot_and_loses_the_outlet() -> None:
    """The outlet is painted out of the overhead photograph; what stands at the arm's foot is not.

    Both are dark or colourful things on a grey table a hand's width apart, and the outlet's
    removal once took the base plate, its cable and the table's edge along with it.
    """
    photo = cv2.imread(str(scene.TEXTURES / "overhead_view.png"))
    points = room.overhead_sheet().points(room.OVERHEAD_RESOLUTION)
    assert points.shape[:2] == photo.shape[:2]
    x, y = points[..., 0], points[..., 1]
    grey = photo.astype(np.float32).mean(axis=2)
    saturation = cv2.cvtColor(photo, cv2.COLOR_BGR2HSV)[..., 1]
    table = np.median(grey[(x > 0.45) & (x < 0.60) & (np.abs(y) < 0.2)])
    foot = (x > 0.0) & (x < 0.07) & (np.abs(y) < 0.06)
    assert (grey[foot] < 0.5 * table).mean() > 0.1, "the arm's base plate is missing from the photograph"
    (x0, x1), (y0, y1), _ = room.OUTLET_VOLUME
    outlet = (x > x0) & (x < x1) & (y > y0) & (y < y1)
    assert (saturation[outlet] > 60).mean() < 0.001, "the outlet's tape is still in the photograph"


def test_painting_something_out_leaves_no_seam() -> None:
    """A patch filled by ``fill_smooth`` continues the shading around it, a shadow running into it included."""
    pytest.importorskip("scipy", reason="the calibration scripts need SciPy")
    from i2rt.simulation.calibration.common import fill_smooth

    rows, columns = np.mgrid[0:160, 0:200].astype(np.float32)
    shadow = 30.0 * np.exp(-((columns - 100) ** 2 + (rows - 40) ** 2) / (2 * 25.0**2))  # off the trend of the rest
    shading = np.repeat((150.0 + 0.2 * columns - shadow)[..., None], 3, axis=2)
    picture = shading.copy()
    picture[70:110, 80:120] = (255, 60, 20)  # the thing to paint out
    hole = np.zeros((160, 200), bool)
    hole[62:118, 72:128] = True
    filled = fill_smooth(picture.astype(np.uint8), hole).astype(np.float32)
    assert np.abs(filled - shading)[hole].max() < 8.0
    # No step where the patch meets the picture: across its rim it changes as the shading does.
    top = (filled[59, 72:128] - filled[65, 72:128]) - (shading[59, 72:128] - shading[65, 72:128])
    side = (filled[62:118, 69] - filled[62:118, 75]) - (shading[62:118, 69] - shading[62:118, 75])
    assert np.abs(top).max() < 4.0 and np.abs(side).max() < 4.0


# ---- calibration results ---------------------------------------------------------------------------------


def test_calibrated_cameras_are_where_the_real_ones_are() -> None:
    cameras = scene.load_cameras()
    wrist, overhead = cameras["right_wrist"], cameras["overhead"]
    # The wrist camera rides on top of the gripper (the gripper frame's +Y is down, +Z forward),
    # ahead of the wrist, pitched down towards the fingertips.
    assert wrist.parent_body == "gripper"
    assert -0.10 < wrist.pos[1] < -0.04 and 0.04 < wrist.pos[2] < 0.12 and abs(wrist.pos[0]) < 0.01
    forward = -wrist.rotation[:, 2]
    assert 20.0 < np.degrees(np.arctan2(forward[1], forward[2])) < 50.0
    # The overhead camera hangs in front of the arm, above the table, looking back and down at it.
    assert overhead.parent_body == "world"
    assert 0.4 < overhead.pos[0] < 1.1 and 0.4 < overhead.pos[2] < 1.0
    forward = -overhead.rotation[:, 2]
    assert forward[2] < -0.7 and forward[0] < 0
    for camera in cameras.values():
        assert (camera.width, camera.height) == (640, 480)


def test_calibration_results_are_complete() -> None:
    for name, keys in {
        "dynamics.json": ("armature", "damping", "frictionloss", "gravity_comp_factor"),
        "lighting.json": ("lean_deg", "heading_deg", "ambient", "shadow_blur"),
        "image_models.json": ("overhead", "right_wrist"),
        "appearance.json": ("overhead", "right_wrist"),
        "room_colours.json": ("table", "bench"),
    }.items():
        stored = json.loads((scene.RESULTS / name).read_text())
        assert all(key in stored for key in keys), f"{name} lacks one of {keys}"
    dynamics = scene.dynamics_parameters()
    assert all(len(dynamics[key]) == 6 for key in ("kp", "kd", "armature", "damping", "frictionloss"))
    # The motors' own gains are the real arm's (i2rt/robots/config/yam_v1.yml), not fitted.
    assert dynamics["kp"] == [80.0, 80.0, 80.0, 10.0, 10.0, 10.0]
    assert dynamics["kd"] == [5.0, 5.0, 5.0, 1.5, 1.5, 1.5]
    # The wrist camera's table sheen is a measured map, and the renderer goes without it silently
    # when the file is missing -- which the repository's *.npz ignore rule would arrange on a fresh
    # clone if the simulation's own .gitignore did not make an exception.
    sheen = np.load(scene.ASSETS / "right_wrist_table_sheen.npz")
    assert sheen["sheen"].ndim == 3 and sheen["sheen"].shape[2] == 3
    assert float(sheen["inverse_height"]) >= 0.0
    # What the table mirrors is the lamps, and they are white. A tint is the outlet's cardboard or
    # the plug having got into the measurement, to show up as a smudge on the empty table.
    assert np.abs(sheen["sheen"][..., 0] - sheen["sheen"][..., 2]).max() < 10.0


# ---- scene ---------------------------------------------------------------------------------------------


def test_scene_has_the_station(env: YamStationEnv) -> None:
    model = env.model
    for camera in ("overhead", "right_wrist"):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera) >= 0
    for geom in (
        "table",
        "bench",
        "floor",
        "partition_beam",
        "partition_pane",
        "bench_photo",
        "back_photo",
        "overhead_view_photo",
    ):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom) >= 0, f"no {geom} in the scene"
    assert model.cam_bodyid[model.camera("right_wrist").id] == model.body("gripper").id
    # Six arm joints, each with its motor; the gripper's one motor, and the two fingers that hang on it.
    assert model.nu == 7 and model.njnt == 9


def test_no_outlet_plug_or_box_in_the_scene(env: YamStationEnv) -> None:
    names = [env.model.geom(i).name for i in range(env.model.ngeom)] + [
        env.model.body(i).name for i in range(env.model.nbody)
    ]
    assert not any(word in name for name in names for word in ("outlet", "plug", "box", "cup", "ball"))


def test_robot_keeps_the_real_arm_s_mass(env: YamStationEnv) -> None:
    """Visual geometry adds no mass: the simulated arm weighs what the controller's model does, plus the camera."""
    plain = scene.build_gravity_model()
    robot = sum(env.model.body_mass[env.model.body(name).id] for name in robot_visuals.ROBOT_LINKS)
    assert robot == pytest.approx(plain.body_mass.sum(), abs=1e-6)
    extra = env.model.body_mass.sum() - robot
    assert extra == pytest.approx(robot_visuals.WRIST_HARDWARE_MASS, abs=1e-6)


def test_every_link_is_drawn_where_it_is(env: YamStationEnv) -> None:
    """A link's painted mesh lies exactly on the model's own geom for it, at any pose.

    The gripper's housing is the one that can go astray: the arm and gripper models are joined
    through a ``<frame>``, and a copy made without it floats away from the wrist.
    """
    plain = scene.build_gravity_model()  # the arm and gripper as the repo ships them
    plain_data = mujoco.MjData(plain)
    env.reset(REACHING, images=False)
    for joint in (*ARM_JOINTS, *FINGER_JOINTS):
        plain_data.qpos[plain.joint(joint).qposadr] = env.data.qpos[env.model.joint(joint).qposadr]
    mujoco.mj_forward(plain, plain_data)
    for link in robot_visuals.ROBOT_LINKS:
        body = plain.body(link).id
        original = next(g for g in range(plain.ngeom) if plain.geom_bodyid[g] == body)
        collider = env.model.geom(f"{link}_collision").id
        assert np.allclose(env.data.geom_xpos[collider], plain_data.geom_xpos[original], atol=1e-6), link
        if link == "base":
            continue  # drawn as a mesh of its own: the housing without its flange
        visual = env.model.geom(f"{link}_visual").id
        assert np.allclose(env.data.geom_xpos[visual], plain_data.geom_xpos[original], atol=1e-6), link
        assert np.allclose(env.data.geom_xmat[visual], plain_data.geom_xmat[original], atol=1e-6), link


def test_the_camera_bracket_stands_on_the_gripper(env: YamStationEnv) -> None:
    """Nothing holds the wrist camera up but its bracket: its walls reach from the gripper's housing to the board."""
    model, data = env.model, env.data
    env.reset(REACHING, images=False)
    gripper = data.body("gripper")
    rotation, origin = gripper.xmat.reshape(3, 3), gripper.xpos
    links = np.zeros(mujoco.mjNGROUP, np.uint8)
    links[robot_visuals.VISUAL_GROUP] = 1  # the painted links, not the bracket itself
    hit = np.zeros(1, np.int32)
    for side in ("left", "right"):
        wall = model.geom(f"wrist_camera_wall_{side}").id
        mesh = model.geom_dataid[wall]
        points = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        in_gripper = (data.geom_xpos[wall] + points @ data.geom_xmat[wall].reshape(3, 3).T - origin) @ rotation
        foot = in_gripper[in_gripper[:, 1] > in_gripper[:, 1].max() - 1e-6].mean(axis=0)  # +Y is down: the wall's base
        # From just above the base, straight down: the housing's flank is right there.
        start = origin + rotation @ (foot - [0.0, 0.002, 0.0])
        distance = mujoco.mj_ray(model, data, start, rotation[:, 1].copy(), links, 1, -1, hit)
        assert model.geom(hit[0]).name == "gripper_visual", side
        assert distance == pytest.approx(0.002, abs=0.001), side
        # ...and its top is level with the camera board.
        board = data.geom_xpos[model.geom("wrist_camera_board").id]
        top = in_gripper[:, 1].min()
        assert top < ((board - origin) @ rotation)[1] < in_gripper[:, 1].max(), side


def test_each_camera_draws_its_own_photographs(env: YamStationEnv) -> None:
    model = env.model
    group = {model.geom(i).name: int(model.geom_group[i]) for i in range(model.ngeom)}
    assert group["overhead_view_photo"] in scene.CAMERA_GROUPS["overhead"]
    assert group["overhead_view_photo"] not in scene.CAMERA_GROUPS["right_wrist"] + scene.VIEWER_GROUPS
    for name in ("bench_photo", "back_photo", "table", "floor", "partition_beam", "partition_pane"):
        assert group[name] in scene.CAMERA_GROUPS["right_wrist"] and group[name] in scene.VIEWER_GROUPS
        assert group[name] not in scene.CAMERA_GROUPS["overhead"]
    # Nothing that collides is drawn, and the wrist camera never draws its own bracket.
    assert (
        scene.GROUP_COLLISION
        not in scene.VIEWER_GROUPS + scene.CAMERA_GROUPS["overhead"] + scene.CAMERA_GROUPS["right_wrist"]
    )
    assert scene.GROUP_NOT_WRIST not in scene.CAMERA_GROUPS["right_wrist"]


# ---- dynamics ------------------------------------------------------------------------------------------


def test_observation_and_action_format(env: YamStationEnv) -> None:
    observation = env.reset(REACHING)
    assert observation[STATE_KEY].shape == (7,) and observation[STATE_KEY].dtype == np.float32
    assert np.allclose(observation[STATE_KEY], REACHING, atol=1e-6)


def test_arm_holds_a_pose_against_gravity(env: YamStationEnv) -> None:
    env.reset(REACHING)
    for _ in range(60):
        env.advance(REACHING)
    assert np.abs(env.joint_state()[:6] - REACHING[:6]).max() < 0.03
    assert np.abs(env.data.qvel).max() < 0.02


def test_arm_follows_a_command_and_the_gripper_closes(env: YamStationEnv) -> None:
    env.reset(REACHING)
    target = REACHING + np.array([0.3, -0.2, 0.2, 0.2, -0.3, 0.4, -1.0])
    for _ in range(75):
        env.advance(target)
    state = env.joint_state()
    assert np.abs(state[:6] - target[:6]).max() < 0.04
    assert state[6] < 0.03


def test_commands_beyond_the_joint_limits_are_clipped_as_on_the_real_arm(env: YamStationEnv) -> None:
    env.reset(REACHING)
    wild = REACHING.copy()
    wild[0] = 50.0
    env.advance(wild)
    upper = env.model.joint("joint1").range[1] + COMMAND_LIMIT_BUFFER
    assert env.data.ctrl[env.model.actuator("motor1").id] == pytest.approx(upper)


def test_the_table_stops_the_gripper(env: YamStationEnv) -> None:
    """Commanded down through the table top, the fingers stay on it."""
    env.reset(REACHING)
    down = np.array([0.0, 2.3, 1.3, -0.9, 0.0, 0.0, 1.0])  # unobstructed, this puts the fingers 7 cm into the table
    for _ in range(90):
        env.advance(down)
    tips = [env.data.body(name).xpos[2] for name in ("tip_left", "tip_right")]
    lowest = min(
        env.data.geom_xpos[i][2] - env.model.geom_rbound[i]
        for i in range(env.model.ngeom)
        if env.model.geom(i).name in robot_visuals.FINGER_COLLIDERS
    )
    assert min(tips) > room.TABLE_Z - 0.01
    assert lowest > room.TABLE_Z - 0.06  # bounding spheres are generous; the bodies themselves are checked above
    assert env.data.ncon > 0


def test_replaying_recorded_commands_tracks_the_real_arm(env: YamStationEnv, episodes: list) -> None:
    from i2rt.simulation.replay import replay_actions

    episode = episodes[len(episodes) // 2]
    error = replay_actions(env, episode).states - episode.state
    assert np.degrees(np.sqrt((error[:, :6] ** 2).mean(axis=0))).max() < 1.5


# ---- rendering -----------------------------------------------------------------------------------------


def test_camera_frames_have_the_recorded_format(camera_env: YamStationEnv) -> None:
    camera_env.reset(REACHING, images=False)
    observation = camera_env.step(REACHING)
    for camera in ("overhead", "right_wrist"):
        frame = observation[IMAGE_KEY.format(camera)]
        assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8
        assert 20 < frame.mean() < 235 and frame.std() > 10  # a picture, not a blank


def test_overhead_camera_sees_the_arm_where_it_is(camera_env: YamStationEnv) -> None:
    """The arm's rendered outline moves with the arm, and lands where the camera model says it should."""
    camera_env.reset(WORKING, images=False)
    renderer = camera_env.renderer("overhead")
    seg = renderer.render_segmentation(camera_env.data)
    tips = np.isin(camera_env.model.geom_bodyid, [camera_env.model.body(n).id for n in ("tip_left", "tip_right")])
    shown = (seg >= 0) & tips[np.clip(seg, 0, len(tips) - 1)]
    assert shown.sum() > 100
    centre = 0.5 * (camera_env.data.body("tip_left").xpos + camera_env.data.body("tip_right").xpos)
    expected = renderer.camera.project(centre[None], np.zeros(3), np.eye(3))[0, :2]
    rows, cols = np.nonzero(shown)
    assert np.hypot(cols.mean() - expected[0], rows.mean() - expected[1]) < 40


def test_wrist_camera_sees_its_fingers_but_not_its_bracket(camera_env: YamStationEnv) -> None:
    camera_env.reset(REACHING, images=False)
    seg = camera_env.renderer("right_wrist").render_segmentation(camera_env.data)
    model = camera_env.model
    seen = {model.geom(int(i)).name for i in np.unique(seg[seg >= 0])}
    groups = {int(model.geom_group[int(i)]) for i in np.unique(seg[seg >= 0])}
    assert scene.GROUP_NOT_WRIST not in groups and scene.GROUP_OVERHEAD_ONLY not in groups
    bodies = {model.body(int(model.geom_bodyid[int(i)])).name for i in np.unique(seg[seg >= 0])}
    assert {"tip_left", "tip_right"} <= bodies
    assert "table" in seen
    # The fingers reach up from the bottom of the frame, one on each side.
    tips = np.isin(
        seg, [i for i in range(model.ngeom) if model.body(int(model.geom_bodyid[i])).name.startswith("tip_")]
    )
    assert tips[300:].sum() > 5 * max(tips[:150].sum(), 1)
    assert tips[:, :320].any() and tips[:, 320:].any()


def test_rendered_frames_resemble_the_recorded_ones(camera_env: YamStationEnv, episodes: list) -> None:
    """Posed as in a recorded frame, each camera's render is close to that frame where the scene is simulated."""
    episode = episodes[len(episodes) // 3]
    for camera, limit in (("overhead", 14.0), ("right_wrist", 30.0)):
        errors = []
        for frame in (0, len(episode) // 2):
            camera_env.reset(episode.state[frame], images=False)
            sim = camera_env.render(camera, noise=False).astype(np.float32)
            real = cv2.cvtColor(episode.image(camera, frame), cv2.COLOR_BGR2RGB)
            errors.append(np.abs(sim - real).mean(axis=2)[~not_simulated(real)].mean())
        assert np.mean(errors) < limit, f"{camera}: mean abs error {np.mean(errors):.1f} grey levels"


def test_appearance_randomisation_changes_the_view_and_can_be_undone(camera_env: YamStationEnv) -> None:
    camera_env.reset(REACHING, images=False)
    before = camera_env.render("overhead", noise=False).astype(np.float32)
    camera_env.randomize_appearance(np.random.default_rng(3))
    changed = camera_env.render("overhead", noise=False).astype(np.float32)
    camera_env.randomize_appearance(None)
    restored = camera_env.render("overhead", noise=False).astype(np.float32)
    assert np.abs(changed - before).mean() > 0.5
    assert np.abs(restored - before).mean() < 0.05


def test_wrist_camera_table_has_a_sheen_that_moves_with_the_view(camera_env: YamStationEnv) -> None:
    """The measured sheen is applied to the wrist camera's table only, and depends on where the camera is."""
    wrist, overhead = camera_env.renderer("right_wrist"), camera_env.renderer("overhead")
    assert overhead.sheen is None and wrist.sheen is not None
    assert wrist.sheen.map.shape[2] == 3 and np.isfinite(wrist.sheen.map).all()
    model = camera_env.model
    table = model.geom("table").id
    looks = []
    for pose in (WORKING, WORKING + np.array([0.5, -0.3, 0.0, 0.3, 0.0, 0.0, 0.0])):
        camera_env.reset(pose, images=False)
        with_sheen = wrist.render(camera_env.data, effects=False).astype(np.float32)
        sheen, wrist.sheen = wrist.sheen, None
        plain = wrist.render(camera_env.data, effects=False).astype(np.float32)
        wrist.sheen = sheen
        on_table = wrist.render_segmentation(camera_env.data) == table
        assert on_table.mean() > 0.2
        assert np.abs(with_sheen - plain)[~on_table].mean() < 0.5  # nothing but the table is touched
        looks.append((with_sheen - plain)[on_table].mean())
    assert abs(looks[0] - looks[1]) > 0.5  # a different part of the ceiling is mirrored


def test_viewer_recording_is_an_episode_the_dataset_loader_reads(camera_env: YamStationEnv, tmp_path: Path) -> None:
    from i2rt.simulation import view

    camera_env.reset(WORKING, images=False)
    recording = view._Recording(tmp_path, camera_env)
    for _ in range(3):
        recording.add(camera_env.step(WORKING), WORKING, camera_env.data.time)
    recording.finish()
    (episode,) = load_episodes(tmp_path)
    assert len(episode) == 3 and episode.state.shape == (3, 7) and episode.action.shape == (3, 7)
    assert np.all(np.diff(episode.timestamp) > 0)
    for camera in ("overhead", "right_wrist"):
        assert episode.image(camera, 2).shape == (480, 640, 3)
    assert view._Recording(tmp_path, camera_env).folder.name == "episode_0001"


def test_a_policy_drives_the_arm_under_the_speed_limit(camera_env: YamStationEnv, tmp_path: Path) -> None:
    """``run_policy.rollout``: the policy is shown what ``step`` returns, and its targets reach the arm speed-limited."""
    pytest.importorskip("av", reason="writing the rollout's video needs PyAV")
    goal = WORKING.copy()
    goal[0] += 0.5
    goal[6] = 0.3
    seen = []

    def policy(observation: dict) -> np.ndarray:
        seen.append(sorted(observation))
        return goal

    video = tmp_path / "rollout.mp4"
    states = rollout(camera_env, policy, WORKING, max_steps=45, max_joint_speed=0.5, video=video)
    assert states.shape == (46, 7)
    assert seen == [sorted([STATE_KEY, IMAGE_KEY.format("overhead"), IMAGE_KEY.format("right_wrist")])] * 45
    # Half a radian at 0.5 rad/s takes a second, whatever the policy asks for: half-way after half of it.
    assert 0.15 < states[15, 0] - WORKING[0] < 0.30
    assert abs(states[-1, 0] - goal[0]) < 0.03
    assert abs(states[-1, 6] - goal[6]) < 0.05
    assert video.stat().st_size > 10_000


def test_drawing_a_camera_frame_leaves_the_model_s_paints_alone(camera_env: YamStationEnv, env: YamStationEnv) -> None:
    """Each camera draws with paints of its own, and the viewer shares the model: its colours must not follow them."""
    camera_env.reset(WORKING, images=False)
    first = camera_env.render("overhead", noise=False)
    camera_env.render("right_wrist", noise=False)
    assert np.array_equal(first, camera_env.render("overhead", noise=False))
    assert len(camera_env.renderer("right_wrist")._material_ids), "the wrist camera has paints of its own"
    untouched = env.model  # no camera ever drew from this one
    for field in ("mat_rgba", "mat_specular", "mat_shininess"):
        assert np.array_equal(getattr(camera_env.model, field), getattr(untouched, field)), field


def test_viewer_redraws_one_feed_at_a_time(camera_env: YamStationEnv, tmp_path: Path) -> None:
    """A camera frame takes longer than a control period, so the viewer never draws two in one go -- except for a snapshot."""
    from i2rt.simulation import view

    class Window:
        """What the feeds need of MuJoCo's viewer."""

        viewport = mujoco.MjrRect(0, 0, 1200, 800)
        shown: list = []

        def set_images(self, images: list) -> None:
            self.shown = images

        def clear_images(self) -> None:
            self.shown = []

    rendered = []
    render = camera_env.render
    camera_env.render = lambda camera, noise=True: (rendered.append(camera), render(camera, noise))[1]
    try:
        feeds = view._Feeds(camera_env, view.Args(snapshots=tmp_path))
        window = Window()
        camera_env.reset(WORKING, images=False)
        feeds.update(window)  # nothing to show yet: both
        feeds.update(window)
        feeds.update(window)
        assert rendered == ["overhead", "right_wrist", "overhead", "right_wrist"]
        assert [picture.shape for _, picture in window.shown] == [(300, 400, 3)] * 2
        feeds.on_key(view.KEY_SNAPSHOT)
        feeds.update(window)  # a snapshot is both cameras at one instant
        assert rendered[4:] == ["overhead", "right_wrist"]
        assert sorted(path.name for path in tmp_path.iterdir()) == ["0000_overhead.png", "0000_right_wrist.png"]
        feeds.on_key(view.KEY_FEEDS)
        feeds.update(window)
        assert window.shown == [] and len(rendered) == 6  # hidden: nothing drawn, nothing rendered
    finally:
        del camera_env.render


def test_viewer_options_parse() -> None:
    import tyro

    from i2rt.simulation import view

    args = tyro.cli(view.Args, args=["--episode", "12", "--feed-width", "320"])
    assert args.episode == 12 and args.feed_width == 320 and args.feeds


# ---- the gripper's drive, on the bench its calibration uses: the arm's own gripper over a loose block ----


def _bench(width: float, dynamics: dict | None = None) -> tuple[mujoco.MjModel, mujoco.MjData, gripper.GripperControl]:
    model, control = gripper_bench.bench()
    control.dynamics.update(
        dynamics or {key: value for key, value in scene.dynamics_parameters().items() if key != "notes"}
    )
    control.set_dynamics()
    block = model.geom("block").id
    model.geom_size[block, 0] = model.geom_aabb[block, 3] = width / 2.0
    data = mujoco.MjData(model)
    control.reset(data, 0.6)
    mujoco.mj_forward(model, data)
    return model, data, control


def _close(
    model: mujoco.MjModel, data: mujoco.MjData, control: gripper.GripperControl, command: float, seconds: float
) -> None:
    for tick in range(round(seconds / model.opt.timestep)):
        control.step(data, command, tick % gripper.CONTROL_SUBSTEPS == 0)
        mujoco.mj_step(model, data)


def _pad_forces(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, set[str]]:
    """Newtons each finger presses on the block with, and which of the fingers' shapes touch it."""
    block, forces, touching = model.geom("block").id, np.zeros(2), set()
    for i in range(data.ncon):
        contact = data.contact[i]
        if block not in (contact.geom1, contact.geom2):
            continue
        name = model.geom(contact.geom2 if contact.geom1 == block else contact.geom1).name
        wrench = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, wrench)
        forces[0 if "left" in name else 1] += wrench[0]
        touching.add("lining" if name in robot_visuals.PAD_LININGS else name)
    return forces, touching


def test_the_pads_meet_what_they_hold_on_their_lining_and_press_as_softly_as_it_is() -> None:
    width = 0.0312
    params = {key: value for key, value in scene.dynamics_parameters().items() if key != "notes"}
    model, data, control = _bench(width)
    jaws = 2.0 * (FINGER_TRAVEL - FINGER_CLOSED)  # m between the printed faces per unit of reading
    touch = (width + 2.0 * params["pad_lining"]) / jaws
    _close(model, data, control, touch + 0.004, 1.5)
    assert _pad_forces(model, data)[0].max() < 0.2, "the pads press before their lining reaches the block"
    # A little past touching: the lining alone, each pad's five pieces sharing its stiffness.
    pressed = 0.25 * params["pad_lining"]
    _close(model, data, control, touch - 2.0 * pressed / jaws, 2.0)
    forces, touching = _pad_forces(model, data)
    assert touching == {"lining"}, f"the printed finger touches before its lining is pressed flush: {touching}"
    fingers = data.qpos[[model.joint(name).qposadr[0] for name in FINGER_JOINTS]]
    depth = params["pad_lining"] - (fingers - FINGER_CLOSED - width / 2.0)  # how far each lining is pressed in
    assert forces == pytest.approx(forces[::-1], rel=0.05), "the two pads press alike"
    # MuJoCo stiffens a contact as it is pressed in; this shallow it is still within a third of the lining's own.
    assert forces == pytest.approx(params["pad_stiffness"] * depth, rel=0.35)
    assert control.squeeze(data) == pytest.approx(forces.mean() / control.drive.force_per_torque, rel=0.1)


def test_closed_hard_the_limiter_takes_over_and_the_drive_s_friction_keeps_the_squeeze() -> None:
    width = 0.0312
    params = {key: value for key, value in scene.dynamics_parameters().items() if key != "notes"}
    model, data, control = _bench(width)
    _close(model, data, control, 0.05, 2.5)
    assert control.limiting, "the motor pushed on a rigid block and the limiter did not take the command over"
    # The limiter leaves the motor holding its set torque; the squeeze is that and what friction keeps of the push.
    held = control.squeeze(data)
    free, bound = params["gripper_friction"], params["gripper_load_friction"]
    torque = abs(float(data.actuator_force[model.actuator("gripper_motor").id]))
    assert 0.6 < torque < 1.6, "the limiter's set torque is about a newton metre"
    assert held == pytest.approx((torque + free) / (1.0 - bound), rel=0.15)
    forces, _ = _pad_forces(model, data)
    assert forces == pytest.approx(held * control.drive.force_per_torque, rel=0.1)
    # The reading stands where the recordings' holds do: the block's width less the give of lining and drive.
    jaws = 2.0 * (FINGER_TRAVEL - FINGER_CLOSED)
    assert 0.31 < control.opening(data) < (width + 2.0 * params["pad_lining"]) / jaws
    # Told to open, it lets go at once.
    _close(model, data, control, 0.6, 1.0)
    assert control.opening(data) == pytest.approx(0.6, abs=0.01) and _pad_forces(model, data)[0].max() == 0.0
