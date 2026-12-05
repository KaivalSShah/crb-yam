"""Tests for the task layer: that a task plugs into the station, and the station does not know it.

Most use a task made up here -- a puck on the table -- so they hold whatever the folders under
``tasks/`` come to contain. The last ones run over every task folder there is, and are what a new
task has to pass before it has a test of its own.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

pytest.importorskip("cv2", reason="i2rt.simulation needs opencv-python (uv pip install opencv-python-headless)")

from i2rt.simulation import room, scene
from i2rt.simulation.dataset import SIM_ROOT
from i2rt.simulation.env import EnvConfig, YamStationEnv
from i2rt.simulation.task import (
    TASKS_ROOT,
    Task,
    add_collider,
    add_material,
    add_object,
    add_visual,
    available_tasks,
    load_task,
    pose,
    set_pose,
)

LOW = np.array([0.0, 1.75, 1.15, -0.60, 0.0, 0.0, 0.3])  # the fingers a hand's width above the table, nearly closed
PUCK_HEIGHT = 0.08
_CYLINDER = mujoco.mjtGeom.mjGEOM_CYLINDER


class Puck(Task):
    """A puck stood somewhere on the table; done once it is past a line."""

    name = "puck"
    instruction = "push the puck away"
    start = np.array([0.1, 0.5, 0.3, 0.2, 0.0, 0.0, 0.8])
    line = 0.60

    def __init__(self) -> None:
        super().__init__()
        self.episode = None

    def build(self, spec: mujoco.MjSpec) -> None:
        add_material(spec, "puck_paint", (0.9, 0.1, 0.1))
        puck = add_object(spec, "puck", pos=(0.45, 0.25, room.TABLE_Z + PUCK_HEIGHT / 2))
        shape = dict(type=_CYLINDER, size=[0.02, PUCK_HEIGHT / 2, 0.0])
        add_collider(puck, "puck_body", 0.05, **shape)
        add_visual(puck, "puck_visual", "puck_paint", **shape)

    def paints(self) -> dict[str, dict[str, dict]]:
        return {"overhead": {"puck_paint": {"rgba": [0.1, 0.1, 0.9, 1.0]}}}  # that camera records it blue

    def reset(
        self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator, episode: object = None
    ) -> np.ndarray:
        self.episode = episode
        x, y = 0.45 + rng.uniform(-0.03, 0.03), 0.25 + rng.uniform(-0.03, 0.03)
        set_pose(model, data, "puck", [x, y, room.TABLE_Z + PUCK_HEIGHT / 2], [1.0, 0.0, 0.0, 0.0])
        return self.start

    def progress(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float | bool]:
        return {"x": float(pose(data, "puck")[0][0])}

    def success(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        return bool(pose(data, "puck")[0][0] > self.line)


@pytest.fixture(scope="module")
def empty() -> YamStationEnv:
    return YamStationEnv(EnvConfig(cameras=()))


@pytest.fixture(scope="module")
def station() -> YamStationEnv:
    return YamStationEnv(EnvConfig(cameras=()), task=Puck())


def _puck(env: YamStationEnv) -> np.ndarray:
    return pose(env.data, "puck")[0]


# ---- the station and a task keep apart ----------------------------------------------------------------


def test_the_station_imports_no_task() -> None:
    code = (
        "import sys\n"
        "import i2rt.simulation.env, i2rt.simulation.view, i2rt.simulation.replay, i2rt.simulation.run_policy\n"
        "print([name for name in sys.modules if name.startswith('i2rt.simulation.tasks.')])\n"
    )
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert loaded.strip().splitlines()[-1] == "[]", f"the station's own modules pull in a task: {loaded}"
    imports = re.compile(r"^\s*(from|import)\s+i2rt\.simulation\.tasks\b", re.MULTILINE)
    for path in SIM_ROOT.rglob("*.py"):
        if TASKS_ROOT not in path.parents and "tests" not in path.parts:
            assert not imports.search(path.read_text()), f"{path.relative_to(SIM_ROOT)} imports a task"


def test_tasks_do_not_lean_on_each_other() -> None:
    names = available_tasks()
    for name in names:
        for path in (TASKS_ROOT / name).rglob("*.py"):
            text = path.read_text()
            for other in names:
                assert other == name or f"simulation.tasks.{other}" not in text, f"{name} imports from task {other}"


def test_a_task_adds_its_objects_and_leaves_the_station_as_it_was(
    empty: YamStationEnv, station: YamStationEnv
) -> None:
    before, after = empty.model, station.model
    assert after.nbody == before.nbody + 1 and after.body("puck").id > 0
    assert after.nu == before.nu, "a task's objects are not driven"
    assert after.njnt == before.njnt + 1
    for i in range(1, before.nbody):
        name = before.body(i).name
        ours, theirs = before.body(i), after.body(name)
        assert np.allclose(ours.mass, theirs.mass) and np.allclose(ours.pos, theirs.pos), f"{name} changed"
        assert np.allclose(ours.inertia, theirs.inertia) and np.allclose(ours.quat, theirs.quat), f"{name} changed"
    for i in range(before.ngeom):
        name = before.geom(i).name
        if name:
            ours, theirs = before.geom(i), after.geom(name)
            assert np.allclose(ours.size, theirs.size) and np.allclose(ours.friction, theirs.friction), (
                f"{name} changed"
            )
            assert ours.contype == theirs.contype and ours.conaffinity == theirs.conaffinity, f"{name} changed"
    for name in ("overhead", "right_wrist"):
        assert np.allclose(before.camera(name).pos, after.camera(name).pos)
    for joint in (*scene.ARM_JOINTS, *scene.FINGER_JOINTS):
        ours, theirs = before.joint(joint), after.joint(joint)
        assert np.allclose(ours.range, theirs.range) and np.allclose(ours.damping, theirs.damping)


def test_the_arm_moves_the_same_with_a_task_on_the_table(empty: YamStationEnv, station: YamStationEnv) -> None:
    start = np.array([0.2, 0.9, 0.8, -0.3, 0.1, 0.0, 1.0])
    goal = start + [0.3, -0.2, 0.2, 0.3, -0.2, 0.4, -0.6]
    trails = []
    for env in (empty, station):
        env.reset(start, images=False)
        trail = []
        for _ in range(45):
            env.advance(goal)
            trail.append(env.joint_state())
        trails.append(np.array(trail))
    assert np.abs(trails[0] - trails[1]).max() < 1e-5


def test_a_task_s_object_is_solid_to_the_table_and_the_arm(station: YamStationEnv) -> None:
    env = station
    env.reset(LOW, images=False)
    gripper = env.data.body("gripper")
    tip = gripper.xpos + gripper.xmat.reshape(3, 3)[:, 2] * 0.14
    assert tip[2] < room.TABLE_Z + PUCK_HEIGHT, "the pose no longer brings the fingers down to the puck"
    stood = np.array([tip[0], tip[1] + 0.06, room.TABLE_Z + PUCK_HEIGHT / 2])
    set_pose(env.model, env.data, "puck", stood, [1.0, 0.0, 0.0, 0.0])
    for _ in range(15):
        env.advance(LOW)
    assert np.abs(_puck(env) - stood).max() < 0.002, "the puck does not stand still on the table"
    sweep = LOW + [0.35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # the fingers swing sideways through where it stands
    for step in range(60):
        env.advance(LOW + (sweep - LOW) * min(1.0, (step + 1) / 40))
    assert _puck(env)[1] - stood[1] > 0.03, "the fingers went through the puck"
    assert abs(_puck(env)[2] - stood[2]) < 0.01 or _puck(env)[2] < stood[2], "the puck left the table"


# ---- an episode --------------------------------------------------------------------------------------


def test_reset_lays_the_task_out_and_starts_the_arm_where_the_task_says(station: YamStationEnv) -> None:
    env = station
    env.reset(images=False)
    first = _puck(env).copy()
    assert np.allclose(env.joint_state(), Puck.start, atol=1e-6)
    env.reset(images=False)
    assert np.abs(_puck(env) - first).max() > 1e-4, "every reset lays out the same"
    assert np.abs(env.data.qvel).max() == 0.0
    elsewhere = np.array([0.3, 0.8, 0.5, 0.0, 0.1, 0.2, 0.4])
    env.reset(elsewhere, images=False)
    assert np.allclose(env.joint_state(), elsewhere, atol=1e-6), "an arm pose given to reset is the one used"


def test_a_seeded_environment_repeats() -> None:
    layouts = []
    for seed in (7, 7, 8):
        env = YamStationEnv(EnvConfig(cameras=(), seed=seed), task=Puck())
        drawn = []
        for _ in range(3):
            env.reset(images=False)
            drawn.append(_puck(env).copy())
        layouts.append(drawn)
    assert np.allclose(layouts[0], layouts[1])
    assert not np.allclose(layouts[0], layouts[2])


def test_reset_hands_the_task_the_recorded_episode(station: YamStationEnv) -> None:
    episode = SimpleNamespace(name="episode_0003", state=np.tile(Puck.start, (4, 1)))
    station.reset(images=False, episode=episode)
    assert station.task.episode is episode
    station.reset(images=False)
    assert station.task.episode is None


def test_a_task_without_a_layout_of_its_own_starts_as_the_episode_did(empty: YamStationEnv) -> None:
    episode = SimpleNamespace(name="episode_0003", state=np.array([[0.2, 0.7, 0.4, 0.1, 0.0, 0.1, 0.6]] * 3))
    assert np.allclose(Task().reset(empty.model, empty.data, empty.rng, episode), episode.state[0])
    assert Task().reset(empty.model, empty.data, empty.rng) is None
    empty.reset(images=False, episode=episode)
    assert np.allclose(empty.joint_state(), episode.state[0], atol=1e-6)


# ---- the outcome --------------------------------------------------------------------------------------


def test_success_and_progress_are_the_task_s(empty: YamStationEnv, station: YamStationEnv) -> None:
    assert empty.success() is False and empty.progress() == {}
    env = station
    env.reset(images=False)
    assert env.success() is False
    assert env.progress()["x"] == pytest.approx(_puck(env)[0])
    set_pose(
        env.model, env.data, "puck", [Puck.line + 0.05, 0.2, room.TABLE_Z + PUCK_HEIGHT / 2], [1.0, 0.0, 0.0, 0.0]
    )
    mujoco.mj_forward(env.model, env.data)
    assert env.success() is True
    env.reset(images=False)
    assert env.success() is False


# ---- what the cameras record of it -------------------------------------------------------------------


def test_each_camera_records_a_task_s_paint_its_own_way() -> None:
    env = YamStationEnv(EnvConfig(cameras=("overhead",)), task=Puck())
    try:
        env.render("overhead")
    except Exception as error:  # no display / GL backend on this machine
        pytest.skip(f"no OpenGL context for offscreen rendering: {error}")
    env.reset(images=False)
    top = _puck(env) + [0.0, 0.0, PUCK_HEIGHT / 2]
    u, v = scene.load_cameras()["overhead"].project(top[None])[0][:2].round().astype(int)
    red, green, blue = env.render("overhead", noise=False)[v - 1 : v + 2, u - 1 : u + 2].reshape(-1, 3).mean(axis=0)
    assert blue > red + 40 and blue > green + 40, "the overhead camera does not draw the puck in its own paint"
    material = env.model.material("puck_paint")
    assert np.allclose(material.rgba, [0.9, 0.1, 0.1, 1.0]), "a camera's paint was left behind in the model"
    env.close()


# ---- finding tasks -----------------------------------------------------------------------------------


def test_a_task_is_found_by_its_folder_name() -> None:
    assert load_task(None) is None
    puck = Puck()
    assert load_task(puck) is puck
    names = available_tasks()
    assert names, "there is no task folder under tasks/"
    assert load_task(names[0]).name == names[0]
    with pytest.raises(SystemExit, match=names[0]):  # the refusal lists the tasks there are
        load_task("no_such_task")


def test_a_task_may_live_outside_the_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / "elsewhere" / "sweep"
    package.mkdir(parents=True)
    (tmp_path / "elsewhere" / "__init__.py").write_text("")
    (package / "__init__.py").write_text(
        "from i2rt.simulation.task import Task\n\n\nclass Sweep(Task):\n    name = 'sweep'\n\n\nTASK = Sweep\n"
    )
    (tmp_path / "elsewhere" / "empty").mkdir()
    (tmp_path / "elsewhere" / "empty" / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert load_task("elsewhere.sweep").name == "sweep"
    with pytest.raises(SystemExit, match="TASK"):
        load_task("elsewhere.empty")


# ---- every task folder -------------------------------------------------------------------------------


@pytest.mark.parametrize("name", available_tasks())
def test_every_task_folder_says_what_it_is(name: str) -> None:
    task = load_task(name)
    assert task.name == name, "a task is called what its folder is"
    assert task.instruction.strip(), "a task says what the operator was told"
    assert (TASKS_ROOT / name / "README.md").is_file(), "a task folder explains itself"


@pytest.mark.parametrize("name", available_tasks())
def test_every_task_builds_resets_and_reports(name: str) -> None:
    env = YamStationEnv(EnvConfig(cameras=(), seed=3), task=name)
    twin = YamStationEnv(EnvConfig(cameras=(), seed=3), task=name)
    assert env.model.nu == 7, "a task's objects are not driven: the arm's six motors and the gripper's one"
    for _ in range(2):
        env.reset(images=False)
        twin.reset(images=False)
        assert np.allclose(env.data.qpos, twin.data.qpos), "the same seed does not lay out the same"
    hold = env.joint_state().astype(float)
    for _ in range(30):
        env.advance(hold)
    assert np.abs(env.data.qvel).max() < 0.05, "a second after a reset something is still moving"
    assert isinstance(env.success(), bool) and not env.success(), "the task is done before anything was done"
    assert isinstance(env.progress(), dict)
    if env.task.dataset is not None and Path(env.task.dataset).is_dir():
        episode = env.task.episodes()[0]
        env.reset(images=False, episode=episode)
        assert np.allclose(env.joint_state(), episode.state[0], atol=1e-5), "an episode starts from its own first pose"
