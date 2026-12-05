"""Tests for the plug-outlet task: its objects, its layouts, what counts as done, and the demonstrations replayed.

The ones that replay recorded commands or compare with recorded frames need the dataset and skip
without it; the ones that draw need an OpenGL context. The rest run anywhere.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

pytest.importorskip("cv2", reason="i2rt.simulation needs opencv-python (uv pip install opencv-python-headless)")

from i2rt.simulation import room, scene
from i2rt.simulation.dataset import FINGER_JOINTS
from i2rt.simulation.env import EnvConfig, YamStationEnv
from i2rt.simulation.run_policy import rollout
from i2rt.simulation.task import pose, set_pose
from i2rt.simulation.tasks.plug_outlet import TASK, objects
from i2rt.simulation.tasks.plug_outlet.task import SEATED_OFFSET, PlugOutlet

# Demonstrations whose recorded commands, replayed blind, seat the plug here (most do not: see the README).
SEATING_REPLAYS = ("episode_0030", "episode_0061", "episode_0067", "episode_0116", "episode_0146")
HOLDING = 0.45  # the gripper reads less than this once it has closed on the plug


@pytest.fixture(scope="module")
def env() -> YamStationEnv:
    return YamStationEnv(EnvConfig(cameras=()), task="plug_outlet")


@pytest.fixture(scope="module")
def episodes(env: YamStationEnv) -> dict:
    if not env.task.dataset.is_dir():
        pytest.skip(f"the recorded demonstrations are not at {env.task.dataset}")
    return {episode.name: episode for episode in env.task.episodes()}


def _settle(env: YamStationEnv, seconds: float = 1.5) -> None:
    hold = env.joint_state().astype(float)
    for _ in range(round(seconds * env.config.control_hz)):
        env.advance(hold)


def _put_in_socket(
    env: YamStationEnv, short: float = 0.0, tilt: float = 0.0, aside: tuple[float, float] = (0.0, 0.0)
) -> None:
    """Stand the plug over the socket: its blades ``short`` of fully in, tipped by ``tilt`` in the fingers' plane, ``aside`` of the slots."""
    socket = env.data.site("socket")
    axes = socket.xmat.reshape(3, 3)
    c, s = np.cos(tilt), np.sin(tilt)
    rotation = axes @ np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    tips = socket.xpos + axes @ np.array([aside[0], aside[1], objects.BLADE_LENGTH - short])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.flatten())
    set_pose(env.model, env.data, "plug", tips - rotation[:, 2] * objects.BLADE_LENGTH, quat)
    mujoco.mj_forward(env.model, env.data)


def _replay(env: YamStationEnv, episode: object, until: int | None = None) -> None:
    env.reset(images=False, episode=episode)
    for k in range(1, until or len(episode)):
        env.advance(episode.action[k], duration=float(episode.timestamp[k] - episode.timestamp[k - 1]))


# ---- what was measured --------------------------------------------------------------------------------


def test_the_measurements_are_complete_and_of_a_plausible_size() -> None:
    measured = objects.measured()
    outlet, box, plug = measured["outlet"], measured["box"], measured["plug"]
    assert all(0.03 < v < 0.12 for v in outlet["size"]), "the outlet block is a few centimetres each way"
    assert all(0.05 < v < 0.25 for v in box["size"])
    width, depth, pink = plug["body"]
    assert 0.025 < width < 0.045 and 0.02 < depth < 0.04 and 0.025 < pink < 0.05 and 0.0 < plug["cap"] < 0.015
    assert width - 0.004 < plug["grip"] <= width, "the fingers give a millimetre or two around the plug, not more"
    assert width > objects.BLADE_SPACING + objects.BLADE_THICKNESS, "both blades stand on the plug's face"
    face = outlet["face"]
    off = np.abs(np.array(outlet["socket"]["centre"]) - face["centre"])
    assert (off < np.array(face["size"]) / 2).all(), "the socket is in the outlet's green face"
    for reach, limits in zip(outlet["centre"], (room.TABLE_X, room.TABLE_Y), strict=True):
        assert limits[0] < reach < limits[1], "the outlet stands on the table"


def test_a_number_measured_by_hand_wins_over_the_footage_s(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results = tmp_path / "calibration" / "results"
    results.mkdir(parents=True)
    for name in ("objects.json", "layouts.json"):
        (results / name).write_text((objects.RESULTS / name).read_text())
    monkeypatch.setattr(objects, "RESULTS", results)
    before = objects.measured()
    assert before == json.loads((results / "objects.json").read_text()), "nothing by hand or by the arm: the footage's"
    by_hand = {"plug": {"body": [0.034, 0.031, 0.037], "mass": 0.055}, "box": {"mass": 0.120}}
    (tmp_path / "calibration" / "by_hand.json").write_text(json.dumps(by_hand))
    measured = objects.measured()
    assert measured["plug"]["body"] == [0.034, 0.031, 0.037]
    assert measured["plug"]["cap"] == before["plug"]["cap"] and measured["outlet"] == before["outlet"], (
        "the rest stays"
    )
    env = YamStationEnv(EnvConfig(cameras=()), task=PlugOutlet())
    assert env.model.body("plug").mass[0] == pytest.approx(0.055)
    assert env.model.body("box").mass[0] == pytest.approx(0.120)
    assert env.model.geom("plug_body").size[1] == pytest.approx(0.031 / 2)


def test_what_the_arm_finds_moves_the_socket_and_the_two_tops_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = tmp_path / "calibration" / "results"
    results.mkdir(parents=True)
    for name in ("objects.json", "layouts.json"):
        (results / name).write_text((objects.RESULTS / name).read_text())
    monkeypatch.setattr(objects, "RESULTS", results)
    seen = objects.measured()
    (results / "by_the_arm.json").write_text(
        json.dumps({"socket": [-0.003, 0.002], "outlet_top": -0.001, "box_top": 0.002})
    )
    found = objects.measured()
    assert np.allclose(
        np.subtract(found["outlet"]["socket"]["centre"], seen["outlet"]["socket"]["centre"]), [-0.003, 0.002]
    )
    assert found["outlet"]["size"][2] == pytest.approx(seen["outlet"]["size"][2] - 0.001)
    assert found["box"]["size"][2] == pytest.approx(seen["box"]["size"][2] + 0.002)
    assert found["plug"] == seen["plug"] and found["outlet"]["centre"] == seen["outlet"]["centre"]
    assert (
        found["outlet"]["size"][:2] == seen["outlet"]["size"][:2]
        and found["box"]["size"][:2] == seen["box"]["size"][:2]
    )
    assert found["outlet"]["face"] == seen["outlet"]["face"], "the green face stays where the cameras see it"
    env = YamStationEnv(EnvConfig(cameras=()), task=PlugOutlet())
    assert np.allclose(env.data.site("socket").xpos[:2], found["outlet"]["socket"]["centre"])
    assert env.data.site("socket").xpos[2] == pytest.approx(room.TABLE_Z + found["outlet"]["size"][2])


def test_the_plug_starts_where_the_wrist_camera_saw_it_lie_where_it_did() -> None:
    recorded = json.loads((objects.RESULTS / "layouts.json").read_text())
    usable = objects.layouts()
    by_wrist = [name for name in usable if "plug_by_wrist" in recorded[name]]
    assert by_wrist, "no episode's plug was placed by the wrist camera"
    for name in usable:
        assert "plug_by_wrist" not in usable[name]
        assert usable[name]["plug_body"] == recorded[name].get("plug_by_wrist", recorded[name]["plug_body"])
        carried = np.subtract(usable[name]["plug_body"][:2], recorded[name]["plug_body"][:2])
        assert np.allclose(np.subtract(usable[name]["box"][:2], recorded[name]["box"][:2]), carried), (
            "the box moves with the plug that lies on it"
        )
    # The two measurements are of the same plug: a few millimetres apart (the arm's and the cameras' disagreement).
    apart = [np.hypot(*np.subtract(recorded[n]["plug_by_wrist"][:2], recorded[n]["plug_body"][:2])) for n in by_wrist]
    assert np.median(apart) < 0.008


def test_every_layout_stands_the_box_on_the_table_with_the_plug_on_it() -> None:
    layouts = objects.layouts()
    measured = objects.measured()
    box, cap = measured["box"]["size"], measured["plug"]["cap"]
    assert len(layouts) >= 50, "few recorded starts were measured"
    for name, layout in layouts.items():
        x, y, yaw = layout["box"]
        assert room.TABLE_X[0] < x < room.TABLE_X[1] and room.TABLE_Y[0] < y < room.TABLE_Y[1], (
            f"{name}: box off the table"
        )
        px, py, blades = layout["plug_body"]
        middle = np.array([px, py]) + cap / 2 * np.array([np.cos(blades), np.sin(blades)])  # of the whole plug
        along = np.array([np.cos(yaw), np.sin(yaw)])
        inside = (
            abs((middle - [x, y]) @ along) < box[0] / 2 and abs((middle - [x, y]) @ [-along[1], along[0]]) < box[1] / 2
        )
        assert inside, f"{name}: the plug's middle is not over the box"
        assert len(layout["arm"]) == 7 and 0.0 <= layout["arm"][6] <= 1.0


def test_paints_name_the_task_s_own_materials(env: YamStationEnv) -> None:
    paints = env.task.paints()
    assert paints, "run calibration/paints.py: without it both cameras draw the objects in their build colours"
    for camera, materials in paints.items():
        assert camera in ("overhead", "right_wrist")
        for name, paint in materials.items():
            assert env.model.material(name).id >= 0, f"{name} is painted for {camera} but is not a material here"
            assert len(paint["rgba"]) == 4 and all(0.0 <= v <= 1.5 for v in paint["rgba"])


# ---- the scene ---------------------------------------------------------------------------------------


def test_the_scene_holds_the_three_objects(env: YamStationEnv) -> None:
    model = env.model
    assert TASK is PlugOutlet and env.task.name == "plug_outlet"
    assert model.nu == 7, "nothing of the task is driven"
    assert model.njnt == 11, (
        "the arm's six joints, the gripper's motor and two fingers, and the box and the plug loose"
    )
    for loose in ("box", "plug"):
        assert model.jnt_type[model.joint(f"{loose}_joint").id] == mujoco.mjtJoint.mjJNT_FREE
    assert model.body("outlet").jntnum[0] == 0, "the outlet is taped down"
    assert model.body("plug").mass[0] == pytest.approx(env.task.measured["plug"].get("mass", objects.PLUG_MASS))
    assert model.body("box").mass[0] == pytest.approx(env.task.measured["box"].get("mass", objects.BOX_MASS))
    socket = env.data.site("socket")
    assert socket.xpos[2] == pytest.approx(room.TABLE_Z + env.task.measured["outlet"]["size"][2])
    assert socket.xmat.reshape(3, 3)[:, 2] @ [0, 0, -1] == pytest.approx(1.0), (
        "the socket's +Z goes down into the outlet"
    )
    assert abs(socket.xmat.reshape(3, 3)[:, 0] @ [0, 1, 0]) == pytest.approx(1.0), "the slots stand in a row along Y"


def test_every_episode_starts_at_rest_with_the_plug_lying_on_the_box(env: YamStationEnv) -> None:
    top = room.TABLE_Z + env.task.measured["box"]["size"][2]
    for name, layout in env.task.layouts.items():
        env.reset(images=False, episode=type("Recorded", (), {"name": name, "state": np.array([layout["arm"]])})())
        assert env.task.layout_name == name
        plug, axes = pose(env.data, "plug")
        box, _ = pose(env.data, "box")
        assert abs(axes[2, 2]) < 1e-6, "the blades are level"
        assert axes[2, 1] == pytest.approx(1.0), "it lies on a long face"
        middle = plug - axes[:, 2] * objects.plug_length(env.task.measured["plug"]) / 2
        assert middle[2] == pytest.approx(top + env.task.measured["plug"]["body"][1] / 2, abs=1e-6)
        _settle(env, 1.0)
        moved = max(np.abs(pose(env.data, "plug")[0] - plug).max(), np.abs(pose(env.data, "box")[0] - box).max())
        assert moved < 0.0005, f"{env.task.layout_name}: something slid or fell in the first second"
        progress = env.progress()
        assert not env.success() and not progress["held"] and not progress["off_the_box"] and progress["released"]


def test_an_episode_starts_as_the_recorded_one_did(env: YamStationEnv) -> None:
    name, layout = list(env.task.layouts.items())[10]
    episode = type("Recorded", (), {"name": name, "state": np.array([layout["arm"]] * 2)})()
    env.reset(images=False, episode=episode)
    assert env.task.layout_name == name
    assert np.allclose(env.joint_state(), layout["arm"], atol=1e-5)
    assert np.allclose(pose(env.data, "box")[0][:2], layout["box"][:2], atol=1e-6)
    plug, axes = pose(env.data, "plug")
    blades = np.arctan2(axes[1, 2], axes[0, 2])
    assert np.cos(blades - layout["plug_body"][2]) == pytest.approx(1.0, abs=1e-6), "the blades point where they did"
    middle = plug - axes[:, 2] * (env.task.measured["plug"]["cap"] + env.task.measured["plug"]["body"][2] / 2)
    assert np.allclose(middle[:2], layout["plug_body"][:2], atol=1e-6)


def test_a_drawn_layout_starts_the_arm_where_its_episode_did() -> None:
    env = YamStationEnv(EnvConfig(cameras=(), seed=5), task="plug_outlet")
    seen = set()
    for _ in range(8):
        env.reset(images=False)
        seen.add(env.task.layout_name)
        assert np.allclose(env.joint_state(), env.task.layouts[env.task.layout_name]["arm"], atol=1e-5)
    assert len(seen) > 3, "resets keep drawing the same layout"


def test_jitter_moves_the_box_and_the_plug_together() -> None:
    env = YamStationEnv(EnvConfig(cameras=(), seed=2), task=PlugOutlet(jitter=0.03))
    shifts = []
    for _ in range(6):
        env.reset(images=False)
        layout = env.task.layouts[env.task.layout_name]
        box = pose(env.data, "box")[0][:2] - layout["box"][:2]
        plug, axes = pose(env.data, "plug")
        middle = plug - axes[:, 2] * (env.task.measured["plug"]["cap"] + env.task.measured["plug"]["body"][2] / 2)
        assert np.allclose(middle[:2] - layout["plug_body"][:2], box, atol=1e-6), "the plug left the box behind"
        assert np.abs(box).max() <= 0.03
        shifts.append(box)
    assert np.abs(shifts).max() > 0.003, "jitter moved nothing"


# ---- what counts as done -----------------------------------------------------------------------------


def test_a_plug_pushed_home_stands_in_the_outlet_and_counts(env: YamStationEnv) -> None:
    env.reset(images=False)
    _put_in_socket(env)
    _settle(env)
    progress = env.progress()
    assert env.success()
    assert abs(progress["gap_mm"]) < 0.5 and progress["tilt_deg"] < 1.0 and progress["sideways_mm"] < 1.0
    assert progress["blades_in_mm"] == pytest.approx(1000 * objects.BLADE_LENGTH, abs=0.5)


@pytest.mark.parametrize("tilt", (-12.0, 12.0))
def test_a_plug_let_go_half_in_at_a_tilt_drops_home_upright(env: YamStationEnv, tilt: float) -> None:
    # The demonstrations let it go like this: blades in the slots, the plug still tipped in the fingers.
    env.reset(images=False)
    _put_in_socket(env, short=0.010, tilt=np.radians(tilt))
    _settle(env)
    assert env.success(), env.progress()
    assert env.progress()["tilt_deg"] < 1.0


def test_a_plug_beside_the_slots_or_on_the_table_does_not_count(env: YamStationEnv) -> None:
    env.reset(images=False)
    _put_in_socket(env, short=objects.BLADE_LENGTH + 0.0005, aside=(0.0, SEATED_OFFSET + 0.001))
    _settle(env)
    assert not env.success(), "blade tips set down beside the slots went in"
    assert env.progress()["blades_in_mm"] < 1.0 or env.progress()["tilt_deg"] > 30.0

    env.reset(images=False)
    set_pose(env.model, env.data, "plug", [0.45, -0.15, room.TABLE_Z + 0.02], [1.0, 0.0, 0.0, 0.0])
    _settle(env)
    assert not env.success() and env.progress()["released"]

    env.reset(images=False)  # where it starts: on the box
    assert not env.success()


def test_the_blades_do_not_pass_through_the_outlet_s_top(env: YamStationEnv) -> None:
    env.reset(images=False)
    _put_in_socket(env, short=objects.BLADE_LENGTH + 0.02, aside=(0.012, 0.0))  # dropped from 2 cm, off the slots
    _settle(env, 1.0)
    plug, _ = pose(env.data, "plug")
    top = env.data.site("socket").xpos[2]
    assert plug[2] > top - 0.001, "the plug sank into the outlet beside its slots"


# ---- what the cameras record -------------------------------------------------------------------------


def test_the_overhead_camera_sees_each_object_where_it_stands() -> None:
    env = YamStationEnv(EnvConfig(cameras=("overhead",)), task="plug_outlet")
    try:
        env.render("overhead")
    except Exception as error:  # no display / GL backend on this machine
        pytest.skip(f"no OpenGL context for offscreen rendering: {error}")
    env.reset(images=False)
    camera = scene.load_cameras()["overhead"]
    image = env.render("overhead", noise=False).astype(float)

    def colour(point: np.ndarray) -> np.ndarray:
        u, v = camera.project(np.asarray(point, dtype=float)[None])[0][:2].round().astype(int)
        return image[v - 1 : v + 2, u - 1 : u + 2].reshape(-1, 3).mean(axis=0)

    plug, axes = pose(env.data, "plug")
    measured = env.task.measured
    pink = colour(plug - axes[:, 2] * (measured["plug"]["cap"] + measured["plug"]["body"][2] / 2) + axes[:, 1] * 0.015)
    assert pink[0] > pink[1] + 40 and pink[0] > pink[2] + 40, f"no pink where the plug lies: {pink}"
    box = pose(env.data, "box")[0]
    card = colour(box + [0.0, 0.0, measured["box"]["size"][2] / 2] + pose(env.data, "box")[1][:, 0] * -0.04)
    assert card[0] > card[2] + 25 and card[0] > 120, f"no cardboard where the box stands: {card}"
    face = measured["outlet"]["face"]
    top = room.TABLE_Z + measured["outlet"]["size"][2]
    green = colour([face["centre"][0] + 0.012, face["centre"][1], top])
    assert green[1] > green[0] + 15 and green[1] > green[2], f"no green where the outlet's face is: {green}"
    tape = colour([measured["outlet"]["centre"][0] - 0.02, measured["outlet"]["centre"][1] - 0.03, top])
    assert tape[2] > tape[0] + 40, f"no blue tape on the outlet's top: {tape}"
    env.close()


def test_the_plug_starts_where_the_recorded_frames_show_it(episodes: dict) -> None:
    from i2rt.simulation.tasks.plug_outlet.calibration import footage

    env = YamStationEnv(EnvConfig(cameras=("overhead",)), task="plug_outlet")
    try:
        env.render("overhead")
    except Exception as error:
        pytest.skip(f"no OpenGL context for offscreen rendering: {error}")
    # As the cameras placed them: the task starts both a few millimetres from there, where the arm found the plug.
    seen = json.loads((objects.RESULTS / "layouts.json").read_text())
    apart = []
    for name in list(env.task.layouts)[::8]:
        episode = episodes[name]
        env.task.layouts[name] = {**env.task.layouts[name], **{key: seen[name][key] for key in ("box", "plug_body")}}
        env.reset(images=False, episode=episode)
        # The same colour test on both pictures; it misses some of the plug's washed-out face in each.
        drawn = footage.plug_whole(env.render("overhead", noise=False)[:, :, ::-1].copy())
        recorded = footage.plug_whole(episode.image("overhead", 0))
        if drawn.sum() < 100 or recorded.sum() < 100:
            continue
        apart.append(np.hypot(*(np.argwhere(drawn).mean(axis=0) - np.argwhere(recorded).mean(axis=0))))
    env.close()
    assert len(apart) >= 8
    assert np.median(apart) < 7.0, f"the simulated plug lies {np.median(apart):.1f} px from the recorded one (median)"
    assert np.percentile(apart, 90) < 18.0


# ---- the demonstrations, replayed --------------------------------------------------------------------


def test_the_instruction_is_the_one_the_demonstrations_were_recorded_under(episodes: dict) -> None:
    told = {episode.meta.get("task") for episode in episodes.values()} - {None}
    assert told == {PlugOutlet.instruction}


def test_replayed_commands_take_the_plug_off_the_box_as_the_real_gripper_did(
    env: YamStationEnv, episodes: dict
) -> None:
    lifted, readings = 0, []
    names = list(env.task.layouts)[::6]
    for name in names:
        episode = episodes[name]
        closed = np.flatnonzero(episode.state[:, 6] < HOLDING)
        _replay(env, episode, until=int(closed[0]) + 46)
        progress = env.progress()
        if progress["held"] and progress["off_the_box"]:
            lifted += 1
            readings.append(env.joint_state()[6] - episode.state[int(closed[0]) + 45, 6])
        assert not env.success()
    assert lifted >= 0.85 * len(names), f"only {lifted} of {len(names)} replays lift the plug"
    assert abs(np.median(readings)) < 0.006, (
        "the simulated gripper holding the plug does not read what the real one did"
    )


def _askew(env: YamStationEnv) -> float:
    """Degrees between the way the fingers close and the plug's own width between them."""
    finger = env.model.joint(FINGER_JOINTS[0])
    closing = env.data.xmat[env.model.jnt_bodyid[finger.id]].reshape(3, 3) @ env.model.jnt_axis[finger.id]
    across = env.data.body("plug").xmat.reshape(3, 3)[:, 0]
    return float(np.degrees(np.arccos(min(1.0, abs(across @ closing)))))


@pytest.mark.parametrize("name", ["episode_0030", "episode_0061"])
def test_a_plug_taken_askew_is_squared_by_the_jaws_and_carried(env: YamStationEnv, episodes: dict, name: str) -> None:
    # The real jaws square a plug they close on askew within a third of a second (its USB ports in the wrist view).
    # Pads that grip too hard wedge it instead, and it leaves the jaws all at once on the way to the outlet.
    episode = episodes[name]
    closed = int(np.flatnonzero(episode.state[:, 6] < HOLDING)[0])
    _replay(env, episode, until=closed - 3)
    assert _askew(env) > 4.0, "this demonstration no longer takes the plug askew: pick another"
    for k in range(closed - 2, closed + 46):
        env.advance(episode.action[k], duration=float(episode.timestamp[k] - episode.timestamp[k - 1]))
    progress = env.progress()
    assert progress["held"] and progress["off_the_box"]
    assert _askew(env) < 1.0, "the plug is still askew in the jaws a second and a half after they closed"


def test_replayed_commands_can_seat_the_plug(env: YamStationEnv, episodes: dict) -> None:
    done = []
    for name in SEATING_REPLAYS:
        episode = episodes[name]
        _replay(env, episode)
        _settle(env, 1.0)
        done.append(env.success())
        if done[-1]:
            progress = env.progress()
            assert progress["released"] and progress["tilt_deg"] < 2.0 and abs(progress["gap_mm"]) < 1.0
    assert sum(done) >= 3, (
        f"of {len(done)} demonstrations that used to seat the plug when replayed, {sum(done)} still do"
    )


def test_the_evaluation_counts_a_seating_replay_as_taken_set_down_and_seated(episodes: dict) -> None:
    from i2rt.simulation.tasks.plug_outlet import evaluate

    result = evaluate.replay([SEATING_REPLAYS[0]])[SEATING_REPLAYS[0]]
    assert result["taken"] and result["set_down"] and result["seated"]
    simulated, recorded = result["reading"]
    assert abs(simulated - recorded) < 0.01


def test_a_policy_s_rollout_is_scored_by_the_task(env: YamStationEnv, episodes: dict) -> None:
    # The way a trained policy is run (run_policy.rollout), with a "policy" that plays a demonstration back.
    done = []
    for name in SEATING_REPLAYS:
        episode = episodes[name]
        step = iter(range(1, len(episode)))

        def policy(observation: dict, episode: object = episode, step: object = step) -> np.ndarray:
            return episode.action[next(step, len(episode) - 1)]

        states = rollout(env, policy, max_steps=len(episode) + 30, episode=episode)
        assert np.allclose(states[0], episode.state[0], atol=0.01), "the rollout starts where the episode did"
        assert env.task.layout_name == name
        done.append(env.success())
    assert sum(done) >= 3, f"{sum(done)} of {len(done)} played-back demonstrations were counted as done"


def test_layouts_file_holds_what_reset_reads() -> None:
    recorded = json.loads((objects.RESULTS / "layouts.json").read_text())
    usable = objects.layouts()
    assert set(usable) <= set(recorded)
    for name, layout in recorded.items():
        assert "arm" in layout, f"{name} has no starting pose"
        assert (name in usable) == ({"box", "plug_body"} <= layout.keys())
