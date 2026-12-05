"""Tasks: what is done at the station, kept apart from the station itself.

The station -- arm, room, cameras, lights, and everything measured about them -- is the same
whatever the arm is asked to do. A task is what changes: the objects on the table, where they start,
the sentence the operator was given, and what counts as done. Each task is one folder under
``tasks/`` holding all of that and nothing of the station; the station holds nothing of any task.

    env = YamStationEnv(task="plug_outlet")      # the station with that task's objects on the table
    obs = env.reset()                            # laid out as one of the recorded episodes began
    ...
    env.success()

A task folder is a Python package whose ``__init__`` names its ``Task`` subclass as ``TASK``. What
a task may rely on is this module and the station's other public modules; ``tasks/README.md`` walks
through adding one.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import mujoco
import numpy as np

from i2rt.simulation.dataset import SIM_ROOT, Episode, load_episodes
from i2rt.simulation.robot_visuals import COLLISION_GROUP, VISUAL_GROUP

TASKS_ROOT = SIM_ROOT / "tasks"


class Task:
    """One thing to do at the station. Subclass it, override what the task needs."""

    name: str = ""
    """The task's folder name."""
    instruction: str = ""
    """The sentence the demonstrations were recorded under, word for word: what a language-conditioned policy is told."""
    dataset: Path | None = None
    """Recorded demonstrations of the task (episode folders), if there are any."""

    def __init__(self) -> None:
        self._episodes: list[Episode] | None = None

    # ---- the scene ---------------------------------------------------------------------------------
    def build(self, spec: mujoco.MjSpec) -> None:
        """Add the task's objects to the station (``spec`` already holds all of it)."""

    def paints(self) -> dict[str, dict[str, dict]]:
        """Per camera, the paint of each of the task's materials as that camera records it.

        ``{camera: {material: {"rgba": [...], "specular": s, "shininess": n}}}``, like the station's
        own ``calibration/results/appearance.json``. A material left out is drawn as ``build`` made it.
        """
        return {}

    # ---- an episode --------------------------------------------------------------------------------
    def reset(
        self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator, episode: Episode | None = None
    ) -> np.ndarray | None:
        """Put the objects where an episode starts, and say where the arm starts (7 values; None: the caller's choice).

        With ``episode``, as that recorded episode began; without, as the task sees fit -- drawn
        with ``rng``, so that a seeded environment repeats.
        """
        return None if episode is None else np.asarray(episode.state[0], dtype=float)

    # ---- the outcome -------------------------------------------------------------------------------
    def success(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        """Whether the task is done, as things stand."""
        return False

    def progress(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float | bool]:
        """Named measurements of how far along the task is, for logs and debugging."""
        return {}

    # ---- its demonstrations ------------------------------------------------------------------------
    def episodes(self) -> list[Episode]:
        """The recorded demonstrations (read once)."""
        if self._episodes is None:
            if self.dataset is None or not Path(self.dataset).is_dir():
                raise FileNotFoundError(f"task {self.name!r} has no recorded demonstrations at {self.dataset}")
            self._episodes = load_episodes(self.dataset)
        return self._episodes


def available_tasks() -> list[str]:
    """Names of the task folders under ``tasks/``."""
    return sorted(p.name for p in TASKS_ROOT.iterdir() if (p / "__init__.py").is_file())


def load_task(task: str | Task | None) -> Task | None:
    """A task by its folder name (or by the dotted path of a package elsewhere); a ``Task`` or None passes through."""
    if task is None or isinstance(task, Task):
        return task
    module = task if "." in task else f"i2rt.simulation.tasks.{task}"
    try:
        package = importlib.import_module(module)
    except ModuleNotFoundError as error:
        if error.name != module:
            raise  # the task was found; something it needs was not
        raise SystemExit(f"no task {task!r}: the tasks here are {', '.join(available_tasks()) or '(none)'}") from error
    if not hasattr(package, "TASK"):
        raise SystemExit(f"{module} names no task: its __init__ must set TASK to a Task subclass")
    return package.TASK()


# ---------------------------------------------------------------------------------------------------
# Building objects the way the station expects them
# ---------------------------------------------------------------------------------------------------

OBJECT_FRICTION = (0.6, 0.005, 0.0001)  # sliding, torsional, rolling: cardboard and plastic on the laminate table
OBJECT_SOLREF = (0.004, 1.0)  # as stiff as the table and the fingers


def add_material(
    spec: mujoco.MjSpec,
    name: str,
    rgb: tuple[float, float, float],
    specular: float = 0.0,
    shininess: float = 0.0,
    texture: Path | None = None,
) -> mujoco.MjsMaterial:
    """A paint for the task's objects. ``texture`` (an image file) is laid over each face it is put on."""
    material = spec.add_material(name=name)
    material.rgba = [*rgb, 1.0]
    material.specular, material.shininess = specular, shininess
    if texture is not None:
        spec.add_texture(name=f"{name}_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(texture))
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{name}_tex"
    return material


def add_object(
    spec: mujoco.MjSpec,
    name: str,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    free: bool = True,
) -> mujoco.MjsBody:
    """A body for an object: loose on the table (``free``; place it with ``set_pose``) or fixed where it is put."""
    body = spec.worldbody.add_body(name=name, pos=pos, quat=quat)
    if free:
        body.add_freejoint(name=f"{name}_joint")
    return body


def add_visual(body: mujoco.MjsBody, name: str, material: str, **shape: object) -> mujoco.MjsGeom:
    """A drawn shape: every camera and the viewer show it, nothing touches it, and it weighs nothing."""
    geom = body.add_geom(name=name, material=material, contype=0, conaffinity=0, group=VISUAL_GROUP, mass=0.0, **shape)
    geom.density = 0.0
    return geom


def add_collider(
    body: mujoco.MjsBody,
    name: str,
    mass: float,
    friction: tuple[float, float, float] = OBJECT_FRICTION,
    own_friction: bool = False,
    **shape: object,
) -> mujoco.MjsGeom:
    """A shape that is felt and not drawn: the arm, the table and other objects collide with it, and it carries ``mass`` [kg].

    Where two shapes touch, MuJoCo uses the larger of their frictions -- so a slippery object is
    not slippery against the fingers' rubber or the table. ``own_friction`` makes this shape's
    ``friction`` the one that counts wherever it touches (unless the other shape asks the same).
    """
    geom = body.add_geom(name=name, group=COLLISION_GROUP, rgba=[0.5, 0.5, 0.5, 0.0], **shape)
    geom.mass = mass
    geom.density = 0.0  # its weight is ``mass``, whatever its volume
    geom.friction = list(friction)
    geom.priority = 1 if own_friction else 0
    geom.solref = list(OBJECT_SOLREF)
    geom.condim = 4
    return geom


def set_pose(model: mujoco.MjModel, data: mujoco.MjData, name: str, pos: np.ndarray, quat: np.ndarray) -> None:
    """Put the free object ``name`` at rest at a world pose (``quat`` as w, x, y, z)."""
    joint = model.joint(f"{name}_joint")
    address, velocity = joint.qposadr[0], joint.dofadr[0]
    data.qpos[address : address + 3] = pos
    data.qpos[address + 3 : address + 7] = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    data.qvel[velocity : velocity + 6] = 0.0


def pose(data: mujoco.MjData, name: str) -> tuple[np.ndarray, np.ndarray]:
    """World position and 3x3 rotation of the body ``name``, as of the last ``mj_forward`` / ``mj_step``."""
    body = data.body(name)
    return body.xpos.copy(), body.xmat.reshape(3, 3).copy()


def yaw_quat(yaw: float) -> np.ndarray:
    """The quaternion (w, x, y, z) of a turn by ``yaw`` [rad] about the world's vertical."""
    return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])
