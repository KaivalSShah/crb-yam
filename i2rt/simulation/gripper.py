"""The gripper as the real one is driven: a motor behind its own position loop, a force limiter, and jaws that give.

A gripper command is not a jaw opening. On the real arm it passes through three things, and how hard the
pads press on what is between them comes out of all three together:

* **The motor's own loop.** A DM4310 turns the pinion both fingers' racks ride on. It holds the angle it is
  sent with the gains in the gripper's config (``motor_kp``, ``motor_kd``, at its output shaft), up to its
  torque limit. Here that is a MuJoCo position actuator on a hinge that stands for the motor's shaft, with
  the rotor's inertia and the drive's friction on it: every number on that joint is in the motor's own units.
* **The force limiter** the arm's control loop runs, ``i2rt.robots.utils.GripperForceLimiter``. Once the
  motor has pushed for a tenth of a second without getting anywhere it stops following the command and
  walks its target to where the motor holds a set torque. ``GripperControl`` runs *that class*, unchanged,
  on the simulation's clock, wrapped in the few lines of ``MotorChainRobot.update`` that feed it.
* **The give between motor and pads.** With a rigid object in the jaws the real motor still turns: the
  recorded reading dips well past the opening at which the pads met the object and creeps back as the
  limiter relaxes the torque. It gives in two stages, and both are here. First the pads' lining: it
  stands proud of the printed finger's face (``pad_lining``), gives softly at first (``pad_stiffness``)
  and goes solid as it is pressed flush. Then racks and printed fingers:
  each finger hangs on the motor by a stiff spring (``gripper_stiffness``), so the fingers stop at the
  object while the motor winds on. The gripper's *reading* is the motor's angle, as on the real arm.
* **Friction that grows with the squeeze.** Running free, the drive takes under 0.2 Nm to move (the real
  gripper finds its own limits with that much). Squeezing, it holds a good deal more than its motor is
  asked for: the fingers are levers on their slides, and the harder the pads press the harder the slides
  bind. ``drive_friction`` is that: a free part and a part in proportion to the squeeze.

What the recordings then fix is how much of each (``calibration/gripper.py``); gains, torque limit,
gearing and the limiter are the real gripper's own.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import mujoco
import numpy as np

from i2rt.motor_drivers.utils import MotorType
from i2rt.robots.utils import ArmType, GripperForceLimiter, GripperType, LockFreeCircularBuffer
from i2rt.simulation.dataset import FINGER_CLOSED, FINGER_JOINTS, FINGER_TRAVEL
from i2rt.simulation.robot_visuals import FINGER_PADS, FINGER_SHANKS, LINING_PIECES, PAD_LININGS

ARM, GRIPPER = ArmType.YAM, GripperType.LINEAR_4310
GRIP_FORCE_LIMIT = 50.0  # N: ``limit_gripper_force`` as i2rt.robots.get_robot.get_yam_robot sets it
MOTOR = "gripper_motor"  # the hinge that stands for the motor's shaft, its actuator, and the body that carries it
CONTROL_SUBSTEPS = 2  # physics steps between two runs of the arm's control loop (~250 Hz on the real arm)
# kg a finger's slide carries besides the finger itself. Not a property of the gripper but of the step: a
# spring is integrated explicitly, so the mass between two stiff ones must not be too small for the step.
# Against the 17 kg the motor's rotor is worth at each finger, it does not change what a finger does.
FINGER_ARMATURE = 0.1
LINING_TIME = 0.005  # s: how fast a pressed lining settles (two and a half steps: MuJoCo's own floor is two)
# How the lining goes from soft to solid as it is pressed in: MuJoCo's impedance at the end, and the midpoint and
# power of its curve. Gentle on purpose: the solver holds the impedance fixed through a step, and a lining
# that turned solid within a tenth of a millimetre threw the plug out of the jaws.
LINING_SOLID = 0.999
LINING_STOP = (0.7, 4.0)
HELD_MASS = 0.05  # kg: what the lining's softness is set against where nothing in the scene is loose
PRINT_FRICTION = 0.4  # of the printed finger itself, where the lining is not: an estimate (printed plastic on plastic)


@dataclass(frozen=True)
class GripperDrive:
    """The real gripper's own constants, from its config."""

    kp: float  # Nm/rad: the motor's position gain
    kd: float  # Nm s/rad
    torque_limit: float  # Nm
    finger_per_radian: float  # m one finger slides per radian of the motor

    @property
    def stroke(self) -> float:
        """Radians the motor turns from the pads meeting (reading 0) to fully open (reading 1)."""
        return (FINGER_TRAVEL - FINGER_CLOSED) / self.finger_per_radian

    @property
    def force_per_torque(self) -> float:
        """Newtons each pad presses with per Nm that reaches the pinion."""
        return 0.5 / self.finger_per_radian


@functools.cache
def drive() -> GripperDrive:
    kp, kd = GRIPPER.get_motor_kp_kd(ARM)
    # The limiter's force-to-torque map is the gearing: Nm at the motor per newton between the jaws,
    # which is also metres the jaws open per radian.
    _, _, _, torque_for = GRIPPER.get_gripper_limiter_params(ARM)
    jaws_per_radian = float(torque_for(gripper_force=1.0, current_angle=0.0))
    limit = MotorType.get_motor_constants(GRIPPER.get_motor_type(ARM)).TORQUE_MAX
    return GripperDrive(kp=float(kp), kd=float(kd), torque_limit=float(limit), finger_per_radian=jaws_per_radian / 2)


def angle_of(opening: float | np.ndarray) -> float | np.ndarray:
    """The motor's angle [rad] at a gripper reading (0 = pads meeting, 1 = fully open)."""
    return np.asarray(opening, dtype=float) * drive().stroke


def opening_of(angle: float | np.ndarray) -> float | np.ndarray:
    return np.asarray(angle, dtype=float) / drive().stroke


def finger_position(opening: float | np.ndarray) -> float | np.ndarray:
    """Where along its slide [m] a finger stands at a gripper reading, with nothing in the jaws."""
    return FINGER_CLOSED + np.asarray(opening, dtype=float) * (FINGER_TRAVEL - FINGER_CLOSED)


def add_drive(spec: mujoco.MjSpec, dynamics: dict) -> None:
    """Replace the model's rigid coupling of the two fingers by the motor and the give between it and them,
    and stand the pads' lining on the fingers ``robot_visuals.add_finger_colliders`` has given their shapes."""
    constants = drive()
    for equality in list(spec.equalities):
        spec.delete(equality)  # joint8 = joint7: the fingers now meet only through the motor
    shaft = spec.body("gripper").add_body(name=MOTOR)
    shaft.mass, shaft.inertia, shaft.explicitinertial = 1e-6, [1e-9, 1e-9, 1e-9], True  # it only carries the hinge
    hinge = shaft.add_joint(name=MOTOR, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0])
    hinge.armature = dynamics["gripper_inertia"]
    hinge.frictionloss = dynamics["gripper_friction"]
    # Dry friction that holds: MuJoCo's default lets a joint creep under less than its friction (here with a
    # time constant of 0.1 s), and what keeps the jaws squeezing harder than the limiter's torque is that it does not.
    hinge.solref_friction, hinge.solimp_friction = [0.005, 1.0], [0.9999, 0.9999, 0.001, 0.5, 2.0]
    hinge.damping = [dynamics["gripper_damping"], 0.0, 0.0]
    actuator = spec.add_actuator(name=MOTOR, target=MOTOR)
    actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
    actuator.set_to_position(kp=constants.kp, kv=constants.kd)
    actuator.forcelimited = True
    actuator.forcerange = [-constants.torque_limit, constants.torque_limit]
    actuator.ctrllimited = True
    actuator.ctrlrange = [0.0, constants.stroke]  # the controller's own clip to the gripper's limits
    stiffness, damping = give(dynamics)
    for name in FINGER_JOINTS:
        finger = spec.joint(name)
        finger.armature, finger.damping = FINGER_ARMATURE, [0.0, 0.0, 0.0]
        finger.range = [FINGER_CLOSED, FINGER_TRAVEL]  # the pads meet; the model's own would pass through each other
        # Its length is how far the motor is ahead of the finger, in metres at the finger; nought with nothing held.
        spring = spec.add_tendon(name=f"{name}_give")
        spring.wrap_joint(MOTOR, constants.finger_per_radian)
        spring.wrap_joint(name, -1.0)
        spring.springlength = [-FINGER_CLOSED, -FINGER_CLOSED]
        spring.stiffness = [stiffness, 0.0, 0.0]
        spring.damping = [damping, 0.0, 0.0]
    # The lining stands proud of the printed face: its pieces move towards the other finger by its thickness.
    for name in FINGER_JOINTS:
        finger = spec.joint(name)
        for piece in (spec.geom(piece) for piece in PAD_LININGS):
            if piece.parent.name == finger.parent.name:
                piece.pos = np.asarray(piece.pos) - dynamics["pad_lining"] * np.asarray(finger.axis)
    # How a finger touches whatever it touches. ``priority`` makes these the numbers used whatever the other
    # shape says. The printed finger -- shank and the pad's own face -- is hard: MuJoCo's usual softness is
    # the lining's part, and the lining's contacts are as soft as the lining is (``lining``; written here for
    # something of ``HELD_MASS``, and by ``GripperControl`` for what the finished scene holds).
    for geom in (spec.geom(name) for name in (*FINGER_SHANKS, *FINGER_PADS, *PAD_LININGS)):
        lined = geom.name in PAD_LININGS
        geom.friction = [dynamics["pad_friction"] if lined else PRINT_FRICTION, 0.002, 0.0001]
        geom.condim, geom.priority = 4, 2
        geom.solref = [LINING_TIME, 1.0]
        geom.solimp = lining(dynamics, 1.0 / HELD_MASS) if lined else [0.998, 0.998, 0.001, 0.5, 2.0]


def lining(dynamics: dict, inverse_mass: float) -> list[float]:
    """The pads' lining as the softness of its pieces' contacts: MuJoCo's ``solimp`` for them.

    In the contact, not in a spring behind a hard one, because the plug is 40 g: a spring that stiff
    with so little mass on it is beyond what the step can integrate, and a hard contact in front of a
    loaded spring is gone for a step whenever it lifts by a micrometre. MuJoCo solves its contacts
    implicitly, and a soft one is still there while the object rocks on it.

    Pressed in by ``r``, a contact pushes back with ``d^2 r / ((1 - d) d_max^2 T^2 A)``: ``T`` its time
    constant, ``d`` its impedance, which MuJoCo lets grow with ``r``, and ``A`` what MuJoCo takes for
    the inverse mass the contact works against -- ``inverse_mass``, the two bodies' own summed. So
    ``d`` starts where that force is a piece's share of ``pad_stiffness``, and runs up to solid over
    the lining's thickness. (A contact's softness in MuJoCo is an acceleration per metre, not a force:
    against something heavier than it was set for, the same lining is as much stiffer.)
    """
    softness = dynamics["pad_stiffness"] / LINING_PIECES * (LINING_SOLID * LINING_TIME) ** 2 * inverse_mass
    soft = (-softness + np.sqrt(softness**2 + 4.0 * softness)) / 2.0  # d^2 / (1 - d) = softness
    return [float(soft), LINING_SOLID, dynamics["pad_lining"], *LINING_STOP]


def give(dynamics: dict) -> tuple[float, float]:
    """Each finger's spring to the motor: stiffness [N/m] and damping [N s/m] at the finger.

    ``gripper_stiffness`` is what the motor feels, Nm per radian, with both pads pressed flush against
    something rigid.
    """
    per_finger = dynamics["gripper_stiffness"] / (2.0 * drive().finger_per_radian ** 2)
    return per_finger, dynamics["gripper_give_damping"]


def drive_friction(dynamics: dict, squeeze: float) -> float:
    """The drive's dry friction [Nm at the motor] while the jaws squeeze with ``squeeze`` Nm at the pinion."""
    return dynamics["gripper_friction"] + dynamics["gripper_load_friction"] * abs(squeeze)


class _SimulationClockBuffer(LockFreeCircularBuffer):
    """The limiter's effort history, timed by the simulation instead of the wall clock."""

    def __init__(self) -> None:
        super().__init__()
        self.timestamps[:] = -np.inf  # an unused slot is older than any window, as on the real clock
        self.now = 0.0

    def put(self, timestamp: float, value: float) -> None:
        super().put(self.now, value)

    def get_recent_values(self, time_window: float, current_time: float | None = None) -> np.ndarray:
        return super().get_recent_values(time_window, self.now)


class GripperControl:
    """The gripper on a model: its drive's parts, and what the arm's control loop does to a command.

    ``step`` is the gripper's part of ``MotorChainRobot.update`` -- the force limiter, then the clip to
    the gripper's limits -- and the drive's friction for the physics step that follows. Angles are the
    motor's, in radians from where the pads meet, growing as it opens; a reading or a command is that
    over the stroke. Works on any model ``add_drive`` has been run on: the station, or the bench
    ``calibration/gripper.py`` fits the drive on.
    """

    def __init__(self, model: mujoco.MjModel, dynamics: dict) -> None:
        self.drive = drive()
        self.model, self.dynamics = model, dynamics
        hinge = model.joint(MOTOR)
        self._qpos, self._dof, self._actuator = hinge.qposadr[0], hinge.dofadr[0], model.actuator(MOTOR).id
        self._fingers = np.array([model.joint(name).qposadr[0] for name in FINGER_JOINTS])
        self._springs = np.array([model.tendon(f"{name}_give").id for name in FINGER_JOINTS])
        self._linings = np.array([model.geom(name).id for name in PAD_LININGS])
        # Which way each piece of lining stands proud of its finger's face: against that finger's slide.
        slides = {
            model.jnt_bodyid[model.joint(name).id]: -model.jnt_axis[model.joint(name).id] for name in FINGER_JOINTS
        }
        self._proud = np.array([slides[model.geom_bodyid[piece]] for piece in self._linings])
        self._lining = float(dynamics["pad_lining"])  # how far the model's pieces stand proud now
        self._line_pads()
        self._new_limiter(1.0)

    def inverse_mass(self) -> float:
        """What MuJoCo takes a lining's contact to work against: a finger, and the lightest loose thing in the
        scene -- the one a grip matters most to (something of ``HELD_MASS``, where nothing is loose)."""
        model = self.model
        loose = model.jnt_bodyid[model.jnt_type == mujoco.mjtJoint.mjJNT_FREE]
        held = model.body_invweight0[loose, 0].max() if len(loose) else 1.0 / HELD_MASS
        return float(held + model.body_invweight0[model.geom_bodyid[self._linings[0]], 0])

    def _line_pads(self) -> None:
        """Write the lining onto the model: how far its pieces stand proud, and how soft they are."""
        model, dyn = self.model, self.dynamics
        model.geom_pos[self._linings] += (dyn["pad_lining"] - self._lining) * self._proud
        self._lining = float(dyn["pad_lining"])
        model.geom_solimp[self._linings] = lining(dyn, self.inverse_mass())
        model.geom_friction[self._linings, 0] = dyn["pad_friction"]

    def set_dynamics(self) -> None:
        """Write ``dynamics`` (changed since the model was built) onto the model."""
        model, dyn = self.model, self.dynamics
        model.dof_armature[self._dof] = dyn["gripper_inertia"]
        model.dof_frictionloss[self._dof] = dyn["gripper_friction"]
        model.dof_damping[self._dof] = dyn["gripper_damping"]
        model.tendon_stiffness[self._springs], model.tendon_damping[self._springs] = give(dyn)
        self._line_pads()

    def _new_limiter(self, opening: float) -> None:
        self.limiter = GripperForceLimiter(
            max_force=GRIP_FORCE_LIMIT, gripper_type=GRIPPER, arm_type=ARM, kp=self.drive.kp
        )
        self._history = _SimulationClockBuffer()
        self.limiter._past_gripper_effort_buffer = self._history
        self.target = float(opening) * self.drive.stroke  # what the motor was last sent [rad]

    def reset(self, data: mujoco.MjData, opening: float) -> None:
        """Stand the gripper at a reading, at rest, with nothing in its jaws."""
        data.qpos[self._fingers] = finger_position(opening)
        data.qpos[self._qpos] = angle_of(opening)
        self._new_limiter(opening)
        data.ctrl[self._actuator] = self.target

    def opening(self, data: mujoco.MjData) -> float:
        """The gripper's reading: its motor's angle over the stroke, as on the real arm."""
        return float(data.qpos[self._qpos] / self.drive.stroke)

    def squeeze(self, data: mujoco.MjData) -> float:
        """Nm at the pinion that the jaws press with: what stretches the springs the fingers hang on."""
        stretch = data.ten_length[self._springs] - self.model.tendon_lengthspring[self._springs, 0]
        return float(self.drive.finger_per_radian * np.abs(self.model.tendon_stiffness[self._springs] * stretch).sum())

    @property
    def limiting(self) -> bool:
        """Whether the limiter has taken the command over (it holds a torque instead of a position)."""
        return bool(self.limiter._is_clogged)

    def step(self, data: mujoco.MjData, command: float, control: bool = True) -> None:
        """Before a physics step: what the motor is sent, and the friction it turns against.

        ``command`` is the opening asked for, in [0, 1]. With ``control`` the arm's control loop runs
        (on the real arm it does at ~250 Hz, every ``CONTROL_SUBSTEPS`` steps here); without, the motor
        keeps what it was last sent.
        """
        if control:
            stroke = self.drive.stroke
            angle = data.qpos[self._qpos]
            self._history.now = data.time
            state = {
                "target_qpos": command * stroke,
                "current_qpos": angle,
                "current_qvel": data.qvel[self._dof] / stroke,  # the robot's joint state holds the gripper normalised
                "current_eff": data.actuator_force[self._actuator],
                "current_normalized_qpos": angle / stroke,
                "target_normalized_qpos": command,
                "last_command_qpos": self.target,
            }
            self.target = float(np.clip(self.limiter.update(state), 0.0, stroke))
        data.ctrl[self._actuator] = self.target  # what the motor was last sent, not the command
        self.model.dof_frictionloss[self._dof] = drive_friction(self.dynamics, self.squeeze(data))
