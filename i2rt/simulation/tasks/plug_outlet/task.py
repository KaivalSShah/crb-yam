"""The plug-outlet task: take the pink plug off the cardboard box and push it into the outlet.

In the demonstrations the outlet is taped down in one place; the box is stood somewhere else on
the table every few episodes, with the plug lying on top of it, blades level. An episode here starts
the way one of the recorded episodes did: its box, its plug and its arm pose (``calibration/results/
layouts.json``), so the simulated cameras see starts like the ones a policy was trained on.

Done means the plug stands in the outlet by itself: its blades in the slots down to its face, and
the gripper off it.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

from i2rt.simulation import room
from i2rt.simulation.dataset import Episode
from i2rt.simulation.robot_visuals import FINGER_COLLIDERS
from i2rt.simulation.task import Task, pose, set_pose
from i2rt.simulation.tasks.plug_outlet import objects

SEATED_GAP = 0.003  # m between the plug's face and the outlet's: closer than this is pushed home
SEATED_OFFSET = 0.004  # m sideways between plug and socket (with more, the blades are not in their slots)
SEATED_TILT = 10.0  # degrees between the blades and straight down the socket


class PlugOutlet(Task):
    name = "plug_outlet"
    instruction = "grab the pink plug from the top of the brown box and insert the pink plug into the outlet"
    dataset = objects.TASK_ROOT.parents[3] / "datasets" / "plug_outlet_task"

    def __init__(self, jitter: float = 0.0) -> None:
        """``jitter`` [m]: move the box (and the plug with it) by up to this much from a recorded layout, for variety."""
        super().__init__()
        self.jitter = jitter
        self.measured = objects.measured()
        self.layouts = objects.layouts()
        self.layout_name: str | None = None  # the recorded episode the current layout is from

    # ---- the scene ---------------------------------------------------------------------------------
    def build(self, spec: mujoco.MjSpec) -> None:
        measured = self.measured
        objects.add_outlet(spec, measured["outlet"])
        box = objects.add_box(spec, measured["box"])
        plug = objects.add_plug(spec, measured["plug"])
        # Until the first reset they stand as the first recorded episode had them.
        (box.pos, box.quat), (plug.pos, plug.quat) = self._poses(next(iter(self.layouts.values())))

    def paints(self) -> dict[str, dict[str, dict]]:
        path = objects.RESULTS / "paints.json"
        return json.loads(path.read_text()) if path.is_file() else {}

    # ---- an episode --------------------------------------------------------------------------------
    def _poses(self, layout: dict, shift: np.ndarray | None = None) -> tuple[tuple, tuple]:
        """World poses of the box and of the plug lying on it, for a recorded layout moved by ``shift`` (x, y)."""
        shift = np.zeros(2) if shift is None else shift
        box, plug = self.measured["box"], self.measured["plug"]
        x, y, yaw = layout["box"]
        px, py, pyaw = layout["plug_body"]
        top = room.TABLE_Z + box["size"][2]
        return (
            objects.box_pose(box, x + shift[0], y + shift[1], yaw),
            objects.plug_pose_lying(plug, top, (px + shift[0], py + shift[1]), pyaw),
        )

    def reset(
        self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator, episode: Episode | None = None
    ) -> np.ndarray | None:
        names = list(self.layouts)
        known = episode is not None and episode.name in self.layouts
        self.layout_name = episode.name if known else names[int(rng.integers(len(names)))]
        layout = self.layouts[self.layout_name]
        shift = rng.uniform(-self.jitter, self.jitter, 2) if self.jitter and not known else None
        box, plug = self._poses(layout, shift)
        set_pose(model, data, "box", *box)
        set_pose(model, data, "plug", *plug)
        # An episode starts from its own first pose; a drawn layout from the pose its episode started from.
        return np.asarray(episode.state[0] if episode is not None else layout["arm"], dtype=float)

    # ---- the outcome -------------------------------------------------------------------------------
    def progress(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float | bool]:
        position, rotation = pose(data, "plug")
        socket = data.site("socket")
        to_socket = socket.xmat.reshape(3, 3).T
        offset = to_socket @ (position - socket.xpos)
        tilt = float(np.degrees(np.arccos(np.clip((to_socket @ rotation)[2, 2], -1.0, 1.0))))
        gap, sideways = float(-offset[2]), float(np.hypot(offset[0], offset[1]))
        depth = float((to_socket @ (position + objects.BLADE_LENGTH * rotation[:, 2] - socket.xpos))[2])
        plug_body, box_body = model.body("plug").id, model.body("box").id
        # Which finger a body is part of: a finger collides as its shank and, on a body of its own, its pad.
        finger_of = {int(model.geom_bodyid[model.geom(name).id]): name.split("_")[1] for name in FINGER_COLLIDERS}
        touching_fingers, on_box = set(), False
        for contact in data.contact[: data.ncon]:
            bodies = int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])
            if plug_body not in bodies:
                continue
            touching_fingers |= {finger_of[body] for body in bodies if body in finger_of}
            on_box |= box_body in bodies
        return {
            "held": len(touching_fingers) == 2,
            "off_the_box": not on_box,
            "blades_in_mm": 1000.0 * depth,
            "gap_mm": 1000.0 * gap,
            "sideways_mm": 1000.0 * sideways,
            "tilt_deg": tilt,
            "seated": abs(gap) < SEATED_GAP and sideways < SEATED_OFFSET and tilt < SEATED_TILT,
            "released": not touching_fingers,
        }

    def success(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        progress = self.progress(model, data)
        return bool(progress["seated"] and progress["released"])
