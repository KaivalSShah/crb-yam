"""Where everything around the arm is, measured from the recorded footage.

The world frame is the follower arm's base frame: origin under the base, +X the way the arm
reaches, +Y to its left, +Z up. All lengths are metres.

How the numbers were obtained (see ``calibration/``): the wrist camera is carried through a few
hundred known poses per episode, so features it sees triangulate into a metric point cloud, and a
surface photographed from all those poses comes out sharp only where the surface really is. Table
edges, the bench behind the table, the floor and the partition beside the table were read off those
reconstructions; they are good to a centimetre or two, not to the millimetre the cameras are.

Two surfaces carry photographs taken by the wrist camera (``calibration/bake_textures.py``): the
bench top, and one upright sheet behind the bench for everything standing on it. The overhead
camera, which never moves, has one photograph of its whole view. The rest -- table top, floor,
partition, legs -- is plain modelled geometry in the real things' measured colours; the wrist
camera adds the table's measured sheen on top (``calibration/sheen.py``).

Walls are one-sided, like a film set: opaque from the workspace, see-through from behind, so the
interactive viewer can look in from anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_X, _Y, _Z = np.eye(3)

# The dark laminate table the arm is clamped to. Its top is 4 mm below the arm's base frame: the
# arm stands on a thin adapter plate.
TABLE_Z = -0.004
TABLE_X = (0.015, 0.785)  # back edge (the arm is clamped right at it) and the edge facing the bench
TABLE_Y = (-1.010, 0.590)  # the +Y edge is seen by both cameras; the -Y one lies outside every view
TABLE_THICKNESS = 0.028

# The butcher-block workbench behind the table, a little higher than it, across a gap of floor.
BENCH_Z = 0.060
BENCH_X = (0.820, 1.160)  # its front edge; it is modelled as far back as the sheet behind it stands
BENCH_Y = (-1.700, 0.950)
BENCH_THICKNESS = 0.040

FLOOR_Z = -0.850
# Dark carpet tiles with lighter flecks. The wrist camera only glimpses them, down the gap between
# table and bench (episode_0092, frame 140, bottom left): a shade darker than the table top.
CARPET_COLOUR = (0.200, 0.195, 0.210)
CARPET_FLECK = (0.275, 0.270, 0.280)
# Everything standing on the bench (monitor, laptop, chargers) and the room behind it, flattened
# onto one upright sheet at the depth of the monitor and laptop screens. The modelled room ends
# there: what the footage never showed of that sheet is plain wall.
BACK_X = 1.150
BACK_TOP = 1.400
WALL_COLOUR = (0.80, 0.80, 0.78)  # the bright wall and blinds behind the bench, as the wrist camera exposes them
UNDER_BENCH_COLOUR = (0.13, 0.13, 0.14)  # ...and the shade under the bench
# The partition along the table's +Y edge: a white beam standing 16 cm above the table top, a post
# where the table ends, and above the beam a pane of wire-mesh glass with a dark room behind it.
# Beam height and post were read off the wrist footage re-projected onto the partition's face. It
# stops at that post: past it the bench runs up to the partition's line. Where it starts, behind the
# arm, no camera sees.
PARTITION_X = (-0.500, TABLE_X[1] + 0.065)
PARTITION_Y = (0.592, 0.672)
PARTITION_BEAM_TOP = 0.155
PARTITION_TOP = 1.300
PARTITION_COLOUR = (0.83, 0.84, 0.84)
PARTITION_PANE_COLOUR = (0.12, 0.125, 0.135)
# Never seen clearly by either camera: how far the room goes on the arm's right and behind it.
RIGHT_Y = -2.300
REAR_X = -0.900

# The stand-in outlet (a taped cardboard box) and the plug left in it, as a box that covers both.
# Not part of the simulated scene: this is the volume painted out of the footage when it is baked.
OUTLET_VOLUME = ((0.262, 0.398), (-0.058, 0.118), (-0.010, 0.190))
OUTLET_BOX_HEIGHT = 0.080  # the taped box by itself, generously: about 6 cm in the overhead view


@dataclass
class Sheet:
    """A rectangle in the world that carries a texture.

    ``origin`` is the world position of the texture's top-left corner; ``u`` and ``v`` are unit
    vectors along its columns and down its rows; ``width``/``height`` are its extent in metres.
    """

    name: str
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    width: float
    height: float

    @property
    def normal(self) -> np.ndarray:
        """The side the texture faces: a viewer on this side reads it un-mirrored."""
        return np.cross(self.v, self.u)

    def shape(self, resolution: float) -> tuple[int, int]:
        return max(round(self.height / resolution), 1), max(round(self.width / resolution), 1)

    def points(self, resolution: float) -> np.ndarray:
        """World position of every texel centre, (rows, cols, 3)."""
        rows, cols = self.shape(resolution)
        cu = (np.arange(cols) + 0.5) * (self.width / cols)
        cv_ = (np.arange(rows) + 0.5) * (self.height / rows)
        return self.origin + cu[None, :, None] * self.u + cv_[:, None, None] * self.v

    def corners(self) -> np.ndarray:
        """World corners in texture order: top-left, top-right, bottom-right, bottom-left."""
        right, down = self.width * self.u, self.height * self.v
        return np.array([self.origin, self.origin + right, self.origin + right + down, self.origin + down])

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "origin": [float(x) for x in self.origin],
            "u": [float(x) for x in self.u],
            "v": [float(x) for x in self.v],
            "width": float(self.width),
            "height": float(self.height),
        }

    @classmethod
    def from_json(cls, spec: dict) -> Sheet:
        return cls(
            spec["name"],
            np.array(spec["origin"], dtype=float),
            np.array(spec["u"], dtype=float),
            np.array(spec["v"], dtype=float),
            float(spec["width"]),
            float(spec["height"]),
        )


def _horizontal(name: str, x: tuple[float, float], y: tuple[float, float], z: float) -> Sheet:
    """Facing up; the texture reads as a map seen from the arm: +X up the image, +Y to its left."""
    return Sheet(name, np.array([x[1], y[1], z]), -_Y, -_X, y[1] - y[0], x[1] - x[0])


def wrist_sheets() -> dict[str, Sheet]:
    """The surfaces the wrist camera's footage is baked onto, each facing the workspace."""
    lift = 0.0006  # clear of the solid geometry underneath, so the two never z-fight
    width = BENCH_Y[1] - RIGHT_Y
    return {
        "bench": _horizontal("bench", (BENCH_X[0], BACK_X), BENCH_Y, BENCH_Z + lift),
        "back": Sheet("back", np.array([BACK_X, BENCH_Y[1], BACK_TOP]), -_Y, -_Z, width, BACK_TOP - FLOOR_Z),
    }


def partition_pane() -> Sheet:
    """The pane above the partition's beam, facing the workspace."""
    y = 0.5 * (PARTITION_Y[0] + PARTITION_Y[1])
    beam_top = TABLE_Z + PARTITION_BEAM_TOP
    x = PARTITION_X
    return Sheet("partition_pane", np.array([x[0], y, PARTITION_TOP]), _X, -_Z, x[1] - x[0], PARTITION_TOP - beam_top)


def table_top() -> Sheet:
    return _horizontal("table", TABLE_X, TABLE_Y, TABLE_Z)


def table_patch(x: tuple[float, float], y: tuple[float, float]) -> Sheet:
    """A rectangle of the table top."""
    return _horizontal("table_patch", x, y, TABLE_Z)


# Metres per texel. The table is only measured for its colour: it is featureless and its sheen
# moves with the camera.
WRIST_RESOLUTION = {"table": 0.006, "bench": 0.003, "back": 0.003}
CARPET_TILE = 2.0  # metres covered by one repeat of the carpet texture


def overhead_sheet() -> Sheet:
    """The table plane as far as the overhead camera sees along it, and a little further.

    That camera does not move, so its whole static view -- table, the strip of floor behind it, the
    partition beside it -- is one photograph laid on the table plane: seen from the camera it is
    exact whatever lies beyond the table's edges.
    """
    return _horizontal("overhead_view", (-0.260, 0.800), (-0.900, 0.860), TABLE_Z + 0.0012)


OVERHEAD_RESOLUTION = 0.0012
