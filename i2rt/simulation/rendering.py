"""Render the simulated cameras the way the real ones deliver frames: 640x480, lens and all.

MuJoCo draws an ideal pinhole image. Each real camera adds a lens (radial distortion, and for the
fixed-focus wrist camera a depth of field), a sensor and ISP (blur, sharpening, noise, flicker) and
the recorder's resize to 640x480 and JPEG. ``CameraRenderer`` reproduces that chain: it renders the
pinhole image at a higher resolution on a canvas wide enough for the lens model, warps it through
the lens, and area-averages it down like the recorder does.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import cv2
import mujoco
import numpy as np

from i2rt.simulation import room, scene
from i2rt.simulation.cameras import PinholeCamera


def _on_mujoco_warning(message: str) -> None:
    """Pass MuJoCo's warnings on as Python warnings, instead of its default: a MUJOCO_LOG.TXT wherever you stand.

    One of them is dropped. Apple's OpenGL has no ARB_clip_control, so depth is rendered at ordinary
    precision there, and MuJoCo says so on every depth render. The depth is only used to blur what is
    out of focus, for which that is plenty.
    """
    if "ARB_clip_control" not in message:
        warnings.warn(message, RuntimeWarning, stacklevel=2)


mujoco.set_mju_user_warning(_on_mujoco_warning)


@dataclass
class ImageModel:
    """What a camera's lens, sensor and image pipeline do to the picture.

    Values per camera are measured from the recorded footage (``calibration/results/image_models.json``;
    the numbers and how each was measured are in the README).
    """

    blur_sigma: float = 0.0
    """Softness in pixels of the recorded image where it is in focus: lens, demosaicing and JPEG together."""
    focus_dioptre: float = 0.0
    """Where the lens is focused, as 1 / distance [1/m] (0: at infinity). Only used with ``defocus``."""
    defocus: float = 0.0
    """Extra blur [px of sigma] per dioptre away from the focus distance. The wrist camera's lens is
    fixed-focus: it is sharp across the room and soft on what the gripper is about to touch."""
    sharpen: float = 0.0
    """Strength of the camera's edge enhancement (unsharp mask, 1 px radius). Webcams sharpen their
    output; without it a render is softer than the footage."""
    noise_sigma: float = 0.0
    """Per-pixel noise in grey levels."""
    flicker: float = 0.0
    """Frame-to-frame random brightness variation (standard deviation of the gain), from mains-lit
    scenes seen through a short exposure."""
    jpeg_quality: int = 0
    """Pass each frame through JPEG at this quality, as the recorder does when it saves it (0: off)."""
    exposure_gain: float = 1.0
    """Overall brightness factor on top of everything else. 1 as calibrated; the environment's
    appearance randomisation varies it."""
    latency: float = 0.0
    """Seconds by which a frame is older than the joint state delivered with it (exposure, USB, decode).
    Applied by the environment, which hands out frames rendered that much earlier."""

    @classmethod
    def for_camera(cls, name: str) -> ImageModel:
        return cls(**scene.load_json("image_models.json", default={}).get(name, {}))


class CameraRenderer:
    """Renders one calibrated camera of a scene model."""

    def __init__(
        self,
        model: mujoco.MjModel,
        camera: PinholeCamera,
        supersample: int = 2,
        image_model: ImageModel | None = None,
        seed: int = 0,
        soft_shadows: bool = True,
        paints: dict[str, dict] | None = None,
    ) -> None:
        self.model = model
        self.camera = camera
        self.image_model = image_model or ImageModel.for_camera(camera.name)
        self.cam_id = model.camera(camera.name).id
        distorted = bool(camera.k1 or camera.k2)
        self.canvas = _canvas_for(camera) if distorted else 1.0
        self.render_w = round(camera.width * self.canvas * supersample)
        self.render_h = round(camera.height * self.canvas * supersample)
        camera.apply_to_model(model, self.cam_id, canvas_scale=self.canvas)
        self._renderer = mujoco.Renderer(model, self.render_h, self.render_w)
        self._maps = (
            camera.distortion_maps(self.render_w, self.render_h, self.canvas, out_scale=supersample)
            if distorted
            else None
        )
        self._option = mujoco.MjvOption()
        self._option.geomgroup[:] = 0
        for group in scene.CAMERA_GROUPS[camera.name]:
            self._option.geomgroup[group] = 1
        self._option.sitegroup[:] = 0
        self._rng = np.random.default_rng(seed)
        self._segmenter: mujoco.Renderer | None = None
        self._small_renderer: mujoco.Renderer | None = None
        self._small_maps: tuple | None = None
        self.soft_shadows = soft_shadows
        lighting = scene.lighting_parameters()
        self.shadow_blur = lighting["shadow_blur"]  # width (sigma) of a shadow's soft edge on the table [m]
        self.shadow_strength = lighting["shadow_strength"]
        self.sheen = TableSheen.for_camera(model, camera)
        self._shadow_renderer = (
            mujoco.Renderer(model, max(self.render_h // 4, 120), max(self.render_w // 4, 160))
            if soft_shadows
            else None
        )
        # Each real camera has its own colour response and exposure, so paints are calibrated per
        # camera and swapped in before drawing: the station's own, and ``paints`` for what a task adds.
        colours = {**scene.load_json("appearance.json", default={}).get(camera.name, {}), **(paints or {})}
        self._material_ids = np.array(
            [model.material(name).id for name in colours if _has_material(model, name)], dtype=int
        )
        self._material_rgba = np.array(
            [colours[name]["rgba"] for name in colours if _has_material(model, name)], dtype=float
        ).reshape(-1, 4)
        self._material_gloss = np.array(
            [
                [colours[name].get("specular", 0.0), colours[name].get("shininess", 0.0)]
                for name in colours
                if _has_material(model, name)
            ],
            dtype=float,
        ).reshape(-1, 2)
        self._calibrated_rgba = self._material_rgba.copy()

    @contextmanager
    def _camera_colours(self) -> Iterator[None]:
        """This camera's paints in the model while it draws, then back to what was there.

        The model is shared: the other camera draws from it with its own paints, and so does the
        interactive viewer, whose colours would otherwise follow whichever camera drew last.
        """
        ids = self._material_ids
        model = self.model
        before = model.mat_rgba[ids].copy(), model.mat_specular[ids].copy(), model.mat_shininess[ids].copy()
        model.mat_rgba[ids] = self._material_rgba
        model.mat_specular[ids] = self._material_gloss[:, 0]
        model.mat_shininess[ids] = self._material_gloss[:, 1]
        try:
            yield
        finally:
            model.mat_rgba[ids], model.mat_specular[ids], model.mat_shininess[ids] = before

    def render(self, data: mujoco.MjData, effects: bool = True, noise: bool = True) -> np.ndarray:
        """RGB uint8 image (height, width, 3) of the scene in ``data``, as the real camera would record it.

        ``effects`` applies the camera's image model; ``noise`` its random parts (sensor noise and
        flicker), which calibration turns off to compare like with like.
        """
        with self._camera_colours():
            self._renderer.update_scene(data, camera=self.cam_id, scene_option=self._option)
            self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            image = self._renderer.render()
            if self.soft_shadows:
                image = self._shade(image, data)
        if self._maps is not None:
            image = cv2.remap(image, self._maps[0], self._maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        image = cv2.resize(image, (self.camera.width, self.camera.height), interpolation=cv2.INTER_AREA)
        if self.sheen is not None:
            image = self.sheen.apply(image, data, self.shows(data, self.sheen.table_geom))
        if effects and self.image_model.defocus > 0:
            image = self._defocus(image, data)
        return self._apply_image_model(image, noise) if effects else image

    def _shade(self, image: np.ndarray, data: mujoco.MjData) -> np.ndarray:
        """Darken ``image`` (the pinhole render) with soft shadows."""
        ratio = cv2.resize(self.shadow_ratio(data), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        return np.clip(image.astype(np.float32) * ratio[..., None], 0, 255).astype(np.uint8)

    def shadow_ratio(self, data: mujoco.MjData) -> np.ndarray:
        """How much of its light each pixel of the pinhole render keeps (1: unshaded), at a quarter of its size.

        MuJoCo's shadow maps have hard, blocky edges, nothing like the soft shadows a room's lights
        cast. So the picture itself is drawn unshadowed, and shadow is added as a separate layer: a
        small render with and without shadows gives how much each pixel is darkened, and that ratio
        is blurred to a penumbra.
        """
        # Every light of the cluster casts its shadow here, whatever the interactive viewer has switched off.
        casting = self.model.light_castshadow.copy()
        self.model.light_castshadow[:] = True
        with self._camera_colours():
            self._shadow_renderer.update_scene(data, camera=self.cam_id, scene_option=self._option)
        self.model.light_castshadow[:] = casting
        self._shadow_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        shadowed = self._shadow_renderer.render().astype(np.float32).mean(axis=2)
        self._shadow_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        lit = self._shadow_renderer.render().astype(np.float32).mean(axis=2)
        ratio = np.clip((shadowed + 4.0) / (lit + 4.0), 0.0, 1.0)
        # A soft edge has a width on the table, not in the picture: a camera close to the table sees it wider.
        forward = -data.cam_xmat[self.cam_id].reshape(3, 3)[:, 2]
        distance = (data.cam_xpos[self.cam_id][2] - room.TABLE_Z) / max(-forward[2], 0.3)
        blur = self.shadow_blur * self.camera.fx / float(np.clip(distance, 0.12, 3.0))  # px of the recorded image
        ratio = cv2.GaussianBlur(ratio, (0, 0), max(blur, 2.0) * ratio.shape[1] / self.camera.width / self.canvas)
        return 1.0 - self.shadow_strength * (1.0 - ratio)

    def _small(self, data: mujoco.MjData) -> mujoco.Renderer:
        """A renderer at half the recorded size, for the per-pixel maps the picture is touched up with."""
        if self._small_renderer is None:
            width, height = round(self.camera.width * self.canvas / 2), round(self.camera.height * self.canvas / 2)
            self._small_renderer = mujoco.Renderer(self.model, height, width)
            self._small_maps = self.camera.distortion_maps(width, height, self.canvas, out_scale=0.5)
        self._small_renderer.update_scene(data, camera=self.cam_id, scene_option=self._option)
        return self._small_renderer

    def render_depth(self, data: mujoco.MjData) -> np.ndarray:
        """Distance along the optical axis [m] of what each recorded pixel shows, at half the recorded size."""
        small = self._small(data)
        small.enable_depth_rendering()
        depth = small.render()
        small.disable_depth_rendering()
        return cv2.remap(
            depth, self._small_maps[0], self._small_maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    def shows(self, data: mujoco.MjData, geom: int) -> np.ndarray:
        """How much of each recorded pixel shows ``geom`` (0..1), at half the recorded size."""
        small = self._small(data)
        small.enable_segmentation_rendering()
        seg = small.render()
        small.disable_segmentation_rendering()
        shown = ((seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] == geom)).astype(np.float32)
        return cv2.remap(shown, self._small_maps[0], self._small_maps[1], cv2.INTER_LINEAR, borderValue=0)

    def _defocus(self, image: np.ndarray, data: mujoco.MjData) -> np.ndarray:
        """Blur each pixel by how far what it shows lies from the lens's focus distance.

        The blur of a fixed-focus lens grows with the dioptre distance |1/d - 1/d_focus|. The picture
        is blurred at a few fixed strengths and each pixel takes its own mix of the two nearest ones.
        """
        im = self.image_model
        depth = np.maximum(self.render_depth(data), 0.02)
        sigma = im.defocus * np.abs(1.0 / depth - im.focus_dioptre)
        sigma = cv2.resize(
            cv2.GaussianBlur(sigma, (0, 0), 1.5), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR
        )
        levels = np.array([0.0, 0.8, 1.6, 2.6, 4.0, 6.0, 9.0])
        sigma = np.clip(sigma, 0.0, levels[-1] - 1e-3)
        source = image.astype(np.float32)
        out = np.zeros_like(source)
        upper = np.searchsorted(levels, sigma, side="right")
        # Pixels by the pair of strengths they lie between, [i]: levels i - 1 and i. As positions in
        # the flattened picture: picking a quarter of a million pixels out one index at a time is
        # what this step would otherwise spend most of its time on.
        width = upper.shape[1]
        pixels = [np.flatnonzero(upper.ravel() == i) for i in range(len(levels))]
        # Each strength is computed once, and only over the part of the picture that uses it: the
        # strong ones are for the fingers, a small part, and cost the most.
        blurred: dict[int, tuple[np.ndarray, int, int]] = {0: (source, 0, 0)}

        def at(level: int, where: np.ndarray) -> np.ndarray:
            """The picture blurred at ``levels[level]``, at the given pixels."""
            if level not in blurred:
                users = [pixels[i] for i in (level, level + 1) if i < len(levels) and len(pixels[i])]
                reach = int(4 * levels[level]) + 2  # further than the blur's kernel does
                top = max(min(int(w[0]) for w in users) // width - reach, 0)
                bottom = max(int(w[-1]) for w in users) // width + reach + 1
                left = max(min(int((w % width).min()) for w in users) - reach, 0)
                right = max(int((w % width).max()) for w in users) + reach + 1
                blurred[level] = (
                    cv2.GaussianBlur(source[top:bottom, left:right], (0, 0), float(levels[level])),
                    top,
                    left,
                )
            picture, top, left = blurred[level]
            inside = (where // width - top) * picture.shape[1] + (where % width - left)
            return picture.reshape(-1, 3).take(inside, axis=0)

        flat_sigma, flat_out = sigma.ravel(), out.reshape(-1, 3)
        for i in range(1, len(levels)):
            where = pixels[i]
            if not len(where):
                continue
            # Blur widths add in quadrature, so the mix is linear in sigma squared.
            mix = ((flat_sigma[where] ** 2 - levels[i - 1] ** 2) / (levels[i] ** 2 - levels[i - 1] ** 2))[:, None]
            flat_out[where] = at(i - 1, where) * (1 - mix) + at(i, where) * mix
        return np.clip(out, 0, 255).astype(np.uint8)

    def randomize(
        self,
        rng: np.random.Generator | None,
        shift: float = 0.004,
        tilt: float = 0.01,
        colour: float = 0.06,
        exposure: float = 0.06,
    ) -> None:
        """Perturb this camera's pose, paints and exposure a little; ``rng=None`` restores the calibration.

        ``shift`` [m] and ``tilt`` [rad] bound the camera's displacement and rotation, ``colour`` the
        relative change of each paint channel, ``exposure`` that of overall brightness.
        """
        camera = PinholeCamera(**{**self.camera.__dict__})
        self._material_rgba = self._calibrated_rgba.copy()
        self.image_model.exposure_gain = 1.0
        if rng is not None:
            camera.pos = (np.asarray(camera.pos) + rng.uniform(-shift, shift, 3)).tolist()
            twist = np.zeros(4)
            axis = rng.normal(size=3)
            mujoco.mju_axisAngle2Quat(twist, axis / np.linalg.norm(axis), rng.uniform(-tilt, tilt))
            turned = np.zeros(4)
            mujoco.mju_mulQuat(turned, np.asarray(camera.quat, dtype=float), twist)
            camera.quat = turned.tolist()
            self._material_rgba[:, :3] *= 1.0 + rng.uniform(-colour, colour, self._material_rgba[:, :3].shape)
            self.image_model.exposure_gain = float(1.0 + rng.uniform(-exposure, exposure))
        camera.apply_to_model(self.model, self.cam_id, canvas_scale=self.canvas)

    def render_segmentation(self, data: mujoco.MjData, size: tuple[int, int] | None = None) -> np.ndarray:
        """Geom id per pixel (-1 where nothing is drawn), at the recorded size or at ``size`` (width, height)."""
        if self._segmenter is None:
            self._segmenter = mujoco.Renderer(self.model, self.render_h, self.render_w)
            self._segmenter.enable_segmentation_rendering()
        self._segmenter.update_scene(data, camera=self.cam_id, scene_option=self._option)
        seg = self._segmenter.render()
        ids = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1).astype(np.float32)
        if self._maps is not None:
            ids = cv2.remap(ids, self._maps[0], self._maps[1], cv2.INTER_NEAREST, borderValue=-1)
        target = size or (self.camera.width, self.camera.height)
        return cv2.resize(ids, target, interpolation=cv2.INTER_NEAREST).astype(np.int32)

    def _apply_image_model(self, image: np.ndarray, noise: bool) -> np.ndarray:
        im = self.image_model
        out = image.astype(np.float32)
        gain = im.exposure_gain
        if noise and im.flicker > 0:
            gain *= 1.0 + im.flicker * float(self._rng.standard_normal())
        if gain != 1.0:
            out *= gain
        if im.blur_sigma > 0:
            out = cv2.GaussianBlur(out, (0, 0), im.blur_sigma)
        if im.sharpen > 0:
            out += im.sharpen * (out - cv2.GaussianBlur(out, (0, 0), 1.0))
        if noise and im.noise_sigma > 0:
            out += self._rng.normal(0.0, im.noise_sigma, out.shape).astype(np.float32)
        frame = np.clip(out, 0, 255).astype(np.uint8)
        if im.jpeg_quality > 0:  # as the recorder saves it: a BGR JPEG
            encoded = cv2.imencode(".jpg", frame[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, im.jpeg_quality])[1]
            frame = np.ascontiguousarray(cv2.imdecode(encoded, cv2.IMREAD_COLOR)[..., ::-1])
        return frame

    def close(self) -> None:
        self._renderer.close()
        for extra in (self._segmenter, self._shadow_renderer, self._small_renderer):
            if extra is not None:
                extra.close()


SHEEN_CENTRE = np.array([0.40, 0.0])  # the point of the table the ceiling is looked at from [m, world x and y]


def ceiling_coordinates(origin: np.ndarray, rays: np.ndarray, inverse_height: float, size: int) -> np.ndarray:
    """Where lines of sight end up overhead after mirroring off the table, as (N, 2) coordinates into a sheen map.

    ``origin`` is the camera's position (one for all, or one per ray) and ``rays`` (N, 3) the unit
    world directions of its lines of sight. Each is followed to the table and mirrored there. What the table reflects along it is
    whatever hangs overhead in that direction; ``inverse_height`` [1/m] says how close (0: so far
    away that only the direction matters; 0.5: a ceiling 2 m above the table, so that the same lamp
    is seen in a different direction from the far end of the table). The map is indexed by the
    horizontal components of the direction from the table's centre to that point overhead.
    """
    down = np.minimum(rays[:, 2], -1e-3)
    reach = (room.TABLE_Z - origin[..., 2]) / down
    spot = origin[..., :2] + rays[:, :2] * reach[:, None] - SHEEN_CENTRE
    rise = -down
    toward = np.column_stack([rays[:, :2] + spot * (rise * inverse_height)[:, None], rise])
    toward /= np.linalg.norm(toward, axis=1, keepdims=True)
    return (toward[:, :2] + 1.0) * (0.5 * (size - 1))


class TableSheen:
    """The glossy table's view-dependent highlight, added to a camera's table pixels.

    The table top mirrors a blurred image of the ceiling, and that highlight slides across the
    table as the camera moves, so no paint or texture can carry it. ``calibration/sheen.py``
    measured it instead: how much brighter or darker than its plain paint the table looks, by where
    a line of sight ends up overhead after bouncing off it. Here that is looked up for every pixel
    and added wherever the pixel shows the table.
    """

    GRID = (64, 48)  # the highlight is smooth: evaluate it on a coarse grid of pixels and scale up

    def __init__(
        self, model: mujoco.MjModel, camera: PinholeCamera, sheen_map: np.ndarray, inverse_height: float
    ) -> None:
        self.map = np.ascontiguousarray(sheen_map, dtype=np.float32)
        self.inverse_height = float(inverse_height)
        self.table_geom = model.geom("table").id
        self.cam_id = model.camera(camera.name).id
        self.rays_cv = camera_rays(camera, *self.GRID)

    @classmethod
    def for_camera(cls, model: mujoco.MjModel, camera: PinholeCamera) -> TableSheen | None:
        path = scene.ASSETS / f"{camera.name}_table_sheen.npz"
        if not path.is_file() or mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table") < 0:
            return None
        stored = np.load(path)
        return cls(model, camera, stored["sheen"], float(stored["inverse_height"]))

    def apply(self, image: np.ndarray, data: mujoco.MjData, on_table: np.ndarray) -> np.ndarray:
        rays = self.rays_cv @ camera_to_world(data, self.cam_id).T
        at = ceiling_coordinates(data.cam_xpos[self.cam_id], rays, self.inverse_height, self.map.shape[0])
        at = at.astype(np.float32).reshape(self.GRID[1], self.GRID[0], 2)
        sheen = cv2.remap(self.map, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        size = (image.shape[1], image.shape[0])
        sheen = cv2.resize(sheen, size, interpolation=cv2.INTER_CUBIC)
        on_table = cv2.resize(on_table, size, interpolation=cv2.INTER_LINEAR)
        return np.clip(image.astype(np.float32) + sheen * on_table[..., None], 0, 255).astype(np.uint8)


def camera_rays(camera: PinholeCamera, columns: int, rows: int) -> np.ndarray:
    """Unit lines of sight (rows * columns, 3), in the OpenCV camera frame, of a grid of pixels spread over the image."""
    gx, gy = np.meshgrid(
        (np.arange(columns) + 0.5) * camera.width / columns - 0.5,
        (np.arange(rows) + 0.5) * camera.height / rows - 0.5,
    )
    pixels = np.stack([gx, gy], axis=-1).reshape(-1, 1, 2)
    normalised = cv2.undistortPoints(pixels, camera.K, camera.dist_coeffs).reshape(-1, 2)
    rays = np.hstack([normalised, np.ones((len(normalised), 1))])
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def camera_to_world(data: mujoco.MjData, cam_id: int) -> np.ndarray:
    """Rotation taking OpenCV camera-frame directions (+Z forward, +Y down) to the world."""
    # MuJoCo's camera frame looks down -Z with +Y up.
    return data.cam_xmat[cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])


def _canvas_for(camera: PinholeCamera) -> float:
    """How much wider than the recorded image the pinhole render must be for this lens.

    A barrel-distorting lens records, at its borders, light from outside the pinhole frame of the same
    focal length. Undistorting the image border says how far outside.
    """
    xs = np.linspace(0, camera.width - 1, 9)
    ys = np.linspace(0, camera.height - 1, 9)
    border = np.array(
        [[x, y] for x in xs for y in (0, camera.height - 1)] + [[x, y] for y in ys for x in (0, camera.width - 1)]
    )
    ideal = cv2.undistortPoints(border.reshape(-1, 1, 2).astype(np.float64), camera.K, camera.dist_coeffs).reshape(
        -1, 2
    )
    reach_x = np.abs(ideal[:, 0] * camera.fx).max() / max(camera.cx, camera.width - 1 - camera.cx)
    reach_y = np.abs(ideal[:, 1] * camera.fy).max() / max(camera.cy, camera.height - 1 - camera.cy)
    return float(max(1.0, reach_x, reach_y) * 1.03 + 0.02)


def _has_material(model: mujoco.MjModel, name: str) -> bool:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name) >= 0


def make_renderers(
    model: mujoco.MjModel,
    supersample: int = 2,
    cameras: tuple[str, ...] = ("overhead", "right_wrist"),
    paints: dict[str, dict[str, dict]] | None = None,
) -> dict[str, CameraRenderer]:
    """One renderer per calibrated camera, keyed by the dataset's camera names.

    ``paints`` are a task's: per camera, the paint of each material it added (``Task.paints``).
    """
    calibrated = scene.load_cameras()
    paints = paints or {}
    return {name: CameraRenderer(model, calibrated[name], supersample, paints=paints.get(name)) for name in cameras}
