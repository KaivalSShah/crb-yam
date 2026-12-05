"""Serve a trained LeRobot policy from a machine with a fast GPU, for ``run_policy --server``.

The robot's own computer keeps the arm, the cameras and every control (start/stop, speed limit);
this process only turns one observation into one chunk of actions. It loads the checkpoint once and
then answers requests until it is stopped, so restarting the robot side costs nothing.

It opens no network port. It listens on a socket file only its own user can open (other accounts
on a shared machine cannot reach it), and the robot's computer reaches that file through SSH -- one
command there starts the server and forwards a local port to it (Ctrl+C in that terminal stops both)::

    ssh -t -L 8765:/home/<user>/.i2rt_policy_server.sock <user>@<gpu machine> \\
        'cd ~/crb-yam && CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m i2rt.robot_learning.policy_server \\
            --policy-path <checkpoint>/pretrained_model'

and then, on the robot's computer::

    python -m i2rt.robot_learning.run_policy --server localhost:8765 --channel <follower channel>

Requires LeRobot on the serving machine. A message, either way, is an 8-byte length followed by a
NumPy ``.npz`` archive (never pickled data): the request holds the joints, the task and the two
camera frames as JPEGs; the reply holds the actions, or an error.
"""

import io
import os
import socket
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tyro

STATE_KEY = "observation.state"
IMAGE_PREFIX = "observation.images."
JPEG_QUALITY = 95  # what the demonstrations' frames were saved with
MAX_MESSAGE_BYTES = 64 * 1024 * 1024


@dataclass
class Args:
    policy_path: str
    """Checkpoint folder (the ``pretrained_model`` directory ``lerobot-train`` writes) or a Hub repo id."""
    socket_path: Path = Path.home() / ".i2rt_policy_server.sock"
    """Socket file to listen on. Created readable and writable by this user only."""
    device: str = "auto"
    """``cuda``, ``mps`` or ``cpu``; ``auto`` picks the first available."""
    num_inference_steps: int | None = None
    """Denoising passes per chunk, for flow-matching policies such as pi0.5. Left out: the checkpoint's own."""


def send_message(connection: socket.socket, arrays: dict[str, np.ndarray]) -> None:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    payload = buffer.getvalue()
    connection.sendall(struct.pack(">Q", len(payload)) + payload)


def _receive_exactly(connection: socket.socket, count: int) -> bytes:
    chunks = []
    while count > 0:
        chunk = connection.recv(min(count, 1 << 20))
        if not chunk:
            raise ConnectionError("the other side closed the connection")
        chunks.append(chunk)
        count -= len(chunk)
    return b"".join(chunks)


def receive_message(connection: socket.socket) -> dict[str, np.ndarray]:
    (length,) = struct.unpack(">Q", _receive_exactly(connection, 8))
    if length > MAX_MESSAGE_BYTES:
        raise ConnectionError(f"message of {length} bytes is larger than this protocol allows")
    with np.load(io.BytesIO(_receive_exactly(connection, length)), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


class RemotePolicy:
    """The robot side: ``observation -> action``, with each chunk of actions predicted by a ``policy_server``.

    Used like the local policy wrapper: ``reset()`` drops whatever is left of the current chunk, and a
    call returns the next action, asking the server for a new chunk when there is none left. A server
    that does not answer within ``timeout`` seconds, or a dropped connection, raises ``ConnectionError``.
    """

    def __init__(self, address: str, task: str, n_action_steps: int | None = None, timeout: float = 3.0) -> None:
        host, _, port = address.rpartition(":")
        if not host or not port.isdigit():
            raise SystemExit(f"--server takes host:port (for example localhost:8765), not '{address}'")
        self._address = (host, int(port))
        self._timeout = timeout
        self._connection: socket.socket | None = None
        self.task = task
        self.n_action_steps = n_action_steps
        self._queue: list[np.ndarray] = []
        self.last_round_trip = 0.0  # seconds: the whole request, as the robot side waited for it
        self.last_inference = 0.0  # seconds: the part of it the server spent predicting

    def reset(self) -> None:
        self._queue = []

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def predict_chunk(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        """The whole chunk the policy predicts from ``observation`` (images: HWC uint8 RGB), one row per step."""
        request = {"task": np.array(self.task)}
        for key, value in observation.items():
            if key.startswith(IMAGE_PREFIX):
                ok, encoded = cv2.imencode(
                    ".jpg", cv2.cvtColor(value, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
                )
                if not ok:
                    raise ValueError(f"could not JPEG-encode {key}")
                request[key] = encoded
            else:
                request[key] = np.asarray(value, dtype=np.float32)
        start = time.monotonic()
        try:
            if self._connection is None:
                self._connection = socket.create_connection(self._address, timeout=self._timeout)
                self._connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            send_message(self._connection, request)
            reply = receive_message(self._connection)
        except OSError as error:  # refused, reset, timed out: the next request starts a fresh connection
            self.close()
            raise ConnectionError(
                f"policy server at {self._address[0]}:{self._address[1]}: {type(error).__name__}: {error}"
            ) from error
        self.last_round_trip = time.monotonic() - start
        if "error" in reply:
            raise RuntimeError(f"policy server failed: {reply['error']}")
        self.last_inference = float(reply["seconds"])
        if self.n_action_steps is None:
            self.n_action_steps = int(reply["n_action_steps"])
        return reply["actions"].astype(np.float64)

    def __call__(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        if not self._queue:
            chunk = self.predict_chunk(observation)
            self._queue = list(chunk[: self.n_action_steps])
        return self._queue.pop(0)


def main(args: Args) -> None:
    try:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    except ImportError as error:
        raise SystemExit(f"LeRobot is not installed ({error}). Run: uv pip install lerobot") from error

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading {args.policy_path} on {device} ...", flush=True)
    config = PreTrainedConfig.from_pretrained(args.policy_path)
    config.device = device
    if args.num_inference_steps is not None:
        if not hasattr(config, "num_inference_steps"):
            raise SystemExit(f"--num-inference-steps does not apply to a {config.type} policy")
        config.num_inference_steps = args.num_inference_steps
    policy = get_policy_class(config.type).from_pretrained(args.policy_path, config=config)
    policy.to(device).eval()
    preprocess, postprocess = make_pre_post_processors(
        config, pretrained_path=args.policy_path, preprocessor_overrides={"device_processor": {"device": device}}
    )
    n_action_steps = int(getattr(config, "n_action_steps", 1))

    def predict(request: dict[str, np.ndarray]) -> np.ndarray:
        batch: dict = {"task": [str(request["task"])]}
        for key, value in request.items():
            if key.startswith(IMAGE_PREFIX):
                image = cv2.imdecode(value, cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"{key} is not a decodable JPEG")
                rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                # HWC uint8 -> 1CHW float in [0, 1], as LeRobot datasets deliver images
                batch[key] = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0
            elif key != "task":
                batch[key] = torch.from_numpy(np.asarray(value, dtype=np.float32))[None]
        with torch.inference_mode():
            actions = postprocess(policy.predict_action_chunk(preprocess(batch)))
        return actions[0].to("cpu").float().numpy()

    args.socket_path.unlink(missing_ok=True)  # left behind by a server that was killed
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    previous_mask = os.umask(0o177)  # the file is created with this user's read/write permission and no one else's
    try:
        listener.bind(str(args.socket_path))
    finally:
        os.umask(previous_mask)
    listener.listen(1)
    try:
        print(f"Ready: serving on {args.socket_path} (Ctrl+C stops).", flush=True)
        while True:
            connection, _ = listener.accept()
            print("Robot side connected.", flush=True)
            served, total = 0, 0.0
            with connection:
                while True:
                    try:
                        request = receive_message(connection)
                    except (ConnectionError, OSError):
                        break
                    start = time.monotonic()
                    try:
                        actions = predict(request)
                        seconds = time.monotonic() - start
                        reply = {
                            "actions": actions,
                            "seconds": np.array(seconds),
                            "n_action_steps": np.array(n_action_steps),
                        }
                        served, total = served + 1, total + seconds
                    except Exception as error:  # told to the robot side, which stops its policy; keep serving
                        print(f"Request failed: {type(error).__name__}: {error}", flush=True)
                        reply = {"error": np.array(f"{type(error).__name__}: {error}")}
                    try:
                        send_message(connection, reply)
                    except OSError:
                        break
            average = f", {total / served:.3f} s per chunk on average" if served else ""
            print(f"Robot side disconnected after {served} chunk(s){average}.", flush=True)

    except KeyboardInterrupt:
        pass
    finally:
        listener.close()
        args.socket_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
