"""The tools an ASL cup-pyramid policy may call, and their implementations over the sim server.

Every tool reads the robot's own sensors (joints, gripper, cameras) or runs a model on an image; none reads a cup's
pose from the simulator. ``TOOL_SPECS`` is the single source for ``tools.json`` (what the agent reads as TOOLS.md and
what ASL's check enforces) and for the registry the episode worker builds.

Run ``python cup_tools.py tools.json`` (ASL venv) to write the tools file.
"""

from __future__ import annotations

import json
import math
import sys
import time
import threading
from typing import Any

import numpy as np

# name, summary, [(param, required)], returns
TOOL_SPECS: list[tuple[str, str, list[tuple[str, bool]], str]] = [
    ("robot.get_state", "Measured robot state: arm joints, gripper opening, TCP pose, steps used and left.", [],
     "{step, steps_left, joint_positions[7] (rad), gripper_open_fraction (0 closed, 1 open), "
     "tcp_pose: {position: {x, y, z}, rotation: {w, x, y, z}}} in the world frame, metres"),
    ("robot.get_ee_pose", "The TCP (point between the fingertips) pose in the world frame.", [],
     "{pose: {position: {x, y, z}, rotation: {w, x, y, z}}}"),
    ("robot.get_gripper", "The gripper opening as a fraction (0 closed, 1 fully open = 8 cm between the fingers).", [],
     "{position: fraction}"),
    ("robot.grasp_frame", "A hand orientation pointing straight down whose fingers close along a world heading.",
     [("close_heading_deg", False)],
     "{rotation: {w, x, y, z}, rotation_flipped: {w, x, y, z}}. close_heading_deg is the world heading (degrees "
     "from +x towards +y) the jaws close along, default 0. rotation is the one of the two equivalent hand "
     "orientations that is nearer the hand's current one; rotation_flipped is the other (180 deg about z)"),
    ("robot.move_to_pose", "Move the TCP along a straight line to a world pose (IK), then wait until it settles.",
     [("pose", True), ("speed", False), ("tolerance", False), ("max_steps", False)],
     "{reached, stalled, position_error_m, rotation_error_deg, steps, tcp_pose}. pose is {position: {x, y, z}, rotation: "
     "{w, x, y, z}}; without rotation the hand keeps its orientation. speed m/s (default 0.25, max 0.6), "
     "tolerance m (default 0.004), max_steps caps the control steps of this call (default 600). The gripper "
     "keeps its last command. Starts from where the hand is. stalled is true when the hand stopped short of "
     "the target (blocked by something, or out of reach) and the call gave up early. Does not raise when the "
     "target is not reached: check reached"),
    ("robot.open_gripper", "Open the gripper and hold the arm still.", [("steps", False)],
     "{gripper_open_fraction, steps}; steps control steps (default 30, 0.5 s)"),
    ("robot.close_gripper", "Close the gripper and hold the arm still.", [("steps", False)],
     "{gripper_open_fraction, steps}; steps control steps (default 30). A closed gripper holding a cup stays "
     "partly open"),
    ("robot.wait", "Hold the arm and the gripper as they are for a number of control steps.", [("steps", True)],
     "{steps}"),
    ("camera.list", "The cameras and their image sizes.", [], "{cameras: [{name, width, height, mount}]}"),
    ("camera.capture", "One RGB-D capture with its calibration.", [("camera", True)],
     "{rgb: uint8 [H, W, 3], depth_m: float32 [H, W] (distance to the image plane, 0 where unknown), intrinsics: "
     "[3, 3], pose: [4, 4] camera-to-world (OpenCV axes: x right, y down, z forward), width, height, step}"),
    ("sam3.segment_text", "Text-prompted instance segmentation (SAM3): one mask per instance, best first.",
     [("image", True), ("query", True), ("max_results", False), ("threshold", False), ("mask_threshold", False)],
     "{masks: [uint8 [H, W]], scores: [float], boxes: [[x0, y0, x1, y1]]}; image is RGB uint8 [H, W, 3], query a "
     "noun phrase (e.g. 'red cup'), threshold the score floor (default 0.3)"),
    ("geometry.deproject", "Back-project depth pixels to world points with a camera's calibration.",
     [("depth_m", True), ("intrinsics", True), ("pose", True), ("mask", False), ("stride", False)],
     "{points: float [N, 3] world xyz, pixels: int [N, 2] (u, v)}; only pixels with depth > 0 (and inside mask "
     "when given); stride subsamples pixels"),
]

CAMERA_MOUNTS = {"front": "fixed, beside the counter, looking along it", "wrist": "on the hand, looking along the fingers"}


def write_tools_json(path: str) -> None:
    tools = [
        {"name": n, "summary": s, "params": [{"name": p, "required": r} for p, r in params], "returns": ret}
        for n, s, params, ret in TOOL_SPECS
    ]
    with open(path, "w") as f:
        json.dump({"tools": tools}, f, indent=1)
        f.write("\n")


class EpisodeEnded(RuntimeError):
    """The simulator ended the episode (success or step budget); no more motion is accepted."""


class SimClient:
    """The worker's connection to cup_pyramid_sim_server.py."""

    def __init__(self, conn) -> None:
        self.conn = conn
        self.lock = threading.Lock()

    def call(self, cmd: str, **kwargs: Any) -> Any:
        with self.lock:
            self.conn.send((cmd, kwargs))
            status, value = self.conn.recv()
        if status == "ok":
            return value
        if status == "ended":
            raise EpisodeEnded(value)
        raise RuntimeError(value)


class EpisodeView:
    """One episode's handle on the sim: refuses every call once the episode is closed, so a graph thread that
    outlived its episode (wall timeout) cannot move the robot in the next one."""

    def __init__(self, sim: SimClient) -> None:
        self.sim = sim
        self.open = True

    def call(self, cmd: str, **kwargs: Any) -> Any:
        if not self.open:
            raise EpisodeEnded("the episode has ended")
        return self.sim.call(cmd, **kwargs)

    def close(self) -> None:
        self.open = False


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def _down_quat(yaw: float):
    """Euler (roll pi, pitch 0, yaw) as (w, x, y, z): the hand pointing down, turned by yaw about world z."""
    qz = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    qx = (0.0, 1.0, 0.0, 0.0)  # roll pi
    return _quat_mul(qz, qx)


def _q(d: dict):
    return (float(d["w"]), float(d["x"]), float(d["y"]), float(d["z"]))


def _qd(q) -> dict:
    return {"w": float(q[0]), "x": float(q[1]), "y": float(q[2]), "z": float(q[3])}


def _as_array(value, dtype=None) -> np.ndarray:
    arr = np.asarray(value)
    return arr.astype(dtype) if dtype is not None else arr


class Sam3:
    """SAM3 through transformers (facebook/sam3, cached; HF_HUB_OFFLINE)."""

    def __init__(self) -> None:
        self._model = None
        self._processor = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                import torch
                import transformers

                device = "cuda" if torch.cuda.is_available() else "cpu"
                self._processor = transformers.Sam3Processor.from_pretrained("facebook/sam3")
                model = transformers.Sam3Model.from_pretrained(
                    "facebook/sam3", dtype=torch.bfloat16 if device == "cuda" else torch.float32
                )
                self._model = model.to(device).eval()
                self._device = device
        return self._model, self._processor

    def segment(self, image, query: str, max_results: int = 0, threshold: float = 0.3, mask_threshold: float = 0.5):
        import torch
        from PIL import Image

        img = np.ascontiguousarray(_as_array(image, np.uint8))
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"sam3.segment_text expects RGB uint8 [H, W, 3], got {img.shape}")
        if not str(query).strip():
            raise ValueError("sam3.segment_text needs a non-empty query")
        model, processor = self._load()
        inputs = processor(images=[Image.fromarray(img)], text=[str(query)], return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = model(**inputs)
        res = processor.post_process_instance_segmentation(
            outputs, threshold=float(threshold), mask_threshold=float(mask_threshold),
            target_sizes=[(img.shape[0], img.shape[1])],
        )[0]
        scores = res.get("scores")
        if scores is None or len(scores) == 0:
            return {"masks": [], "scores": [], "boxes": []}
        order = torch.argsort(scores.float(), descending=True)
        if max_results and int(max_results) > 0:
            order = order[: int(max_results)]
        masks = res["masks"][order].to("cpu").numpy().astype(np.uint8)
        boxes = res["boxes"][order].float().to("cpu").numpy().tolist()
        return {"masks": [m for m in masks], "scores": [float(s) for s in scores[order].float().cpu()],
                "boxes": [[float(v) for v in b] for b in boxes]}


def build_registry(sim: SimClient, sam3: Sam3, timer=None):
    """A fresh GaP ToolRegistry with every tool of TOOL_SPECS. ``timer(name, t_start, seconds)``, when given, is
    called after every tool call (harness-side timing; the policy never sees it)."""
    from gap_core.tools import ToolRegistry

    reg = ToolRegistry()
    summaries = {n: s for n, s, _, _ in TOOL_SPECS}

    def get_state() -> dict:
        return sim.call("state")

    def get_ee_pose() -> dict:
        return {"pose": sim.call("state")["tcp_pose"]}

    def get_gripper() -> dict:
        return {"position": sim.call("state")["gripper_open_fraction"]}

    def grasp_frame(close_heading_deg: float = 0.0) -> dict:
        yaw = math.radians(float(close_heading_deg)) + math.pi / 2  # fingers close along the hand's y axis
        a, b = _down_quat(yaw), _down_quat(yaw + math.pi)
        cur = _q(sim.call("state")["tcp_pose"]["rotation"])
        da, db = abs(sum(x * y for x, y in zip(a, cur))), abs(sum(x * y for x, y in zip(b, cur)))
        near, far = (a, b) if da >= db else (b, a)
        return {"rotation": _qd(near), "rotation_flipped": _qd(far)}

    def move_to_pose(pose: dict, speed: float = 0.25, tolerance: float = 0.004, max_steps: int = 600) -> dict:
        if not isinstance(pose, dict) or "position" not in pose:
            raise ValueError("pose must be {position: {x, y, z}, rotation: {w, x, y, z}} (rotation optional)")
        p = pose["position"]
        position = [float(p["x"]), float(p["y"]), float(p["z"])]
        rotation = list(_q(pose["rotation"])) if pose.get("rotation") is not None else None
        if any(not math.isfinite(v) for v in position + (rotation or [])):
            raise ValueError(f"pose has a non-finite value: {pose}")
        return sim.call("move", position=position, rotation=rotation, speed=float(speed),
                        tolerance=float(tolerance), max_steps=int(max_steps))

    def open_gripper(steps: int = 30) -> dict:
        return sim.call("gripper", close=False, steps=int(steps))

    def close_gripper(steps: int = 30) -> dict:
        return sim.call("gripper", close=True, steps=int(steps))

    def wait(steps: int) -> dict:
        return sim.call("wait", steps=int(steps))

    def camera_list() -> dict:
        return {"cameras": [{"name": n, "width": 640, "height": 480, "mount": m} for n, m in CAMERA_MOUNTS.items()]}

    def camera_capture(camera: str) -> dict:
        return sim.call("camera", name=str(camera))

    def segment_text(image, query: str, max_results: int = 0, threshold: float = 0.3, mask_threshold: float = 0.5):
        return sam3.segment(image, query, max_results, threshold, mask_threshold)

    def deproject(depth_m, intrinsics, pose, mask=None, stride: int = 1) -> dict:
        depth = _as_array(depth_m, np.float64)
        K = _as_array(intrinsics, np.float64).reshape(3, 3)
        T = _as_array(pose, np.float64).reshape(4, 4)
        s = max(1, int(stride))
        v, u = np.mgrid[0 : depth.shape[0] : s, 0 : depth.shape[1] : s]
        d = depth[::s, ::s]
        keep = d > 0
        if mask is not None:
            keep &= _as_array(mask)[::s, ::s].astype(bool)
        u, v, d = u[keep], v[keep], d[keep]
        x = (u - K[0, 2]) / K[0, 0] * d
        y = (v - K[1, 2]) / K[1, 1] * d
        pts_c = np.stack([x, y, d, np.ones_like(d)], axis=1)
        pts_w = (T @ pts_c.T).T[:, :3]
        return {"points": pts_w, "pixels": np.stack([u, v], axis=1).astype(np.int64)}

    fns = {
        "robot.get_state": get_state, "robot.get_ee_pose": get_ee_pose, "robot.get_gripper": get_gripper,
        "robot.grasp_frame": grasp_frame, "robot.move_to_pose": move_to_pose, "robot.open_gripper": open_gripper,
        "robot.close_gripper": close_gripper, "robot.wait": wait, "camera.list": camera_list,
        "camera.capture": camera_capture, "sam3.segment_text": segment_text, "geometry.deproject": deproject,
    }
    assert set(fns) == set(summaries), set(fns) ^ set(summaries)
    for name, fn in fns.items():
        if timer is not None:
            fn = _timed(name, fn, timer)
        reg.register_callable(name, fn, summary=summaries[name], requires_ctx=False)
    return reg


def _timed(name: str, fn, timer):
    """``fn`` with the same signature (GaP reads it), reporting its wall time to ``timer``."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        try:
            return fn(*args, **kwargs)
        finally:
            try:
                timer(name, t0, time.time() - t0)
            except Exception:  # noqa: BLE001 - timing must never break a tool call
                pass

    return wrapper


if __name__ == "__main__":
    write_tools_json(sys.argv[1])
