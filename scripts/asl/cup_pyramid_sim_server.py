"""Isaac Sim 5.1 side of the ASL (agentic-self-learning) adapter for the six-cup pyramid.

ASL's own runner drives RoboSimStudio. This server instead runs ``HCIS-CupPyramid-SingleArm-v0`` in Isaac Lab and
serves one client (``scripts/asl/episode_worker.py``, which runs the GaP graph) over a local socket. The simulation
only advances inside a command, so the graph's own computation (perception, planning) costs no simulated time.

What a command can return is the policy's view of the robot and nothing more:

* joint positions, the gripper opening and the tool-centre-point (TCP) pose, all measured on the robot;
* camera captures: RGB, depth (distance to the image plane, metres), intrinsics and the camera pose (calibration);
* the result of a motion: whether the TCP reached its target and how far it is from it.

Cup poses never leave this process. The verdict (``finish``) and the number of filled slots are for the harness:
the worker writes them to the batch results, which ASL shows to the agent only as success / failure under the
outcome-only feedback condition.

Episodes: an ASL episode id fixes the start state. Before the reset the env's reset count is set to the id, so the
cup layout is drawn from ``geometry.episode_seed(ASL_BASE_SEED, id, 0, ASL_SEED_OFFSET)`` whatever batch the episode
runs in, and the light comes from the same seed (uniform over the 3 x 3 light grid). Dev ids are 0-7, test ids
1000-1032 (``ASL_SPLITS`` in the worker).

Usage (inside scripts/sim_env.sh, .venv-sim):
    python scripts/asl/cup_pyramid_sim_server.py --port 47001 --authkey-file KEY --headless --enable_cameras
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--authkey-file", required=True)
parser.add_argument("--max-steps", type=int, default=7800, help="control steps per episode (130 s at 60 Hz)")
parser.add_argument("--render-every-step", action="store_true", help="render every control step (slower)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(vars(args)).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_mul  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from multiprocessing.connection import Listener  # noqa: E402

import leisaac  # noqa: E402,F401
import simulator.tasks  # noqa: E402,F401
from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine  # noqa: E402
from simulator.tasks.cup_pyramid.cup_pyramid_env_cfg import success_params  # noqa: E402
from simulator.tasks.cup_pyramid.geometry import (  # noqa: E402
    DEFAULT_TOLERANCES,
    LAYOUTS,
    light_grid_cells,
    sample_light_from_cells,
    settle_steps,
)
from simulator.tasks.cup_pyramid.mdp import filled_slots, pyramid_built, read_cup_state  # noqa: E402

TASK_ID = "HCIS-CupPyramid-SingleArm-v0"
# Start states of the ASL episodes: neither a recording seed (cfg.seed < 1000, offset 0) nor an evaluation one
# (offset geometry.EVAL_SEED_OFFSET = 2**62 + 2**31). The 2**30 term changes the low 32 bits the torch generator uses.
ASL_BASE_SEED = 7000
ASL_SEED_OFFSET = (1 << 61) + (1 << 30)
HAND_TO_TCP = 0.1034  # panda_hand origin -> point between the fingertips
OPEN, CLOSE = 1.0, -1.0
FINGER_OPEN = 0.04  # m per finger joint, fully open
CAMERAS = ("front", "wrist")
RESET_SETTLE_STEPS = 30  # the cups are dropped 2 mm at the reset; not counted in the episode's budget
STALL_DIST = 0.001  # m: a move that gets no closer to its target than this ...
STALL_STEPS = 60  # ... over this many steps has stalled


class EpisodeEnded(Exception):
    """The episode is over (success, or the step budget); the graph's further motion is refused."""


def _pose_dict(pos, quat) -> dict:
    p = [float(v) for v in pos]
    q = [float(v) for v in quat]
    return {"position": {"x": p[0], "y": p[1], "z": p[2]}, "rotation": {"w": q[0], "x": q[1], "y": q[2], "z": q[3]}}


def _slerp(q0: torch.Tensor, q1: torch.Tensor, t: float) -> torch.Tensor:
    d = float(torch.dot(q0, q1))
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / torch.linalg.norm(q)
    th = math.acos(max(-1.0, min(1.0, d)))
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)


class CupPyramidServer:
    def __init__(self, max_steps: int, render_every_step: bool) -> None:
        cfg = parse_env_cfg(TASK_ID, device="cuda:0", num_envs=1)
        cfg.use_joint_position_actions()  # same action space and robot settings as data collection
        cfg.seed = ASL_BASE_SEED
        cfg.episode_seed_offset = ASL_SEED_OFFSET
        cfg.recorders = None
        # This server decides when an episode ends (success, budget), so the env never auto-resets under the graph.
        cfg.terminations.success = None
        if hasattr(cfg.terminations, "time_out"):
            cfg.terminations.time_out = None
        cfg.episode_length_s = 10_000.0
        for cam in CAMERAS:
            getattr(cfg.scene, cam).data_types = ["rgb", "distance_to_image_plane"]
            # TiledCamera keeps its spawn pose unless asked: the wrist camera moves with the hand.
            getattr(cfg.scene, cam).update_latest_camera_pose = True
        self.render_every_step = render_every_step
        if not render_every_step:
            cfg.sim.render_interval = 30  # render every 0.5 s; a camera read renders on demand (a huge value hangs Kit)
        cfg.rerender_on_reset = True
        self._fix_seed_offset(cfg)
        self.cfg = cfg
        self.env = gym.make(TASK_ID, cfg=cfg).unwrapped
        for _ in range(20):  # warm the renderer before the first reset (see scripts/rollout.py)
            app.update()
        self.sm = CupStackingStateMachine()
        with torch.inference_mode():
            self.sm.setup(self.env)
        self.robot = self.env.scene["robot"]
        self.cups = list(cfg.tracked_object_names)
        self.success_params = success_params(self.cups, cfg.layout_name)
        self.need = settle_steps(DEFAULT_TOLERANCES.settle_time_s, self.env.step_dt)
        self.max_steps = int(max_steps)
        names = list(self.robot.data.joint_names)
        self.arm_ids = [names.index(f"panda_joint{i}") for i in range(1, 8)]
        self.finger_ids = [names.index(n) for n in names if "finger" in n]
        self.light_cells = [cell for _, cell in sorted(light_grid_cells().items())]
        self.episode = None

    @staticmethod
    def _fix_seed_offset(cfg) -> None:
        """Point the cup reset event at ASL_SEED_OFFSET (the event's params were bound in __post_init__)."""
        found = False
        for term in cfg.events.__dict__.values():
            params = getattr(term, "params", None)
            if isinstance(params, dict) and "seed_offset" in params and "cup_names" in params:
                params["seed_offset"] = int(cfg.episode_seed_offset)
                found = True
        if not found:
            raise RuntimeError("the cup reset event (seed_offset param) was not found in cfg.events")

    # ------------------------------------------------------------------ robot state
    def _hand(self):
        idx = self.sm._ee_body_idx
        return self.robot.data.body_pos_w[0, idx].clone(), self.robot.data.body_quat_w[0, idx].clone()

    def _tcp_from_hand(self, pos, quat):
        off = torch.tensor([0.0, 0.0, HAND_TO_TCP], device=pos.device, dtype=pos.dtype)
        return pos + quat_apply(quat.unsqueeze(0), off.unsqueeze(0))[0]

    def _hand_from_tcp(self, pos, quat):
        off = torch.tensor([0.0, 0.0, HAND_TO_TCP], device=pos.device, dtype=pos.dtype)
        return pos - quat_apply(quat.unsqueeze(0), off.unsqueeze(0))[0]

    def _gripper_fraction(self) -> float:
        f = self.robot.data.joint_pos[0, self.finger_ids]
        return float(max(0.0, min(1.0, float(f.mean()) / FINGER_OPEN)))

    def _state(self) -> dict:
        pos, quat = self._hand()
        tcp = self._tcp_from_hand(pos, quat)
        return {
            "step": self.episode["steps"],
            "steps_left": max(0, self.max_steps - self.episode["steps"]),
            "joint_positions": [float(v) for v in self.robot.data.joint_pos[0, self.arm_ids]],
            "gripper_open_fraction": self._gripper_fraction(),
            "tcp_pose": _pose_dict(tcp.tolist(), quat.tolist()),
        }

    # ------------------------------------------------------------------ stepping
    def _step(self, hand_pos, hand_quat, grip: float) -> None:
        ep = self.episode
        if ep is None:
            raise RuntimeError("no episode: call reset first")
        if ep["ended"]:
            raise EpisodeEnded(f"the episode has ended ({ep['close_kind']})")
        self.robot.write_joint_damping_to_sim(damping=10.0)  # the data-collection setting (see the code policy)
        g = torch.full((1, 1), grip, device=self.env.device)
        action = self.sm._joint_position_franka_action(
            self.env, hand_pos.reshape(1, 3), hand_quat.reshape(1, 4), g
        )
        with torch.inference_mode():
            self.env.step(action)
        ep["steps"] += 1
        ep["cmd"] = (hand_pos.clone(), hand_quat.clone(), grip)
        ok = bool(pyramid_built(self.env, **self.success_params)[0])
        ep["settle"] = ep["settle"] + 1 if ok else 0
        if ep["settle"] >= self.need:
            ep["ended"], ep["success"], ep["close_kind"] = True, True, "success"
        elif ep["steps"] >= self.max_steps:
            ep["ended"], ep["close_kind"] = True, "truncated"

    def _hold(self, steps: int, grip: float | None = None) -> None:
        pos, quat, g = self.episode["cmd"]
        for _ in range(int(steps)):
            self._step(pos, quat, g if grip is None else grip)
            if self.episode["ended"]:
                break

    # ------------------------------------------------------------------ commands
    def cmd_reset(self, episode_id: int) -> dict:
        env = self.env
        env._cup_pyramid_reset_count = [int(episode_id)]
        env._cup_pyramid_seeds = [0]
        with torch.inference_mode():
            env.reset()
        seed = int(env.cup_pyramid_episode_seed[0])
        intensity, temperature = self._set_light(seed)
        pos, quat = self._hand()
        self.episode = {"id": int(episode_id), "seed": seed, "steps": 0, "settle": 0, "ended": False,
                        "success": False, "close_kind": "", "cmd": (pos, quat, OPEN), "t0": time.time()}
        for _ in range(RESET_SETTLE_STEPS):
            self._step(pos, quat, OPEN)
        self.episode["steps"] = 0
        self.episode["settle"] = 0
        text = self.cfg.task_text(env, 0) if hasattr(self.cfg, "task_text") else self.cfg.task_description
        return {"seed": seed, "instruction": text, "light": [intensity, temperature]}

    def _set_light(self, seed: int):
        from simulator.utils.scene_factors import env_prims

        rng = random.Random(f"asl-cup-pyramid-light:{seed}")
        intensity, temperature = sample_light_from_cells(rng, self.light_cells)
        for prim in env_prims(self.env.scene, "light", [0])[:1]:
            prim.GetAttribute("inputs:intensity").Set(intensity)
            prim.GetAttribute("inputs:color").Set((0.75, 0.75, 0.75))
            prim.GetAttribute("inputs:enableColorTemperature").Set(True)
            prim.GetAttribute("inputs:colorTemperature").Set(temperature)
        return float(intensity), float(temperature)

    def cmd_state(self) -> dict:
        return self._state()

    def cmd_move(self, position, rotation=None, speed=0.25, tolerance=0.004, max_steps=600) -> dict:
        """Move the TCP in a straight line to ``position`` (world, m), turning the hand to ``rotation`` (w, x, y, z)
        on the way, at ``speed`` m/s; then wait until the TCP is within ``tolerance`` of the target."""
        dev = self.env.device
        _, _, grip = self.episode["cmd"]
        start_pos, start_quat = self._hand()  # from where the hand is, not from the last (maybe unreached) command
        target_quat = start_quat if rotation is None else torch.tensor(rotation, device=dev, dtype=start_quat.dtype)
        target_quat = target_quat / torch.linalg.norm(target_quat)
        target_tcp = torch.tensor(position, device=dev, dtype=start_pos.dtype)
        target_hand = self._hand_from_tcp(target_tcp, target_quat)
        speed = max(0.01, min(float(speed), 0.6))
        dist = float(torch.linalg.norm(target_hand - start_pos))
        ang = 2.0 * math.acos(min(1.0, abs(float(torch.dot(start_quat, target_quat)))))
        n = max(1, math.ceil(max(dist / (speed * self.env.step_dt), ang / (1.5 * self.env.step_dt))))
        budget = max(1, int(max_steps))
        used = 0
        for i in range(1, n + 1):
            if used >= budget:
                break
            t = i / n
            self._step(start_pos + (target_hand - start_pos) * t, _slerp(start_quat, target_quat, t), grip)
            used += 1
        stalled, best, best_step = False, float("inf"), used
        while used < budget:
            pos, quat = self._hand()
            gap = float(torch.linalg.norm(self._tcp_from_hand(pos, quat) - target_tcp))
            if gap < float(tolerance):
                break
            if gap < best - STALL_DIST:
                best, best_step = gap, used
            elif used - best_step >= STALL_STEPS:  # no longer closing in on the target: blocked or out of reach
                stalled = True
                break
            self._step(target_hand, target_quat, grip)
            used += 1
        pos, quat = self._hand()
        tcp = self._tcp_from_hand(pos, quat)
        err = float(torch.linalg.norm(tcp - target_tcp))
        rot_err = 2.0 * math.degrees(math.acos(min(1.0, abs(float(torch.dot(quat, target_quat))))))
        return {"reached": err < float(tolerance), "stalled": stalled, "position_error_m": err,
                "rotation_error_deg": rot_err, "steps": used, "tcp_pose": _pose_dict(tcp.tolist(), quat.tolist())}

    def cmd_gripper(self, close: bool, steps: int = 30) -> dict:
        self._hold(max(1, int(steps)), CLOSE if close else OPEN)
        pos, quat, _ = self.episode["cmd"]
        self.episode["cmd"] = (pos, quat, CLOSE if close else OPEN)
        return {"gripper_open_fraction": self._gripper_fraction(), "steps": int(steps)}

    def cmd_wait(self, steps: int) -> dict:
        self._hold(max(0, int(steps)))
        return {"steps": int(steps)}

    def cmd_camera(self, name: str) -> dict:
        if name not in CAMERAS:
            raise ValueError(f"unknown camera {name!r}; cameras: {list(CAMERAS)}")
        cam = self.env.scene[name]
        if not self.render_every_step:
            self.env.sim.render()
            cam.update(dt=0.0, force_recompute=True)
        data = cam.data
        rgb = data.output["rgb"][0, ..., :3].to("cpu").numpy().astype(np.uint8)
        depth = data.output["distance_to_image_plane"][0, ..., 0].to("cpu").numpy().astype(np.float32)
        depth[~np.isfinite(depth)] = 0.0
        K = data.intrinsic_matrices[0].to("cpu").numpy().astype(np.float64)
        pos = data.pos_w[0].to("cpu").numpy().astype(np.float64)
        q = data.quat_w_ros[0].to("cpu").numpy().astype(np.float64)  # (w, x, y, z), OpenCV: x right, y down, z forward
        w, x, y, z = q
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, pos
        return {"rgb": rgb, "depth_m": depth, "intrinsics": K, "pose": T, "width": int(rgb.shape[1]),
                "height": int(rgb.shape[0]), "step": self.episode["steps"]}

    def cmd_status(self) -> dict:
        ep = self.episode
        return {"ended": ep["ended"], "steps": ep["steps"]}

    def cmd_finish(self, settle_steps: int = 120) -> dict:
        """Harness only: hold the last command until success or ``settle_steps`` more steps, then the verdict."""
        ep = self.episode
        left = int(settle_steps)
        while not ep["ended"] and left > 0:
            self._step(*ep["cmd"])
            left -= 1
        filled, assignment = filled_slots(self.env, self.cups, self.cfg.layout_name)
        if not ep["ended"]:
            ep["close_kind"] = "policy_request"
        return {"success": bool(ep["success"]), "steps": ep["steps"], "close_kind": ep["close_kind"],
                "slots_filled": int(filled[0].sum()), "seed": ep["seed"], "wall_s": round(time.time() - ep["t0"], 1),
                "final": self._final_check(filled[0], assignment[0])}

    def _final_check(self, filled, assignment) -> dict:
        """Harness only: which part of the success check the final state passes (the policy never sees it)."""
        tol = DEFAULT_TOLERANCES
        layout = LAYOUTS[self.cfg.layout_name]
        s = read_cup_state(self.env, self.cups, tol)
        out = {"released": bool(s.released[0]), "max_tilt_deg": round(math.degrees(math.acos(
                   max(-1.0, min(1.0, float(s.up_z[0].min()))))), 2),
               "max_speed": round(float(s.speed[0].max()), 4), "held": int(s.held[0].sum())}
        if bool(filled.all()):
            pos = s.pos[0, :, :2]

            def d(a: int, b: int) -> float:
                return float(torch.linalg.norm(pos[int(assignment[a - 1])] - pos[int(assignment[b - 1])]))

            out["bottom_spacing_m"] = [round(d(a, b), 4) for a, b in layout.bottom_pairs]
            out["spacing_ok"] = all(tol.spacing_min <= v <= tol.spacing_max for v in out["bottom_spacing_m"])
            if layout.collinear is not None:
                e1, m, e2 = layout.collinear
                out["collinear_err_m"] = round(d(e1, m) + d(m, e2) - d(e1, e2), 4)
                out["collinear_ok"] = out["collinear_err_m"] <= tol.collinear_tol
        return out


def main() -> int:
    key = Path(args.authkey_file).read_bytes().strip()
    server = CupPyramidServer(args.max_steps, args.render_every_step)
    listener = Listener(("127.0.0.1", args.port), authkey=key)
    print(f"ASL_SIM_SERVER_READY port={args.port}", flush=True)
    conn = listener.accept()
    try:
        while True:
            try:
                cmd, kwargs = conn.recv()
            except EOFError:
                break
            if cmd == "close":
                conn.send(("ok", None))
                break
            fn = getattr(server, f"cmd_{cmd}", None)
            try:
                if fn is None:
                    raise ValueError(f"unknown command {cmd!r}")
                conn.send(("ok", fn(**kwargs)))
            except EpisodeEnded as exc:
                conn.send(("ended", str(exc)))
            except Exception as exc:  # noqa: BLE001 - every error goes back to the client
                traceback.print_exc()
                conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()
        listener.close()
        server.env.close()
        app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
