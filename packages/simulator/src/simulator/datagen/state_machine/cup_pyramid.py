"""Code policy for the cup pyramid tasks: stack scattered cups into a 3-2-1 (six cups) or 2-1 (three cups) pyramid.

The policy is written as a short program over a small primitive API, in the spirit of Code as Policies,
with no language model at run time:

* perception: :meth:`get_cup_poses` reads the cup poses from the simulator;
* motion: :meth:`move_to`, :meth:`hold`, :meth:`pick` and :meth:`place_at` are Python generators that
  yield one end-effector command (hand position, gripper) per control step;
* the program (:meth:`program`) fills the slots of the task's layout (``geometry.LAYOUTS``, chosen by
  ``env.cfg.layout_name``) in slot order, picks the nearest free cup for each slot (or, when the cfg sets
  ``pick_order``, the next free cup of that fixed colour order; ``geometry.choose_next_cup``), and places the upper
  cups at the measured midpoint of the cups that carry them. Slots that are already filled when the
  program starts (perturbed-start evaluation) are kept and built upon.

Each yielded hand target goes through the same damped-least-squares IK as the Entry Level state
machines (inherited from :class:`CupStackingStateMachine`), so the recorded actions are the 8-D
joint-position + gripper actions of the rollout contract. The hand always points down with the fingers
closing along world y, i.e. across the pyramid row, so open fingers never touch a neighbouring cup.

The policy runs one env (``--num_envs 1``): every primitive waits for the arm to converge, so envs would
drift out of step. An episode is aborted (and not saved) when a placement misses, a cup tips over, or the
finished pyramid does not stay put, released, for the success term's settle time within 3 s.

All randomness of an episode (the wrist yaw jitter) comes from a private generator seeded with the
episode seed of the reset (``env.cup_pyramid_episode_seed``), so a run with the same ``--seed`` repeats
the same episodes.
"""

from __future__ import annotations

import math
import os
from collections.abc import Generator

import torch
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz

from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine
from simulator.tasks.cup_pyramid.cup_pyramid_env_cfg import success_params
from simulator.tasks.cup_pyramid.geometry import (
    CUP_HEIGHT,
    DEFAULT_TOLERANCES,
    LAYOUTS,
    TABLE_Z,
    Slot,
    choose_next_cup,
    make_generator,
    settle_steps,
)
from simulator.tasks.cup_pyramid.mdp import filled_slots, pyramid_built

OPEN, CLOSE = 1.0, -1.0

# panda_hand origin -> point between the fingertips (Isaac Lab's ee_frame offset)
_HAND_TO_TCP = 0.1034
# grasp with the fingertips this far below the cup's closed top (where the cup is ~6.1 cm wide)
_GRASP_DEPTH = 0.040
_GRASP_PRESS = 0.008  # keep pushing the hand this much lower while closing: the taper pushes the fingers up
_ARM_DAMPING = 10.0  # same arm damping the Entry Level state machines use while collecting
_HOVER_CLEARANCE = 0.07  # hand above its grasp height before descending
_LIFT_HAND_Z = 1.17  # hand height after a pick (world z); stays below the wall cabinets (z 1.545)
_CARRY_CLEARANCE = 0.035  # carried cup's mouth above the highest placed cup while travelling
_RELEASE_GAP = 0.004  # held cup's rim this far above its support when the fingers open (no pressing)
_ALIGN_ITERS = 6  # closed-loop xyz corrections of the held cup at release height
_ALIGN_TOL = 0.0015
# When the fingers open the cup shifts by about J * (cup - hand) in xy: along the finger axis (world y) it snaps
# back under the hand. Least-squares fit over 49 releases (resid std 1.4 mm in y, 0.7 mm in x); in the wrist mode
# _choose_yaw now always picks, 18 test releases left a residual of -1.1 +- 2.2 mm (y) / +0.2 +- 1.4 mm (x).
_RELEASE_GAIN = (-0.12, -0.90)
_RETREAT = 0.10

_FAST = 0.0060  # m per step (0.36 m/s at 60 Hz)
_SLOW = 0.0030
_FINE = 0.0015
_TOL = 0.004  # convergence tolerance of a move (m)
_LOOSE = 0.015  # tolerance for pass-through waypoints (lift / travel), so they don't wait to converge
_MAX_SETTLE_STEPS = 90
_FINAL_SETTLE_TIMEOUT_S = 3.0  # the finished pyramid must pass the settle check within this time

_YAW_JITTER = 0.12  # rad, drawn once per episode for diversity
# XOR-ed into the episode seed so the jitter stream is not the same stream the reset drew the start state from.
_YAW_SEED_SALT = 0x5EED_CAFE
_MAX_PLACE_ERROR = 0.012  # m, xy error that aborts the episode
_MAX_TILT_COS = math.cos(math.radians(30.0))
_MAX_EPISODE_STEPS = 7200  # also capped at the task's episode length (4200 steps for the three-cup task)


class CupPyramidCodePolicy(CupStackingStateMachine):
    """Programmatic pick-and-place policy that builds the cup pyramid of the task's layout."""

    def __init__(self) -> None:
        super().__init__()
        self._env = None
        self._program: Generator | None = None
        self._cmd_pos: torch.Tensor | None = None  # last commanded hand position (world)
        self._cmd_grip: float = OPEN
        self._yaw: float | None = None
        self._steps = 0
        self._finished = False
        self._failed = False
        self._built = False  # all cups placed; only the back-off and the settle check remain
        self._success = False  # the settle check passed
        self.fail_reason = ""
        self.in_hand: str | None = None
        self._cups: list[str] = []
        self._layout = None
        self._success_params: dict = {}
        self._budget = _MAX_EPISODE_STEPS
        self._pick_order: tuple[str, ...] | None = None

    # ------------------------------------------------------------------ StateMachineBase interface
    def setup(self, env) -> None:
        if env.num_envs != 1:
            raise ValueError("CupPyramidCodePolicy runs one env at a time; use --num_envs 1.")
        super().setup(env)
        self._env = env
        self._cups = list(env.cfg.tracked_object_names)
        self._layout = LAYOUTS[getattr(env.cfg, "layout_name", "pyramid6")]
        if len(self._cups) != self._layout.num_slots:
            raise ValueError(f"{len(self._cups)} cups for the {self._layout.num_slots}-slot layout {self._layout.name}.")
        self._success_params = success_params(self._cups, self._layout.name)
        order = getattr(env.cfg, "pick_order", None)
        if order is not None and sorted(order) != sorted(self._cups):
            raise ValueError(f"pick_order {list(order)} must list each of the cups {self._cups} once.")
        self._pick_order = None if order is None else tuple(order)
        self._budget = min(_MAX_EPISODE_STEPS, int(env.max_episode_length))

    def reset(self) -> None:
        super().reset()
        self._program = None
        self._cmd_pos = None
        self._cmd_grip = OPEN
        self._yaw = None
        self._steps = 0
        self._finished = False
        self._failed = False
        self._built = False
        self._success = False
        self.fail_reason = ""
        self.in_hand = None

    def pre_step(self, env) -> None:
        """Abort the episode when a cup that is not in the hand tips over or leaves the counter."""
        if self._episode_done or self._program is None:
            return
        for name, (pos, up_z) in self.get_cup_poses(env, with_tilt=True).items():
            if name == self.in_hand:
                continue
            if up_z < _MAX_TILT_COS or pos[2] < TABLE_Z - 0.05:
                self._fail(f"{name} tipped over or fell (up_z={up_z:.2f}, z={pos[2]:.3f})")
                return

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        robot.write_joint_damping_to_sim(damping=_ARM_DAMPING)
        if self._program is None:
            self._cmd_pos = self._ee_pos_w(robot)[0].clone()
            self._yaw = self._choose_yaw(env)
            self._program = self.program(env)
        if not self._finished and not self._failed:
            try:
                self._cmd_pos, self._cmd_grip = next(self._program)
            except StopIteration:
                self._finished = True
        return self._action(env, self._cmd_pos, self._cmd_grip)

    def advance(self) -> None:
        if self._episode_done:
            return
        self._steps += 1
        if self._finished or self._failed:
            self._episode_done = True
        elif self._steps >= self._budget and not self._built:
            self._fail("step budget exhausted")

    def success_mask(self, env) -> torch.Tensor:
        """The result of the program's final settle check (the success term's rule); False after an abort."""
        return torch.full((env.num_envs,), self._success and not self._failed, dtype=torch.bool, device=env.device)

    def check_success(self, env) -> bool:
        return bool(self.success_mask(env).all().item())

    # ------------------------------------------------------------------ perception primitive
    def get_cup_poses(self, env, with_tilt: bool = False) -> dict:
        """World positions of all cups ({name: (3,) tensor}); with ``with_tilt`` also the z of each cup's axis."""
        poses = {}
        for name in self._cups:
            data = env.scene[name].data
            pos = data.root_pos_w[0].clone()
            if with_tilt:
                axis = torch.tensor([[0.0, 0.0, 1.0]], device=pos.device, dtype=pos.dtype)
                up_z = float(quat_apply(data.root_quat_w[:1], axis)[0, 2])
                poses[name] = (pos, up_z)
            else:
                poses[name] = pos
        return poses

    def hand_pos(self, env) -> torch.Tensor:
        return self._ee_pos_w(env.scene["robot"])[0].clone()

    # ------------------------------------------------------------------ motion primitives
    def move_to(self, env, target, grip: float, speed: float = _FAST, tol: float = _TOL):
        """Move the hand in a straight line to ``target`` at ``speed`` m/step, then wait until it is within ``tol``."""
        target = torch.as_tensor(target, dtype=self._cmd_pos.dtype, device=self._cmd_pos.device)
        start = self._cmd_pos.clone()
        n = max(1, math.ceil(float(torch.linalg.norm(target - start)) / speed))
        for i in range(1, n + 1):
            yield start + (target - start) * (i / n), grip
        for _ in range(_MAX_SETTLE_STEPS):
            if float(torch.linalg.norm(self.hand_pos(env) - target)) < tol:
                break
            yield target, grip

    def hold(self, grip: float, steps: int):
        for _ in range(steps):
            yield self._cmd_pos.clone(), grip

    def pick(self, env, cup: str):
        """Grasp ``cup`` across its closed top and lift it to the travel height. Returns hand - cup offset."""
        pos = self.get_cup_poses(env)[cup]
        grasp_z = pos[2] + CUP_HEIGHT - _GRASP_DEPTH + _HAND_TO_TCP
        here = self.hand_pos(env)
        if here[2] < _LIFT_HAND_Z - 0.01:  # leave the previous spot vertically
            yield from self.move_to(env, (here[0], here[1], _LIFT_HAND_Z), OPEN, tol=_LOOSE)
        yield from self.move_to(env, (pos[0], pos[1], max(grasp_z + _HOVER_CLEARANCE, _LIFT_HAND_Z)), OPEN)
        yield from self.move_to(env, (pos[0], pos[1], grasp_z), OPEN, speed=_SLOW, tol=0.003)
        self._debug(env, f"{cup}_1_at_grasp", cup)
        press = (pos[0], pos[1], grasp_z - _GRASP_PRESS)
        for i in range(30):
            if i % 5 == 4:
                self._debug(env, f"{cup}_2_closing{i:02d}", cup)
            yield torch.as_tensor(press, dtype=self._cmd_pos.dtype, device=self._cmd_pos.device), CLOSE
        self._debug(env, f"{cup}_2_closed", cup)
        self.in_hand = cup
        yield from self.move_to(env, (pos[0], pos[1], _LIFT_HAND_Z), CLOSE, speed=_SLOW, tol=_LOOSE)
        self._debug(env, f"{cup}_3_lifted", cup)
        lifted = self.get_cup_poses(env)[cup]
        if lifted[2] < TABLE_Z + 0.05:
            self._fail(f"{cup} was not lifted (z={lifted[2]:.3f})")
            return None
        return self.hand_pos(env) - lifted

    def predicted_release(self, env, cup: str) -> torch.Tensor:
        """Where the held ``cup`` will end up (xy) once the fingers open, from the cup's offset to the hand."""
        pos, hand = self.get_cup_poses(env)[cup], self.hand_pos(env)
        gain = torch.tensor(_RELEASE_GAIN, device=pos.device, dtype=pos.dtype)
        return pos[:2] + gain * (pos[:2] - hand[:2])

    def place_at(self, env, cup: str, target, offset: torch.Tensor, structure_top: float):
        """Put the held ``cup`` with its root (mouth centre) at ``target`` and let go.

        Closed loop: just above its support the hand is servoed until the cup's *predicted* resting xy (see
        ``predicted_release``) is on target and the measured cup is ``_RELEASE_GAP`` above its support.
        """
        target = torch.as_tensor(target, dtype=offset.dtype, device=offset.device)
        travel_z = max(_LIFT_HAND_Z, structure_top + _CARRY_CLEARANCE + float(offset[2]))
        here = self.hand_pos(env)
        if here[2] < travel_z - 0.01:
            yield from self.move_to(env, (here[0], here[1], travel_z), CLOSE, tol=_LOOSE)
        above = target + offset
        release_z = above[2] + _RELEASE_GAP
        yield from self.move_to(env, (above[0], above[1], travel_z), CLOSE)
        yield from self.move_to(env, (above[0], above[1], release_z + 0.03), CLOSE, speed=_SLOW, tol=0.003)
        yield from self.move_to(env, (above[0], above[1], release_z + 0.01), CLOSE, speed=_FINE, tol=0.006)
        # The arm sags under the cup's weight by a pose-dependent few mm, so servo on measurements, not commands.
        cmd = torch.stack([above[0], above[1], release_z + 0.01])
        it = 0
        for it in range(_ALIGN_ITERS):
            err = torch.cat([target[:2] - self.predicted_release(env, cup),
                             (target[2:] + _RELEASE_GAP) - self.get_cup_poses(env)[cup][2:]])
            if float(torch.linalg.norm(err[:2])) < _ALIGN_TOL and abs(float(err[2])) < _ALIGN_TOL:
                break
            cmd = cmd + err
            # the sag keeps the hand a few mm off its command, so wait a fixed time instead of for convergence
            yield from self.move_to(env, cmd, CLOSE, speed=_FINE, tol=0.006)
            yield from self.hold(CLOSE, 12)
        self._debug(env, f"{cup}_4_before_release iters={it} target={[round(float(v), 4) for v in target]}", cup)
        yield from self.hold(OPEN, 20)
        self._debug(env, f"{cup}_5_released", cup)
        self.in_hand = None
        yield from self.move_to(env, (cmd[0], cmd[1], float(cmd[2]) + _RETREAT), OPEN, speed=_SLOW, tol=_LOOSE)
        yield from self.hold(OPEN, 12)  # let it settle before measuring

    # ------------------------------------------------------------------ the program
    def program(self, env):
        origin = env.scene.env_origins[0]
        dev, dt = origin.device, origin.dtype
        layout = self._layout

        # Slots that are already filled (perturbed start): keep their cups and continue from there.
        filled, assignment = filled_slots(env, self._cups, layout.name)
        in_slot: dict[int, str] = {
            slot.index: self._cups[int(assignment[0, k])] for k, slot in enumerate(layout.slots) if bool(filled[0, k])
        }
        if in_slot:
            print(f"[code-policy] already in place: {', '.join(f'slot {i}: {c}' for i, c in sorted(in_slot.items()))}")
        free = [c for c in self._cups if c not in in_slot.values()]

        def measured(index: int) -> torch.Tensor:
            return self.get_cup_poses(env)[in_slot[index]]

        def target_for(slot: Slot) -> torch.Tensor:
            if slot.supports:  # upper cup: one level above the measured midpoint of the cups that carry it
                mid = (measured(slot.supports[0]) + measured(slot.supports[1])) / 2.0
                return torch.stack([mid[0], mid[1], mid[2] + CUP_HEIGHT])
            if slot.between is not None:  # bottom centre: between where the two end cups actually are
                return (measured(slot.between[0]) + measured(slot.between[1])) / 2.0
            return torch.tensor(slot.nominal, device=dev, dtype=dt) + origin  # bottom end: its nominal slot

        def next_cup(target):
            poses = self.get_cup_poses(env)
            dist = {n: float(torch.linalg.norm(poses[n][:2] - target[:2])) for n in free}
            return choose_next_cup(free, dist, self._pick_order)

        def build(slot: Slot):
            target = target_for(slot)
            cup = next_cup(target)
            free.remove(cup)
            offset = yield from self.pick(env, cup)
            if offset is None:
                return False
            # Measure the supports again: in the perturbed start they were dropped 2 mm onto the counter at the
            # reset and have only settled by now.
            target = target_for(slot)
            poses = self.get_cup_poses(env)
            top = max([TABLE_Z + origin[2].item()] + [float(poses[c][2]) + CUP_HEIGHT for c in in_slot.values()])
            yield from self.place_at(env, cup, target, offset, top)
            got = self.get_cup_poses(env)[cup]
            err = float(torch.linalg.norm(got[:2] - target[:2]))
            print(f"[code-policy] slot {slot.index}: {cup} -> level {slot.level} at ({float(target[0]):.3f}, {float(target[1]):.3f}), "
                  f"xy error {err * 100:.2f} cm (dx {float(got[0] - target[0]) * 100:+.2f}, "
                  f"dy {float(got[1] - target[1]) * 100:+.2f}), z {float(got[2]):.3f}, step {self._steps}, q7 {self._q7(env):+.2f}")
            if err > _MAX_PLACE_ERROR or abs(float(got[2] - target[2])) > 0.012:
                self._fail(f"{cup} landed {err * 100:.1f} cm from slot {slot.index} (z={float(got[2]):.3f})")
                return False
            in_slot[slot.index] = cup
            return True

        # Slot order = build order: bottom ends at their nominal slots, then (six cups) the bottom centre
        # between them, then each upper cup on the measured midpoint of its two supports.
        for slot in layout.slots:
            if slot.index in in_slot:
                continue
            ok = yield from build(slot)
            if not ok:
                return
        self._built = True
        # Back off towards the robot.
        here = self.hand_pos(env)
        yield from self.move_to(env, (here[0], here[1] - 0.15, here[2] + 0.05), OPEN, speed=_SLOW)
        # Settle: finish once the pyramid stands, released, for the success term's settle time in a row.
        need = settle_steps(DEFAULT_TOLERANCES.settle_time_s, env.step_dt)
        count = 0
        for _ in range(math.ceil(_FINAL_SETTLE_TIMEOUT_S / env.step_dt)):
            yield self._cmd_pos.clone(), OPEN
            count = count + 1 if bool(pyramid_built(env, **self._success_params)[0]) else 0
            if count >= need:
                self._success = True
                return
        self._fail(f"the pyramid did not hold still for {DEFAULT_TOLERANCES.settle_time_s:.1f} s within {_FINAL_SETTLE_TIMEOUT_S:.0f} s")

    # ------------------------------------------------------------------ helpers
    def _debug(self, env, tag: str, cup: str | None = None) -> None:
        """With CUP_PYRAMID_DEBUG=<dir>: print hand / finger / cup state and save both camera images."""
        out = os.environ.get("CUP_PYRAMID_DEBUG")
        if not out:
            return
        robot = env.scene["robot"]
        names = list(robot.data.joint_names)
        fingers = [float(robot.data.joint_pos[0, names.index(n)]) for n in names if "finger" in n]
        hand = self.hand_pos(env).tolist()
        msg = f"[debug] step {self._steps} {tag}: hand={[round(v, 4) for v in hand]} fingers={[round(f, 4) for f in fingers]}"
        msg += f" cmd={[round(float(v), 4) for v in self._cmd_pos]}"
        bnames = list(robot.data.body_names)
        bpos = robot.data.body_pos_w[0]
        msg += " bodies=" + ",".join(f"{n}:{float(bpos[i, 2]):.4f}" for i, n in enumerate(bnames) if "finger" in n or n == "panda_hand")
        if cup is not None:
            msg += f" cup={[round(float(v), 4) for v in self.get_cup_poses(env)[cup]]}"
        print(msg, flush=True)
        if not os.environ.get("CUP_PYRAMID_DEBUG_IMAGES"):
            return
        try:
            from PIL import Image

            os.makedirs(out, exist_ok=True)
            for cam in ("front", "wrist"):
                rgb = env.scene[cam].data.output["rgb"][0, ..., :3].to("cpu").numpy()
                Image.fromarray(rgb).save(os.path.join(out, f"{self._steps:05d}_{tag}_{cam}.png"))
        except Exception as exc:  # debugging aid only
            print(f"[debug] image save failed: {exc}")

    def _q7(self, env) -> float:
        robot = env.scene["robot"]
        return float(robot.data.joint_pos[0, list(robot.data.joint_names).index("panda_joint7")])

    def _fail(self, reason: str) -> None:
        if not self._failed:
            print(f"[code-policy] abort: {reason}")
        self._failed = True
        self.fail_reason = reason

    def _choose_yaw(self, env) -> float:
        """Hand yaw (roll pi, pitch 0) that closes the fingers along world y.

        Yaw 0 and pi grasp equally well, but they put joint 7 about pi apart. With the hand pointing down,
        joint 7's axis points along world -z, so a yaw change d moves q7 by -d. Take the base whose predicted q7
        is nearest the middle of the joint range (decided *before* the jitter), so every demo uses the same wrist
        mode and stays clear of the joint limit (from the rest pose: q7 ~ -0.8 rather than ~ +2.4).

        The jitter comes from a generator seeded with the episode seed, not from the global RNG.
        """
        robot = env.scene["robot"]
        heading = float(self._current_hand_heading_yaw_w(robot)[0])
        names = list(robot.data.joint_names)
        j7 = names.index("panda_joint7")
        q7 = float(robot.data.joint_pos[0, j7])
        q7_mid = 0.0  # panda_joint7 range is symmetric, +-2.8973

        def wrap(a: float) -> float:
            return math.atan2(math.sin(a), math.cos(a))

        base = min((0.0, math.pi), key=lambda b: abs(q7 - wrap(b - heading) - q7_mid))
        seeds = getattr(env, "cup_pyramid_episode_seed", None)
        seed = int(seeds[0]) if seeds is not None else 0
        gen = make_generator(seed ^ _YAW_SEED_SALT)
        jitter = float(torch.empty(1).uniform_(-_YAW_JITTER, _YAW_JITTER, generator=gen))
        return heading + wrap(base - heading) + jitter

    def _action(self, env, pos_w: torch.Tensor, grip: float) -> torch.Tensor:
        robot = env.scene["robot"]
        dtype = robot.data.root_quat_w.dtype
        one = torch.ones(1, device=env.device, dtype=dtype)
        quat_w = quat_from_euler_xyz(one * math.pi, one * 0.0, one * self._yaw)
        grip_t = torch.full((1, 1), grip, device=env.device, dtype=dtype)
        return self._joint_position_franka_action(env, pos_w.reshape(1, 3).to(dtype), quat_w, grip_t)
