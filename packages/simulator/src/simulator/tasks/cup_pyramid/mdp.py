"""Isaac Lab terms of the cup pyramid tasks: cup state, success check and start-state resets.

The geometry and the per-slot logic live in ``geometry.py`` (no Isaac Lab); this module only reads the
simulator state into tensors and writes the start poses.

Reproducibility: every reset draws from a private CPU ``torch.Generator`` per env and episode, seeded with
``geometry.episode_seed(cfg.seed, reset_count, env_id, seed_offset)``, where ``seed_offset`` is the cfg's
``episode_seed_offset`` (0 for recording, ``geometry.EVAL_SEED_OFFSET`` for evaluation).
``env._cup_pyramid_reset_count[env_id]`` counts the resets of each env from 0 and
``env.cup_pyramid_episode_seed`` (CPU LongTensor, one per env) keeps the seed of the episode that is
running, for the code policy (wrist jitter) and the dataset column ``factor.episode_seed``. The global torch / numpy / random state is never used, so the start states of a
run depend only on ``--seed`` and the reset count, not on the policy or other events.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg

from .geometry import (
    DEFAULT_TOLERANCES,
    LAYOUTS,
    Tolerances,
    episode_seed,
    gripper_released,
    held_mask,
    make_generator,
    pyramid_ok,
    sample_light_from_cells,
    sample_perturbed_start,
    sample_prebuilt_start,
    sample_scatter_xy,
    settle_steps,
    slots_filled,
    up_z_from_quat,
)

HAND_BODY = "panda_hand"


@dataclass
class CupState:
    """Cup and gripper state of some envs, in the shapes ``geometry.slots_filled`` expects."""

    pos: torch.Tensor  # (N, C, 3) env-local roots
    up_z: torch.Tensor  # (N, C)
    speed: torch.Tensor  # (N, C)
    held: torch.Tensor  # (N, C) bool
    released: torch.Tensor  # (N,) bool: every finger joint >= min_finger_opening


def read_cup_state(env, cup_names, tol: Tolerances = DEFAULT_TOLERANCES, env_ids=None) -> CupState:
    """Read the cups and the gripper of ``env_ids`` (default: all envs; an int selects one env).

    ``held`` and ``released`` come from ``geometry.held_mask`` / ``geometry.gripper_released`` (pure
    functions, unit-tested), fed with the finger joints and the ``panda_hand`` body position.
    """
    sel = slice(env_ids, env_ids + 1) if isinstance(env_ids, int) else (slice(None) if env_ids is None else env_ids)
    origins = env.scene.env_origins[sel]
    pos = torch.stack([env.scene[n].data.root_pos_w[sel] for n in cup_names], dim=1) - origins[:, None, :]
    quat = torch.stack([env.scene[n].data.root_quat_w[sel] for n in cup_names], dim=1)
    vel = torch.stack([env.scene[n].data.root_lin_vel_w[sel] for n in cup_names], dim=1)

    robot = env.scene["robot"]
    finger_ids = [i for i, n in enumerate(robot.data.joint_names) if "finger" in n]
    fingers = robot.data.joint_pos[sel][:, finger_ids]
    hand = robot.data.body_pos_w[sel, list(robot.data.body_names).index(HAND_BODY)] - origins
    return CupState(
        pos=pos,
        up_z=up_z_from_quat(quat),
        speed=torch.linalg.norm(vel, dim=-1),
        held=held_mask(pos, hand, fingers, tol),
        released=gripper_released(fingers, tol),
    )


def filled_slots(env, cup_names, layout: str, tol: Tolerances = DEFAULT_TOLERANCES, env_ids=None):
    """``geometry.slots_filled`` on the current state: (filled, assignment), each (N, n_slots)."""
    s = read_cup_state(env, cup_names, tol, env_ids)
    return slots_filled(s.pos, s.up_z, s.speed, s.held, LAYOUTS[layout], tol)


def pyramid_built(env, cup_names, layout: str, tolerances: dict | None = None) -> torch.Tensor:
    """(num_envs,) bool, stateless: the pyramid stands (``geometry.pyramid_ok``) and the gripper is open.

    A one-off check without the settle time; the code policy counts the settle steps itself.
    """
    tol = Tolerances(**tolerances) if tolerances else DEFAULT_TOLERANCES
    s = read_cup_state(env, cup_names, tol)
    return pyramid_ok(s.pos, s.up_z, s.speed, s.held, LAYOUTS[layout], tol) & s.released


class pyramid_settled(ManagerTermBase):
    """Success term: :func:`pyramid_built` has held for ``settle_time_s`` without a break.

    Keeps a per-env count of consecutive steps where the pyramid stands and the gripper is open; the term
    is true once the count reaches ``ceil(settle_time_s / env.step_dt)``. The count restarts at each reset.
    """

    def __init__(self, cfg: TerminationTermCfg, env):
        super().__init__(cfg, env)
        tol = Tolerances(**cfg.params["tolerances"])
        self._need = settle_steps(tol.settle_time_s, env.step_dt)
        self._count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids=None) -> None:
        # Rebuild instead of writing in place: the count may be an inference tensor (rollout steps under
        # torch.inference_mode) and resets can run outside it.
        keep = torch.ones_like(self._count, dtype=torch.bool)
        keep[slice(None) if env_ids is None else env_ids] = False
        self._count = torch.where(keep, self._count, torch.zeros_like(self._count))

    def __call__(self, env, cup_names, layout: str, tolerances: dict) -> torch.Tensor:
        ok = pyramid_built(env, cup_names, layout, tolerances)
        self._count = torch.where(ok, self._count + 1, torch.zeros_like(self._count))
        return self._count >= self._need


# --- Resets --------------------------------------------------------------------------------------------


def _episode_generators(env, env_ids, seed_offset: int = 0) -> list[tuple[int, torch.Generator]]:
    """One private generator per reset env; advances the env's reset count and records its episode seed.

    ``seed_offset`` is the cfg's ``episode_seed_offset`` (non-zero in the eval cfgs, see
    ``geometry.EVAL_SEED_OFFSET``)."""
    ids = range(env.num_envs) if env_ids is None else [int(i) for i in env_ids.tolist()]
    if getattr(env, "_cup_pyramid_reset_count", None) is None:
        env._cup_pyramid_reset_count = [0] * env.num_envs
        env._cup_pyramid_seeds = [0] * env.num_envs
    gens = []
    for env_id in ids:
        seed = episode_seed(env.cfg.seed, env._cup_pyramid_reset_count[env_id], env_id, seed_offset)
        env._cup_pyramid_reset_count[env_id] += 1
        env._cup_pyramid_seeds[env_id] = seed
        gens.append((env_id, make_generator(seed)))
    # A fresh tensor each time (not an in-place write), so it is valid in and outside torch.inference_mode.
    env.cup_pyramid_episode_seed = torch.tensor(env._cup_pyramid_seeds, dtype=torch.long)
    return gens


def _write_cups(env, env_ids: list[int], cup_names, xy: list[list[tuple[float, float]]], z: float) -> None:
    """Put the cups of each env at ``xy[env][cup]`` (env-local), mouth down (identity rotation), at rest."""
    device = env.device
    ids = torch.tensor(env_ids, dtype=torch.long, device=device)
    xy_t = torch.tensor(xy, dtype=torch.float32, device=device)  # (n, C, 2)
    n = len(env_ids)
    rot = torch.zeros(n, 4, device=device)
    rot[:, 0] = 1.0  # (w, x, y, z) identity: mouth down, no yaw
    for i, name in enumerate(cup_names):
        pos = torch.cat([xy_t[:, i], torch.full((n, 1), z, device=device)], dim=-1) + env.scene.env_origins[ids]
        asset = env.scene[name]
        asset.write_root_pose_to_sim(torch.cat([pos, rot], dim=-1), env_ids=ids)
        asset.write_root_velocity_to_sim(torch.zeros(n, 6, device=device), env_ids=ids)


def reset_cups_scatter(
    env, env_ids, cup_names: list[str], regions, min_separation: float, z: float, seed_offset: int = 0
) -> None:
    """Scatter the cups uniformly over the union of ``regions``, ``min_separation`` apart (rotation fixed)."""
    gens = _episode_generators(env, env_ids, seed_offset)
    xy = [sample_scatter_xy(regions, len(cup_names), min_separation, gen)[0] for _, gen in gens]
    _write_cups(env, [i for i, _ in gens], cup_names, xy, z)


def reset_cups_perturbed(
    env,
    env_ids,
    cup_names: list[str],
    regions,
    min_separation: float,
    z: float,
    x_offset_max: float,
    y_offset_max: float,
    seed_offset: int = 0,
) -> None:
    """Six-cup pyramid only: three random cups already on slots 1-3 (small offsets), the rest scattered.

    See ``geometry.sample_perturbed_start``.
    """
    gens = _episode_generators(env, env_ids, seed_offset)
    xy = [
        sample_perturbed_start(gen, len(cup_names), regions, min_separation, x_offset_max, y_offset_max)
        for _, gen in gens
    ]
    _write_cups(env, [i for i, _ in gens], cup_names, xy, z)


def reset_cups_prebuilt(
    env,
    env_ids,
    cup_names: list[str],
    cup_order: list[str],
    num_prebuilt: int,
    regions,
    min_separation: float,
    seed_offset: int = 0,
) -> None:
    """Six-cup pyramid: slots 1..``num_prebuilt`` already built with ``cup_order`` (small offsets), the rest
    scattered; see ``geometry.sample_prebuilt_start``. Each cup is dropped from 2 mm above its resting height."""
    gens = _episode_generators(env, env_ids, seed_offset)
    device = env.device
    ids = [i for i, _ in gens]
    ids_t = torch.tensor(ids, dtype=torch.long, device=device)
    starts = [sample_prebuilt_start(gen, cup_order, num_prebuilt, regions, min_separation) for _, gen in gens]
    rot = torch.zeros(len(ids), 4, device=device)
    rot[:, 0] = 1.0  # mouth down, no yaw
    for name in cup_names:
        pos = torch.tensor([s[name] for s in starts], dtype=torch.float32, device=device) + env.scene.env_origins[ids_t]
        asset = env.scene[name]
        asset.write_root_pose_to_sim(torch.cat([pos, rot], dim=-1), env_ids=ids_t)
        asset.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=device), env_ids=ids_t)


class randomize_light_cells(ManagerTermBase):
    """Reset event: light intensity and colour temperature drawn from a set of grid cells.

    Each sample picks one of ``cells`` uniformly, then a uniform point inside it
    (``geometry.sample_light_from_cells``); the colour stays white (0.75, 0.75, 0.75), as with
    ``color_variation=0`` in ``simulator.utils.domain_randomization.randomize_light``. Like that term, the
    draws come from a private ``random.Random`` seeded with ``cfg.seed`` and the asset name, so a run is
    reproducible for a given ``--seed`` and other consumers of ``random`` do not shift it.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        seed = env.cfg.seed if env.cfg.seed is not None else 0
        self._rng = random.Random(f"{seed}:{cfg.params['asset_cfg'].name}:cells")

    def __call__(self, env, env_ids, cells, asset_cfg: SceneEntityCfg = SceneEntityCfg("light")):
        from simulator.utils.scene_factors import env_prims, is_env_scoped

        ids = range(env.num_envs) if env_ids is None else sorted(env_ids.tolist())
        prims = env_prims(env.scene, asset_cfg.name, ids)
        if not is_env_scoped(env.scene, asset_cfg.name):  # one prim shared by all envs: sample it once
            prims = prims[:1]
        for prim in prims:
            intensity, temperature = sample_light_from_cells(self._rng, cells)
            prim.GetAttribute("inputs:intensity").Set(intensity)
            prim.GetAttribute("inputs:color").Set((0.75, 0.75, 0.75))
            prim.GetAttribute("inputs:enableColorTemperature").Set(True)
            prim.GetAttribute("inputs:colorTemperature").Set(temperature)
