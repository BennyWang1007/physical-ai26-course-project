"""Cup pyramid tasks: stack scattered speed-stacking cups into a pyramid, mouth down.

* ``HCIS-CupPyramid-SingleArm-v0`` (:class:`CupPyramidEnvCfg`): six cups -> a 3-2-1 pyramid.
* ``HCIS-CupPyramid3-SingleArm-v0`` (:class:`CupPyramid3EnvCfg`): three cups -> a 2-1 pyramid (the
  smaller rung of the scope ladder; same scene, camera, light and text mechanism).
* ``HCIS-CupPyramid-LightGap-SingleArm-v0`` (:class:`CupPyramidLightGapEnvCfg`): the six-cup task with the
  light drawn from the seven light-grid cells Base 100 left empty (``geometry.LIGHT_GAP_CELLS``); used to
  record episodes 101-200 of the Base dataset.
* ``HCIS-CupPyramid-Sequence-SingleArm-v0`` (:class:`CupPyramidSequenceEnvCfg`): the six-cup task with a fixed
  colour order (red, orange, yellow, green, blue, purple -> slots 1-6) and the light uniform over the whole
  light grid; used to record ``cup_pyramid_base200_sequence``.
* ``HCIS-CupPyramid-LastCup-SingleArm-v0`` (:class:`CupPyramidLastCupEnvCfg`): the first five cups (red, orange,
  yellow, green, blue) already stand on slots 1-5 and the purple cup is scattered; the policy only puts the
  purple cup on top. A short curriculum task; used to record ``cup_pyramid_lastcup200``.

The cups (``scripts/assets/make_speed_cups.py``) start mouth down at random, well separated places on
the kitchen counter: uniformly over a U-shaped region around the pyramid site, with a fixed rotation.
Which colour ends up where does not matter. The geometry (slots, regions, tolerances) lives in
``geometry.py``, the Isaac Lab terms (success, resets) in ``mdp.py``.
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import MassPropertiesCfg
from isaaclab.utils import configclass

from leisaac.utils.domain_randomization import domain_randomization
from leisaac.utils.general_assets import parse_usd_and_create_subassets
from simulator import ASSETS_ROOT
from simulator.assets.scenes.kitchen import KITCHEN_CFG, KITCHEN_USD_PATH
from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)
from simulator.utils.domain_randomization import choose_object_reference_forms, randomize_light_conditions

from .geometry import (
    CUP_HEIGHT,
    CUP_MASS,
    CUP_NAMES_3,
    CUP_NAMES_6,
    DEFAULT_TOLERANCES,
    LIGHT_GAP_CELLS,
    LIGHT_GRID_INTENSITY,
    LIGHT_GRID_TEMPERATURE,
    MIN_CUP_SEPARATION,
    PYRAMID_CENTER,
    PYRAMID_SPACING,
    SPAWN_Z,
    TABLE_Z,
    TRAIN_REGIONS,
    debounce_progress,
    fallback_points,
)
from .mdp import filled_slots, pyramid_settled, randomize_light_cells, reset_cups_prebuilt, reset_cups_scatter

CUPS_ROOT = ASSETS_ROOT / "objects" / "speed_cups"
CUP_NAMES = CUP_NAMES_6

__all__ = [
    "CUP_HEIGHT",
    "CUP_NAMES",
    "PYRAMID_CENTER",
    "PYRAMID_SPACING",
    "SUCCESS_PARAMS",
    "TABLE_Z",
    "CupPyramid3EnvCfg",
    "CupPyramidEnvCfg",
]


def success_params(cup_names, layout: str) -> dict:
    """Parameters of the success term (``mdp.pyramid_settled``) and of ``mdp.pyramid_built``."""
    return {"cup_names": list(cup_names), "layout": layout, "tolerances": DEFAULT_TOLERANCES.as_dict()}


SUCCESS_PARAMS = success_params(CUP_NAMES_6, "pyramid6")


def _cup_cfg(color: str, spot: tuple[float, float]) -> RigidObjectCfg:
    # The init pose only matters before the first reset; the reset event then scatters the cups.
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/cup_{color}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(CUPS_ROOT / f"cup_{color}.usda"),
            mass_props=MassPropertiesCfg(mass=CUP_MASS),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(spot[0], spot[1], SPAWN_Z), rot=(1.0, 0.0, 0.0, 0.0)),
    )


_SPOTS_6 = fallback_points(TRAIN_REGIONS[0], 6)
_SPOTS_3 = fallback_points(TRAIN_REGIONS[0], 3)


@configclass
class CupPyramidSceneCfg(SingleArmFrankaTaskSceneCfg):
    """Kitchen scene with six speed-stacking cups."""

    scene: AssetBaseCfg = KITCHEN_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")

    cup_red: RigidObjectCfg = _cup_cfg("red", _SPOTS_6[0])
    cup_orange: RigidObjectCfg = _cup_cfg("orange", _SPOTS_6[1])
    cup_yellow: RigidObjectCfg = _cup_cfg("yellow", _SPOTS_6[2])
    cup_green: RigidObjectCfg = _cup_cfg("green", _SPOTS_6[3])
    cup_blue: RigidObjectCfg = _cup_cfg("blue", _SPOTS_6[4])
    cup_purple: RigidObjectCfg = _cup_cfg("purple", _SPOTS_6[5])


@configclass
class CupPyramid3SceneCfg(SingleArmFrankaTaskSceneCfg):
    """Kitchen scene with three speed-stacking cups (red, green, blue)."""

    scene: AssetBaseCfg = KITCHEN_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")

    cup_red: RigidObjectCfg = _cup_cfg("red", _SPOTS_3[0])
    cup_green: RigidObjectCfg = _cup_cfg("green", _SPOTS_3[1])
    cup_blue: RigidObjectCfg = _cup_cfg("blue", _SPOTS_3[2])


def scatter_cups(
    cup_names: list[str], regions, min_separation: float, z: float, seed_offset: int = 0
) -> EventTerm:
    """Reset event: cups uniformly over ``regions`` (``mdp.reset_cups_scatter``)."""
    return EventTerm(
        func=reset_cups_scatter,
        mode="reset",
        params={
            "cup_names": list(cup_names),
            "regions": tuple(tuple(r) for r in regions),
            "min_separation": min_separation,
            "z": z,
            "seed_offset": int(seed_offset),
        },
    )


@configclass
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    # Replaced in CupPyramidEnvCfg.__post_init__ with the cups and layout of the task.
    success = DoneTerm(func=pyramid_settled, params=SUCCESS_PARAMS)


_OBJECT_REFERENCES = {
    "cup_red": {"name": "red cup", "color": "red object"},
    "cup_orange": {"name": "orange cup", "color": "orange object"},
    "cup_yellow": {"name": "yellow cup", "color": "yellow object"},
    "cup_green": {"name": "green cup", "color": "green object"},
    "cup_blue": {"name": "blue cup", "color": "blue object"},
    "cup_purple": {"name": "purple cup", "color": "purple object"},
}


@configclass
class CupPyramidEnvCfg(SingleArmFrankaTaskEnvCfg):
    """Six scattered cups -> a 3-2-1 pyramid."""

    scene: CupPyramidSceneCfg = CupPyramidSceneCfg(env_spacing=15.0)
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "stack the six cups into a 3-2-1 pyramid."
    tracked_object_names: list[str] = list(CUP_NAMES_6)
    recorded_light_names: list[str] = ["rect_light"]
    object_references: dict[str, dict[str, str]] = dict(_OBJECT_REFERENCES)
    # Name and colour phrases equally often, in training as in evaluation.
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    task_description_template: str = (
        "stack the {cup_red}, {cup_orange}, {cup_yellow}, {cup_green}, {cup_blue} and {cup_purple}"
        " into a 3-2-1 pyramid."
    )

    layout_name: str = "pyramid6"
    """Key of ``geometry.LAYOUTS``: the slots the success check, the code policy and the step index use."""
    num_task_steps: int = 6
    """One step per slot; ``factor.step_index`` runs from 1 to this."""
    scatter_regions: tuple[tuple[float, float, float, float], ...] = TRAIN_REGIONS
    """Start region of the cup centres (rectangles, env-local). Eval cfgs override it."""
    min_cup_separation: float = MIN_CUP_SEPARATION
    episode_seed_offset: int = 0
    """Added to every episode seed (``geometry.episode_seed``). 0 for recording; the eval cfgs use
    ``geometry.EVAL_SEED_OFFSET`` so their start states never repeat a training start, whatever ``--seed``."""
    light_intensity_range: tuple[float, float] = (4500.0, 5500.0)
    light_color_temperature_range: tuple[float, float] = (5300.0, 5900.0)
    light_cells: tuple | None = None
    pick_order: tuple[str, ...] | None = None
    """Read by the code policy: when set, slot k (build order) gets ``pick_order[k - 1]`` instead of the free cup
    nearest the slot (``geometry.choose_next_cup``). Must list every tracked cup once."""
    """When set, the light is drawn from these ``((intensity_lo, hi), (temperature_lo, hi))`` cells (one chosen
    uniformly, then a uniform point in it) instead of the two ranges above; see ``geometry.LIGHT_GAP_CELLS``."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 130  # six pick-and-place cycles (the code policy needs about 75 s)

        self.viewer.eye = (0.8, 0.87, 0.67)
        self.viewer.lookat = (0.4, -1.3, -0.2)
        self.dynamic_reset_gripper_effort_limit = False

        self.scene.robot.init_state.pos = (9.0, 6.0, 0.9)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)
        self.scene.robot.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -math.pi / 4.0,
            "panda_joint3": 0.0,
            "panda_joint4": -3.0 * math.pi / 4.0,
            "panda_joint5": 0.0,
            "panda_joint6": math.pi / 2.0,
            "panda_joint7": math.pi / 4.0,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        }

        # Same front camera as Cup Stacking: a view along the counter from the arm's left.
        self.scene.front.offset.pos = (7.80362, 6.78599, 1.1197)
        self.scene.front.offset.rot = (0.37025, 0.37025, -0.60242, -0.60242)
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 18.14756

        parse_usd_and_create_subassets(KITCHEN_USD_PATH, self)

        self.terminations.success = DoneTerm(
            func=pyramid_settled, params=success_params(self.tracked_object_names, self.layout_name)
        )
        domain_randomization(
            self,
            random_options=[
                self.cup_reset_event(),
                self.light_event(),
                choose_object_reference_forms(self.reference_weights),
            ],
        )

    def cup_reset_event(self) -> EventTerm:
        """The reset event that places the cups; the perturbed-start eval cfg overrides it."""
        return scatter_cups(
            self.tracked_object_names,
            self.scatter_regions,
            self.min_cup_separation,
            SPAWN_Z,
            self.episode_seed_offset,
        )

    def light_event(self) -> EventTerm:
        """The reset event that sets the light: uniform over the two ranges, or over ``light_cells`` when set."""
        if self.light_cells is not None:
            cells = tuple((tuple(i), tuple(t)) for i, t in self.light_cells)
            return EventTerm(
                func=randomize_light_cells,
                mode="reset",
                params={"asset_cfg": SceneEntityCfg("rect_light"), "cells": cells},
            )
        return randomize_light_conditions(
            "rect_light",
            intensity_range=tuple(self.light_intensity_range),
            color_variation=0.0,
            textures=[],
            color_temperature_range=tuple(self.light_color_temperature_range),
        )

    # --- Hooks read by simulator.utils.lerobot_recorder (generic: any cfg may define them) ---------------

    progress_hold_steps: int = 6
    """Debounce of :meth:`task_progress`: a new slot count is taken once it has held this many steps (0.1 s).

    The raw count flickers for a frame or two while a cup lands or another cup touches it (its speed briefly
    exceeds the success term's ``max_speed``); without the debounce ``factor.step_index`` would jump back and
    forth, and a step would seem to start several times.
    """

    def raw_task_progress(self, env) -> torch.Tensor:
        """(num_envs,) long: slots filled at this instant (``geometry.slots_filled``), whatever the build order."""
        filled, _ = filled_slots(env, self.tracked_object_names, self.layout_name)
        return filled.sum(dim=1)

    def task_progress(self, env) -> torch.Tensor:
        """(num_envs,) long: slots filled, debounced (``geometry.debounce_progress``); updated once per step.

        A new episode takes the raw count at once, so a perturbed start begins at 3.
        """
        step = int(getattr(env, "common_step_counter", 0))
        if getattr(env, "_cup_pyramid_progress_step", None) != step:  # once per env step, however often asked
            raw = self.raw_task_progress(env)
            # Per-env reset count, advanced by every cup reset (mdp._episode_generators): the episode id.
            resets = getattr(env, "_cup_pyramid_reset_count", None) or [0] * env.num_envs
            env._cup_pyramid_progress = debounce_progress(
                getattr(env, "_cup_pyramid_progress", None),
                raw,
                torch.tensor(resets, dtype=torch.long, device=raw.device),
                self.progress_hold_steps,
            )
            env._cup_pyramid_progress_step = step
        return env._cup_pyramid_progress.stable.clone()

    def episode_seed(self, env, env_id: int) -> int:
        """Seed of the episode running in ``env_id`` (see ``mdp.py``); -1 before the first reset."""
        seeds = getattr(env, "cup_pyramid_episode_seed", None)
        return -1 if seeds is None else int(seeds[env_id])

    def extra_factor_features(self) -> dict[str, dict]:
        """Extra dataset columns. None has an ``observation.`` / ``action`` prefix, so policies ignore them."""
        features = {
            "factor.step_index": {"dtype": "float32", "shape": (1,), "names": ["step"]},
            "factor.slots_filled": {"dtype": "float32", "shape": (1,), "names": ["slots"]},
            # int64 (1,) works with the LeRobot 0.4.4 / numpy 1.26 of .venv-sim (checked by a save/load round
            # trip); float64 would lose precision for seeds above 2**53.
            "factor.episode_seed": {"dtype": "int64", "shape": (1,), "names": ["seed"]},
        }
        for name in self.tracked_object_names:
            features[f"object_orientation.{name}"] = {"dtype": "float32", "shape": (4,), "names": ["w", "x", "y", "z"]}
        return features

    def extra_factor_frame(self, env, env_id: int) -> dict[str, np.ndarray]:
        """Values of :meth:`extra_factor_features` for ``env_id`` now."""
        n = int(self.task_progress(env)[env_id])
        frame = {
            "factor.step_index": np.array([min(n + 1, self.num_task_steps)], dtype=np.float32),
            "factor.slots_filled": np.array([n], dtype=np.float32),
            "factor.episode_seed": np.array([self.episode_seed(env, env_id)], dtype=np.int64),
        }
        for name in self.tracked_object_names:  # world quaternion (w, x, y, z); env origins carry no rotation
            quat = env.scene[name].data.root_quat_w[env_id]
            frame[f"object_orientation.{name}"] = quat.detach().cpu().numpy().astype(np.float32)
        return frame


@configclass
class CupPyramid3EnvCfg(CupPyramidEnvCfg):
    """Three scattered cups (red, green, blue) -> a 2-1 pyramid."""

    scene: CupPyramid3SceneCfg = CupPyramid3SceneCfg(env_spacing=15.0)
    task_description: str = "stack the three cups into a 2-1 pyramid."
    tracked_object_names: list[str] = list(CUP_NAMES_3)
    object_references: dict[str, dict[str, str]] = {name: _OBJECT_REFERENCES[name] for name in CUP_NAMES_3}
    task_description_template: str = "stack the {cup_red}, {cup_green} and {cup_blue} into a 2-1 pyramid."
    layout_name: str = "pyramid3"
    num_task_steps: int = 3

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 70  # three pick-and-place cycles


@configclass
class CupPyramidLightGapEnvCfg(CupPyramidEnvCfg):
    """The six-cup task with its light drawn only from the seven grid cells Base 100 left empty.

    Everything else (start region, cups, text, episode length) is the recording setup of Base 100; with
    Base 100 the episodes recorded with it cover all nine cells of the 2500-8000 x 3000-6500 K light grid.
    """

    light_cells: tuple | None = LIGHT_GAP_CELLS


@configclass
class CupPyramidSequenceEnvCfg(CupPyramidEnvCfg):
    """The six-cup task with a fixed colour order and the light uniform over the whole light grid.

    The code policy fills slots 1-6 (left, right and centre of the bottom row, then left and right of the middle
    row, then the top) with the red, orange, yellow, green, blue and purple cup, in that order: the order the
    task text already lists them in. Which cup comes next is then visible from the colours alone, instead of
    depending on which free cup is a few cm nearer the slot. The light is uniform over 2500-8000 x 3000-6500 K,
    the range of the in-coverage evaluation. Start region, text and episode length are those of Base 100.
    """

    pick_order: tuple[str, ...] | None = CUP_NAMES_6
    light_intensity_range: tuple[float, float] = LIGHT_GRID_INTENSITY
    light_color_temperature_range: tuple[float, float] = LIGHT_GRID_TEMPERATURE


@configclass
class CupPyramidLastCupEnvCfg(CupPyramidSequenceEnvCfg):
    """Curriculum task: only the last cup. Slots 1-5 already hold the red, orange, yellow, green and blue cup
    (small offsets, ``geometry.sample_prebuilt_start``); the purple cup starts anywhere in the start region.

    The arm starts at its usual home pose, the light is uniform over the whole grid and the success term is the
    full six-cup check. ``factor.slots_filled`` starts at 5 and ``factor.step_index`` stays at 6.
    """

    task_description: str = "put the purple cup on top of the pyramid."
    task_description_template: str = "put the {cup_purple} on top of the pyramid."
    num_prebuilt: int = 5

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 30  # one pick-and-place cycle (the code policy needs about 15 s)

    def cup_reset_event(self) -> EventTerm:
        return EventTerm(
            func=reset_cups_prebuilt,
            mode="reset",
            params={
                "cup_names": list(self.tracked_object_names),
                "cup_order": list(self.pick_order),
                "num_prebuilt": self.num_prebuilt,
                "regions": tuple(tuple(r) for r in self.scatter_regions),
                "min_separation": self.min_cup_separation,
                "seed_offset": self.episode_seed_offset,
            },
        )
