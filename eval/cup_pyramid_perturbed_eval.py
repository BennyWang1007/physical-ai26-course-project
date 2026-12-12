"""Perturbed-start evaluation of the six-cup pyramid (HCIS-CupPyramid-SingleArm-v0).

The episode starts half built: three random cups already stand on slots 1, 2 and 3 (the bottom row)
with small offsets, and the other three are scattered over the training region. Slots 1 and 2 are moved
outward along the row by U[0, 6 mm] (never inward: neighbouring bottom cups are only 4 mm apart) and
across it by U[-6, 6] mm; slot 3 stands on the midpoint of the two plus its own U[-6, 6] mm across the
row. The start states come from the same private, seeded RNG as the other resets
(``geometry.sample_perturbed_start``). Light (the whole grid, 2500-8000 / 3000-6500 K), task text and success
term as in-coverage.

    python scripts/rollout.py --task=eval/cup_pyramid_perturbed_eval.py ...
"""

import gymnasium as gym
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.cup_pyramid.cup_pyramid_env_cfg import CupPyramidEnvCfg
from simulator.tasks.cup_pyramid.geometry import (
    EVAL_SEED_OFFSET,
    LIGHT_GRID_INTENSITY,
    LIGHT_GRID_TEMPERATURE,
    SPAWN_Z,
    TRAIN_REGIONS,
)
from simulator.tasks.cup_pyramid.mdp import reset_cups_perturbed

configure_seed(42)


@configclass
class CupPyramidEvalPerturbedEnvCfg(CupPyramidEnvCfg):
    scatter_regions: tuple[tuple[float, float, float, float], ...] = TRAIN_REGIONS
    # Evaluation starts never coincide with recorded training starts (see geometry.EVAL_SEED_OFFSET).
    episode_seed_offset: int = EVAL_SEED_OFFSET
    # The full light grid that Base 200 covers (Base 100: cells (1, 1) and (1, 2); episodes 101-200: the rest).
    light_intensity_range: tuple[float, float] = LIGHT_GRID_INTENSITY
    light_color_temperature_range: tuple[float, float] = LIGHT_GRID_TEMPERATURE
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    slot_x_offset_max: float = 0.006  # m, outward only, slots 1 and 2
    slot_y_offset_max: float = 0.006  # m, either way, slots 1, 2 and 3

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 130

    def cup_reset_event(self) -> EventTerm:
        return EventTerm(
            func=reset_cups_perturbed,
            mode="reset",
            params={
                "cup_names": list(self.tracked_object_names),
                "regions": tuple(tuple(r) for r in self.scatter_regions),
                "min_separation": self.min_cup_separation,
                "z": SPAWN_Z,
                "x_offset_max": self.slot_x_offset_max,
                "y_offset_max": self.slot_y_offset_max,
                "seed_offset": self.episode_seed_offset,
            },
        )


TASK_ID = "HCIS-CupPyramid-Eval-Perturbed-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CupPyramidEvalPerturbedEnvCfg"},
)
