"""Out-of-coverage evaluation of the six-cup pyramid (HCIS-CupPyramid-SingleArm-v0).

Same scene, task text and success term as the recording task, but outside the training distribution:

* start region: ``geometry.OOC_REGIONS``, the training U widened by 1.5-3.5 cm on every side (about 63 %
  of the cups start outside the training rectangles);
* light: intensity 1500-10000, colour temperature 2500-7500 K (``geometry.LIGHT_OOC_*``), wider on both
  axes than the 2500-8000 / 3000-6500 K grid the Base 200 dataset covers.

    python scripts/rollout.py --task=eval/cup_pyramid_ooc_eval.py ...
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.cup_pyramid.cup_pyramid_env_cfg import CupPyramidEnvCfg
from simulator.tasks.cup_pyramid.geometry import (
    EVAL_SEED_OFFSET,
    LIGHT_OOC_INTENSITY,
    LIGHT_OOC_TEMPERATURE,
    OOC_REGIONS,
)

configure_seed(42)


@configclass
class CupPyramidEvalOutCovEnvCfg(CupPyramidEnvCfg):
    scatter_regions: tuple[tuple[float, float, float, float], ...] = OOC_REGIONS
    # Evaluation starts never coincide with recorded training starts (see geometry.EVAL_SEED_OFFSET).
    episode_seed_offset: int = EVAL_SEED_OFFSET
    light_intensity_range: tuple[float, float] = LIGHT_OOC_INTENSITY
    light_color_temperature_range: tuple[float, float] = LIGHT_OOC_TEMPERATURE
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 130


TASK_ID = "HCIS-CupPyramid-Eval-OutCov-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CupPyramidEvalOutCovEnvCfg"},
)
