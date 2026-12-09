"""In-coverage evaluation of the three-cup pyramid (HCIS-CupPyramid3-SingleArm-v0).

Same scene, start region (the training region), light ranges, task text (name and colour phrases 50/50)
and success term (2-1 pyramid stands, released, for 1 s) as the recording task ``CupPyramid3EnvCfg``.

    python scripts/rollout.py --task=eval/cup_pyramid3_eval.py ...
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.cup_pyramid.cup_pyramid_env_cfg import CupPyramid3EnvCfg
from simulator.tasks.cup_pyramid.geometry import EVAL_SEED_OFFSET, TRAIN_REGIONS

configure_seed(42)


@configclass
class CupPyramid3EvalInCovEnvCfg(CupPyramid3EnvCfg):
    scatter_regions: tuple[tuple[float, float, float, float], ...] = TRAIN_REGIONS
    # Evaluation starts never coincide with recorded training starts (see geometry.EVAL_SEED_OFFSET).
    episode_seed_offset: int = EVAL_SEED_OFFSET
    light_intensity_range: tuple[float, float] = (4500.0, 5500.0)
    light_color_temperature_range: tuple[float, float] = (5300.0, 5900.0)
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 70  # three pick-and-place cycles


TASK_ID = "HCIS-CupPyramid3-Eval-InCov-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CupPyramid3EvalInCovEnvCfg"},
)
