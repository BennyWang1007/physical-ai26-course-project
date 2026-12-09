"""In-coverage evaluation of the six-cup pyramid (HCIS-CupPyramid-SingleArm-v0).

Same scene, start region (the training region), light ranges, task text (name and colour phrases 50/50)
and success term (pyramid stands, released, for 1 s) as the recording task in
``packages/simulator/src/simulator/tasks/cup_pyramid/cup_pyramid_env_cfg.py``.

    python scripts/rollout.py --task=eval/cup_pyramid_eval.py ...
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.cup_pyramid.cup_pyramid_env_cfg import CupPyramidEnvCfg
from simulator.tasks.cup_pyramid.geometry import EVAL_SEED_OFFSET, TRAIN_REGIONS

configure_seed(42)


@configclass
class CupPyramidEvalInCovEnvCfg(CupPyramidEnvCfg):
    scatter_regions: tuple[tuple[float, float, float, float], ...] = TRAIN_REGIONS
    # Evaluation starts never coincide with recorded training starts (see geometry.EVAL_SEED_OFFSET).
    episode_seed_offset: int = EVAL_SEED_OFFSET
    light_intensity_range: tuple[float, float] = (4500.0, 5500.0)
    light_color_temperature_range: tuple[float, float] = (5300.0, 5900.0)
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 130  # six pick-and-place cycles (the code policy needs about 75 s)


TASK_ID = "HCIS-CupPyramid-Eval-InCov-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CupPyramidEvalInCovEnvCfg"},
)
