import gymnasium as gym


gym.register(
    id="HCIS-CupPyramid-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_pyramid_env_cfg:CupPyramidEnvCfg",
    },
)

# Three-cup 2-1 pyramid: the smaller rung of the scope ladder (same scene, camera, light and text mechanism).
gym.register(
    id="HCIS-CupPyramid3-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_pyramid_env_cfg:CupPyramid3EnvCfg",
    },
)

# Six cups, light drawn from the seven light-grid cells Base 100 left empty: records Base episodes 101-200.
gym.register(
    id="HCIS-CupPyramid-LightGap-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_pyramid_env_cfg:CupPyramidLightGapEnvCfg",
    },
)
