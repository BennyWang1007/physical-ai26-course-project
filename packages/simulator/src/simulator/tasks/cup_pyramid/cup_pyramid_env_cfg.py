"""HCIS-CupPyramid-SingleArm-v0: build a 3-2-1 speed-stacking pyramid from six scattered cups.

Six procedurally generated cups (``scripts/assets/make_speed_cups.py``) start mouth-down at random,
well separated spots on the kitchen counter. The robot must stack them into a pyramid: three cups in a
row on the counter, two cups each straddling a pair of neighbouring bottom cups, and one cup on top.
Which colour ends up where does not matter.

Each cup's root is the centre of its mouth, so a cup at pyramid level ``k`` has its root at
``TABLE_Z + k * CUP_HEIGHT``.
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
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

CUPS_ROOT = ASSETS_ROOT / "objects" / "speed_cups"

# --- Geometry shared with the code policy (simulator.datagen.state_machine.cup_pyramid) -------------
TABLE_Z = 0.875  # kitchen counter top (world z)
CUP_HEIGHT = 0.095  # cup height; also the rise of one pyramid level
CUP_R_MOUTH = 0.0375
CUP_R_BASE = 0.028
PYRAMID_CENTER = (9.0, 6.40)  # env-local xy of the middle bottom cup; the row runs along x
PYRAMID_SPACING = 0.079  # centre distance of neighbouring bottom cups (7.5 cm mouth + 4 mm gap)
CUP_NAMES = ("cup_red", "cup_orange", "cup_yellow", "cup_green", "cup_blue", "cup_purple")

# Start spots (env-local xy). Each reset puts the six cups on six of these ten spots, in random order,
# with +-SCATTER_JITTER m of noise. The spots are 12 cm apart (>= 9 cm between cup centres after the jitter,
# more than the 7.5 cm mouth) and stay clear of the pyramid
# site (x 8.88-9.12, y 6.36-6.44): a back row along the backsplash and two spots on each side.
SCATTER_SPOTS = (
    (8.70, 6.60), (8.82, 6.60), (8.94, 6.60), (9.06, 6.60), (9.18, 6.60), (9.30, 6.60),
    (8.70, 6.32), (8.70, 6.45), (9.30, 6.32), (9.30, 6.45),
)  # fmt: skip
SCATTER_JITTER = 0.015
SPAWN_Z = TABLE_Z + 0.002

# Success tolerances.
SUCCESS_PARAMS = {
    "cup_names": list(CUP_NAMES),
    "table_z": TABLE_Z,
    "cup_height": CUP_HEIGHT,
    "spacing_range": (0.072, 0.095),
    "xy_tolerance": 0.015,
    "z_tolerance": 0.012,
    "min_upright_cos": math.cos(math.radians(15.0)),
    "max_speed": 0.05,
    "min_finger_opening": 0.03,
}


def _cup_cfg(color: str, spot: tuple[float, float]) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/cup_{color}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(CUPS_ROOT / f"cup_{color}.usda"),
            mass_props=MassPropertiesCfg(mass=0.06),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(spot[0], spot[1], SPAWN_Z), rot=(1.0, 0.0, 0.0, 0.0)),
    )


@configclass
class CupPyramidSceneCfg(SingleArmFrankaTaskSceneCfg):
    """Kitchen scene with six speed-stacking cups."""

    scene: AssetBaseCfg = KITCHEN_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")

    cup_red: RigidObjectCfg = _cup_cfg("red", SCATTER_SPOTS[0])
    cup_orange: RigidObjectCfg = _cup_cfg("orange", SCATTER_SPOTS[1])
    cup_yellow: RigidObjectCfg = _cup_cfg("yellow", SCATTER_SPOTS[2])
    cup_green: RigidObjectCfg = _cup_cfg("green", SCATTER_SPOTS[3])
    cup_blue: RigidObjectCfg = _cup_cfg("blue", SCATTER_SPOTS[4])
    cup_purple: RigidObjectCfg = _cup_cfg("purple", SCATTER_SPOTS[5])


# --- Reset: scatter the cups ---------------------------------------------------------------------------


def reset_cups_scattered(
    env,
    env_ids,
    cup_names: list[str],
    spots: list[tuple[float, float]],
    jitter: float,
    z: float,
) -> None:
    """Put the cups mouth-down on a random choice of ``spots`` (random order, +-``jitter`` m).

    The rotation is fixed (identity, mouth down): only the xy positions are random.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    device = env.device
    num = len(env_ids)
    spots_t = torch.tensor(spots, dtype=torch.float32, device=device)
    choice = torch.argsort(torch.rand(num, len(spots), device=device), dim=1)[:, : len(cup_names)]
    xy = spots_t[choice] + (torch.rand(num, len(cup_names), 2, device=device) * 2.0 - 1.0) * jitter
    rot = torch.zeros(num, 4, device=device)
    rot[:, 0] = 1.0  # (w, x, y, z) identity
    for i, name in enumerate(cup_names):
        asset = env.scene[name]
        pos = torch.stack([xy[:, i, 0], xy[:, i, 1], torch.full((num,), z, device=device)], dim=-1)
        pos = pos + env.scene.env_origins[env_ids]
        asset.write_root_pose_to_sim(torch.cat([pos, rot], dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim(torch.zeros(num, 6, device=device), env_ids=env_ids)


def scatter_cups(cup_names: list[str], spots, jitter: float, z: float) -> EventTerm:
    return EventTerm(
        func=reset_cups_scattered,
        mode="reset",
        params={"cup_names": cup_names, "spots": [tuple(s) for s in spots], "jitter": jitter, "z": z},
    )


# --- Success: a settled 3-2-1 pyramid, colours ignored ----------------------------------------------------


def _pyramid_ok(pos: torch.Tensor, level: torch.Tensor, spacing_range, xy_tol: float) -> bool:
    """Geometry check for one env. ``pos`` (6,3) env-local roots, ``level`` (6,) integer levels."""
    bottom = pos[level == 0, :2]
    middle = pos[level == 1, :2]
    top = pos[level == 2, :2]
    if bottom.shape[0] != 3 or middle.shape[0] != 2 or top.shape[0] != 1:
        return False
    # Order the bottom row: the farthest pair are the two ends.
    d = torch.cdist(bottom, bottom)
    i, j = divmod(int(torch.argmax(d)), 3)
    k = 3 - i - j
    left, centre, right = bottom[i], bottom[k], bottom[j]
    d1, d2, d13 = torch.dist(left, centre), torch.dist(centre, right), torch.dist(left, right)
    lo, hi = spacing_range
    if not (lo <= d1 <= hi and lo <= d2 <= hi):
        return False
    if d1 + d2 - d13 > 0.01:  # not in a line
        return False
    mid_a, mid_b = (left + centre) / 2.0, (centre + right) / 2.0
    fit1 = torch.dist(middle[0], mid_a) <= xy_tol and torch.dist(middle[1], mid_b) <= xy_tol
    fit2 = torch.dist(middle[0], mid_b) <= xy_tol and torch.dist(middle[1], mid_a) <= xy_tol
    if not (fit1 or fit2):
        return False
    return bool(torch.dist(top[0], (middle[0] + middle[1]) / 2.0) <= xy_tol)


def pyramid_built(
    env,
    cup_names: list[str],
    table_z: float,
    cup_height: float,
    spacing_range: tuple[float, float],
    xy_tolerance: float,
    z_tolerance: float,
    min_upright_cos: float,
    max_speed: float,
    min_finger_opening: float,
) -> torch.Tensor:
    """(num_envs,) bool: the cups form a settled 3-2-1 pyramid and the gripper has let go.

    * every cup is upright (mouth down, tilt < acos(min_upright_cos)) and rests at a pyramid level:
      its root within ``z_tolerance`` of ``table_z + k * cup_height`` for k = 0, 1, 2;
    * three cups at level 0 in a row, neighbours ``spacing_range`` apart; two cups at level 1, each within
      ``xy_tolerance`` of the midpoint of a neighbouring bottom pair; one cup at level 2 within
      ``xy_tolerance`` of the midpoint of the two level-1 cups;
    * every cup moves slower than ``max_speed`` m/s and both fingers are open by ``min_finger_opening``.
    Which cup is where does not matter.
    """
    origins = env.scene.env_origins
    pos = torch.stack([env.scene[n].data.root_pos_w for n in cup_names], dim=1) - origins[:, None, :]
    rot = torch.stack([env.scene[n].data.root_quat_w for n in cup_names], dim=1)
    vel = torch.stack([env.scene[n].data.root_lin_vel_w for n in cup_names], dim=1)
    num_envs, num_cups = pos.shape[:2]

    up = torch.zeros(num_envs * num_cups, 3, device=pos.device, dtype=pos.dtype)
    up[:, 2] = 1.0
    up_w = math_utils.quat_apply(rot.reshape(-1, 4), up).reshape(num_envs, num_cups, 3)
    upright = (up_w[..., 2] >= min_upright_cos).all(dim=1)

    height = (pos[..., 2] - table_z) / cup_height
    level = torch.round(height)
    on_level = ((pos[..., 2] - (table_z + level * cup_height)).abs() <= z_tolerance).all(dim=1)
    settled = (torch.linalg.norm(vel, dim=-1) <= max_speed).all(dim=1)

    robot = env.scene["robot"]
    finger_ids = [i for i, n in enumerate(robot.data.joint_names) if "finger" in n]
    fingers = robot.data.joint_pos[:, finger_ids]
    released = (fingers >= min_finger_opening).all(dim=1)

    candidate = upright & on_level & settled & released
    result = torch.zeros(num_envs, dtype=torch.bool, device=pos.device)
    for e in torch.nonzero(candidate).flatten().tolist():
        result[e] = _pyramid_ok(pos[e], level[e].long(), spacing_range, xy_tolerance)
    return result


@configclass
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    success = DoneTerm(func=pyramid_built, params=SUCCESS_PARAMS)


@configclass
class CupPyramidEnvCfg(SingleArmFrankaTaskEnvCfg):
    """Six scattered cups -> a 3-2-1 pyramid."""

    scene: CupPyramidSceneCfg = CupPyramidSceneCfg(env_spacing=15.0)
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "stack the six cups into a 3-2-1 pyramid."
    tracked_object_names: list[str] = ["cup_red", "cup_orange", "cup_yellow", "cup_green", "cup_blue", "cup_purple"]
    recorded_light_names: list[str] = ["rect_light"]
    object_references: dict[str, dict[str, str]] = {
        "cup_red": {"name": "red cup", "color": "red object"},
        "cup_orange": {"name": "orange cup", "color": "orange object"},
        "cup_yellow": {"name": "yellow cup", "color": "yellow object"},
        "cup_green": {"name": "green cup", "color": "green object"},
        "cup_blue": {"name": "blue cup", "color": "blue object"},
        "cup_purple": {"name": "purple cup", "color": "purple object"},
    }
    reference_weights: dict[str, float] = {"name": 0.99, "color": 0.01}
    task_description_template: str = (
        "stack the {cup_red}, {cup_orange}, {cup_yellow}, {cup_green}, {cup_blue} and {cup_purple}"
        " into a 3-2-1 pyramid."
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 130  # six pick-and-place cycles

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

        domain_randomization(
            self,
            random_options=[
                scatter_cups(list(CUP_NAMES), SCATTER_SPOTS, SCATTER_JITTER, SPAWN_Z),
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=(4500.0, 5500.0),
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=(5300.0, 5900.0),
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )
