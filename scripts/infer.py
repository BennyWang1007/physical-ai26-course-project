# Inference with outputs for the data flywheel: scripts/rollout.py plus per-episode folders
# (success/ fail/ aborted/), videos, trajectories, metrics and a run summary. See docs/infer.md.
# The policy, environment and episode loop are those of scripts/rollout.py (kept unchanged so upstream
# pulls stay clean); only the output side is new (scripts/infer_io.py).
#
# Synchronous LeRobot rollout script for LeIsaac.
# Derived partially from upstream LeIsaac
# `scripts/evaluation/policy_inference.py`
# (https://github.com/LightwheelAI/leisaac/blob/main/scripts/evaluation/policy_inference.py
# @ SHA 6b933e80786a69eb27d47503d11725c9c846566e), trimmed to local LeRobot
# inference and extended with a dual-viewport setup, a debug shape printer,
# and an in-process LeRobotSyncPolicy.

"""Run local LeRobot policy inference in Isaac Sim and save every episode (video, trajectory, metrics)."""

"""Launch Isaac Sim Simulator first."""
import json as _json
import multiprocessing
from pathlib import Path as _Path


# Fields that newer LeRobot adds at training time but the inference-side
# LeRobot installed in the worker image doesn't accept. They're all
# training-only (LoRA, torch.compile, image-preproc) and safe to strip
# from the checkpoint's config.json before from_pretrained() reads it.
# Extend whenever draccus.utils.DecodingError surfaces a new field.
_LEROBOT_INCOMPAT_CONFIG_FIELDS: tuple[str, ...] = (
    "use_peft",
    "resize_shape",
    "crop_ratio",
    "compile_model",
    "compile_mode",
)


def _patch_lerobot_config(checkpoint_dir: str) -> None:
    """Strip known-incompatible fields from <checkpoint>/config.json.

    Idempotent — running twice is fine. Errors are swallowed; if config.json
    is missing or unreadable the original from_pretrained call will still
    surface a helpful message.
    """
    cfg_path = _Path(checkpoint_dir) / "config.json"
    if not cfg_path.is_file():
        return
    try:
        with cfg_path.open("r") as f:
            cfg = _json.load(f)
    except (OSError, ValueError) as exc:
        print(f"[rollout] config.json read skipped: {exc}", flush=True)
        return
    stripped = [k for k in _LEROBOT_INCOMPAT_CONFIG_FIELDS if k in cfg]
    # Keep fields the installed LeRobot does know: e.g. Diffusion Policy's resize_shape / crop_ratio are used at
    # inference too, and dropping them would feed 480x640 images to a model trained on 240x320 crops.
    try:
        import dataclasses
        from lerobot.configs.policies import PreTrainedConfig

        known = {f.name for f in dataclasses.fields(PreTrainedConfig.get_choice_class(cfg["type"]))}
        stripped = [k for k in stripped if k not in known]
    except Exception as exc:  # unknown type or API: fall back to the fixed list
        print(f"[infer] config field check skipped: {exc}", flush=True)
    if not stripped:
        return
    for k in stripped:
        cfg.pop(k, None)
    try:
        with cfg_path.open("w") as f:
            _json.dump(cfg, f, indent=2)
        print(
            f"[rollout] stripped LeRobot-incompatible config fields: {stripped}",
            flush=True,
        )
    except OSError as exc:
        print(f"[rollout] config.json patch skipped: {exc}", flush=True)




if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse

from isaaclab.app import AppLauncher

POLICY_TYPES = [
    "lerobot-diffusion",
    "lerobot-act",
    "lerobot-smolvla",
    "lerobot-pi0",
    "lerobot-pi05",
    "lerobot-vqbet",
    "lerobot-tdmpc",
    "lerobot-sac",
    "lerobot-groot",
    "lerobot-xvla",
]

parser = argparse.ArgumentParser(
    description="Evaluate a local LeRobot checkpoint in the Isaac Lab simulation."
)
parser.add_argument(
    "--task",
    type=str,
    default=None,
    help="Task Gym id, evaluation .py file, or module:Class reference.",
)
parser.add_argument(
    "--step_hz", type=int, default=60, help="Environment stepping rate in Hz."
)
parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Seed of the environment. Drives object-position and lighting randomization; keep fixed to replicate results.",
)
parser.add_argument(
    "--episode_length_s",
    type=float,
    default=None,
    help="Episode timeout in seconds. Defaults to the task's episode_length_s (the graded value for eval files).",
)
parser.add_argument(
    "--eval_rounds",
    type=int,
    default=0,
    help=(
        "Number of evaluation rounds. 0 means don't add time out termination, policy will run until success or manual"
        " reset."
    ),
)
parser.add_argument(
    "--policy_type",
    type=str,
    required=True,
    choices=POLICY_TYPES,
    help="Local LeRobot policy type: lerobot-<type>, where <type> is the --policy.type used in training.",
)
parser.add_argument(
    "--policy_action_horizon",
    type=int,
    default=None,
    help=(
        "Number of actions executed per policy inference. Overrides n_action_steps of the checkpoint;"
        " defaults to the checkpoint value."
    ),
)
parser.add_argument(
    "--policy_language_instruction",
    type=str,
    default=None,
    help="Language instruction of the policy.",
)
parser.add_argument(
    "--policy_checkpoint_path",
    type=str,
    required=True,
    help="Path to the local LeRobot checkpoint, or several separated by commas (Isaac Sim starts once; each is evaluated on the same episodes).",
)
parser.add_argument(
    "--debug_policy_shapes",
    action="store_true",
    help="Print observation and action tensor shapes around each local LeRobot inference call.",
)
parser.add_argument(
    "--num_envs",
    type=int,
    default=1,
    help=(
        "Number of environments to simulate in parallel. Each round evaluates this many"
        " episodes concurrently; the policy is batched across envs and reset between rounds."
    ),
)


parser.add_argument(
    "--output_dir",
    type=str,
    default="outputs/infer",
    help="Root of the run folders: <output_dir>/<run_name>/<eval>_seed<seed>_<timestamp>/.",
)
parser.add_argument(
    "--run_name",
    type=str,
    default=None,
    help="Model name for the folder, e.g. cup_pyramid-e1-act-base100@90k. Default: derived from the checkpoint path.",
)
parser.add_argument(
    "--video",
    choices=["all", "fail", "none"],
    default="all",
    help="Which episodes keep video.mp4 (front | wrist side by side). 'fail' keeps failed and aborted ones only.",
)
parser.add_argument("--video_fps", type=float, default=30.0, help="Target video frame rate (frames are subsampled from step_hz).")
parser.add_argument("--video_scale", type=float, default=1.0, help="Scale of the 1280x480 video frame, e.g. 0.5.")
parser.add_argument("--no_trajectory", action="store_true", help="Do not save trajectory.npz per episode.")
parser.add_argument(
    "--restart_episode",
    type=int,
    default=0,
    help=(
        "Continue a stopped run: start at episode N (numbering continues from N) and run up to --eval_rounds. The"
        " environment is first reset as often as episodes 0..N-1 reset it, so episode N starts exactly as it would"
        " have in the full run (same --seed, --num_envs 1 only). Writes a new folder; collect_status.py merges it"
        " with the earlier one."
    ),
)
parser.add_argument(
    "--no_rate_limit",
    action="store_true",
    help="Step as fast as possible instead of at --step_hz wall-clock rate (physics is unchanged; only the GUI pacing).",
)


AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import inspect
import os
import time
import traceback
from typing import Any

import omni.ui as ui
import omni.kit.app
import omni.kit.viewport.utility as vp_util

import carb
import gymnasium as gym
import numpy as np
import omni
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import Camera
from isaaclab_tasks.utils import parse_env_cfg
from lerobot.async_inference.helpers import raw_observation_to_observation
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import populate_queues
from lerobot.utils.constants import ACTION, OBS_IMAGES


import leisaac  # noqa: F401
import simulator.tasks  # noqa: F401
from simulator.tasks.external import resolve_task
from simulator import FRANKA_JOINT_NAMES
from simulator.utils.rollout_log import RolloutLogWriter, asset_pose, file_sha256, start_factors

import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_io import RunWriter, instruction_form  # noqa: E402


def setup_dual_viewports():
    """Setup dual viewports: wrist camera view and front camera view."""
    perspective_path = "/World/envs/env_0/Robot/panda_hand/wrist"

    # Get main viewport window
    v1_window = ui.Workspace.get_window("Viewport")
    if not v1_window:
        print("Error: Main viewport window not found")
        return

    v1_api = vp_util.get_viewport_from_window_name("Viewport")
    if v1_api:
        v1_api.camera_path = perspective_path

    # Get or create secondary viewport window
    v2_window = ui.Workspace.get_window("Viewport 2")
    if not v2_window:
        v2_window = vp_util.create_viewport_window("Viewport 2")
        # Important: Wait for UI to register the new window
        omni.kit.app.get_app().update()  # Synchronous frame update

    v2_api = vp_util.get_viewport_from_window_name("Viewport 2")
    if v2_api:
        v2_api.camera_path = "/World/envs/env_0/front_camera"

    # Ensure both windows exist before docking
    if v1_window and v2_window:
        # Wait for UI to stabilize before docking
        omni.kit.app.get_app().update()

        # Attempt docking with error handling
        try:
            v2_window.dock_in(v1_window, ui.DockPosition.RIGHT)
            print("Viewports docked: [Viewport (Persp)] | [Viewport 2 (Camera)]")
        except Exception as e:
            print(f"Docking failed: {str(e)}")
            # Alternative docking approach if direct docking fails
            try:
                # Try docking after another frame
                omni.kit.app.get_app().update()
                v2_window.dock_in(v1_window, ui.DockPosition.RIGHT)
                print("Viewports docked on second attempt")
            except Exception as e2:
                print(f"Second docking attempt failed: {str(e2)}")
    else:
        print("Error: Could not find one or both viewport windows for docking.")


class RateLimiter:
    """Convenience class for enforcing rates in loops."""

    def __init__(self, hz):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.0166, self.sleep_duration)

    def sleep(self, env):
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()

        self.last_time = self.last_time + self.sleep_duration
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


class Controller:
    def __init__(self):
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            self._on_keyboard_event,
        )
        self.reset_state = False

    def __del__(self):
        if (
            hasattr(self, "_input")
            and hasattr(self, "_keyboard")
            and hasattr(self, "_keyboard_sub")
        ):
            self._input.unsubscribe_from_keyboard_events(
                self._keyboard, self._keyboard_sub
            )
            self._keyboard_sub = None

    def reset(self):
        self.reset_state = False

    def _on_keyboard_event(self, event, *args, **kwargs):
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input.name == "R":
                self.reset_state = True
        return True


def _shape_summary(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device})"
    if isinstance(value, np.ndarray):
        return f"ndarray(shape={value.shape}, dtype={value.dtype})"
    return type(value).__name__


def _print_mapping_shapes(title: str, values: dict[str, Any]) -> None:
    print(title)
    for key in sorted(values):
        print(f"  {key}: {_shape_summary(values[key])}")


class LeRobotSyncPolicy:
    """Local LeRobot inference path matching the async server pipeline."""

    def __init__(
        self,
        policy_type: str,
        pretrained_name_or_path: str,
        camera_infos: dict[str, tuple[int, int]],
        actions_per_chunk: int | None,
        device: str,
        debug_policy_shapes: bool = False,
    ):
        self.device = device
        self.debug_policy_shapes = debug_policy_shapes
        self.state_joint_names = FRANKA_JOINT_NAMES
        self.action_dim = 8

        self.lerobot_features = self._build_lerobot_features(camera_infos)
        self.camera_keys = list(camera_infos.keys())

        print(
            f"Loading local LeRobot policy '{policy_type}' from {pretrained_name_or_path}...",
            flush=True,
        )
        # Strip training-only fields that newer LeRobot adds but the
        # inference-side LeRobot doesn't accept. Safe because these flags
        # never affect inference. See _patch_lerobot_config above.
        _patch_lerobot_config(pretrained_name_or_path)
        policy_class = get_policy_class(policy_type)
        self.policy = policy_class.from_pretrained(pretrained_name_or_path, local_files_only=True)
        self.policy.to(device)
        self.policy.eval()
        if actions_per_chunk is not None:
            self._override_n_action_steps(actions_per_chunk)
        print(f"[SyncPolicy] {self._config_horizon_summary()}", flush=True)

        device_override = {"device": device}
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=pretrained_name_or_path,
            preprocessor_overrides={
                "device_processor": device_override,
                "rename_observations_processor": {"rename_map": {}},
            },
            postprocessor_overrides={"device_processor": device_override},
        )
        print("Local LeRobot policy is ready.", flush=True)

    def _override_n_action_steps(self, n_action_steps: int) -> None:
        """Replace n_action_steps of the loaded checkpoint, within the limits the policy supports."""
        config = self.policy.config
        if not hasattr(config, "n_action_steps"):
            raise ValueError(
                f"--policy_action_horizon is not supported by '{config.type}': its config has no n_action_steps."
            )
        if n_action_steps <= 0:
            raise ValueError(f"--policy_action_horizon must be positive, got {n_action_steps}.")
        if getattr(config, "temporal_ensemble_coeff", None) is not None and n_action_steps != 1:
            raise ValueError("--policy_action_horizon must be 1 for ACT with temporal ensembling.")
        if hasattr(config, "horizon") and hasattr(config, "n_obs_steps"):
            # Diffusion Policy keeps actions[n_obs_steps - 1 : n_obs_steps - 1 + n_action_steps] of the horizon.
            max_steps = config.horizon - config.n_obs_steps + 1
        else:
            max_steps = getattr(config, "chunk_size", None)
        if max_steps is not None and n_action_steps > max_steps:
            raise ValueError(
                f"--policy_action_horizon={n_action_steps} exceeds the {max_steps} actions that one inference of"
                f" this checkpoint predicts."
            )
        print(
            f"[SyncPolicy] n_action_steps: checkpoint {config.n_action_steps} -> override {n_action_steps}",
            flush=True,
        )
        config.n_action_steps = n_action_steps
        # The action queues are sized from n_action_steps, so rebuild them.
        self.reset()

    def reset(self):
        policy_reset = getattr(self.policy, "reset", None)
        if callable(policy_reset):
            policy_reset()

    def _build_lerobot_features(
        self, camera_infos: dict[str, tuple[int, int]]
    ) -> dict[str, dict]:
        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (len(self.state_joint_names),),
                "names": [f"{joint_name}.pos" for joint_name in self.state_joint_names],
            }
        }
        for camera_key, camera_image_shape in camera_infos.items():
            features[f"observation.images.{camera_key}"] = {
                "dtype": "image",
                "shape": (camera_image_shape[0], camera_image_shape[1], 3),
                "names": ["height", "width", "channels"],
            }
        return features

    def _build_raw_observation(
        self, observation_dict: dict, env_index: int
    ) -> dict[str, Any]:
        raw_observation = {
            key: observation_dict[key].cpu().numpy().astype(np.uint8)[env_index]
            for key in self.camera_keys
        }
        task = observation_dict["task_description"]
        # One text for every env, or one per env (the colors named in the text differ between envs).
        raw_observation["task"] = task[env_index] if isinstance(task, list) else task

        joint_pos = observation_dict["joint_pos"].cpu().numpy()

        for joint_index, joint_name in enumerate(self.state_joint_names):
            raw_observation[f"{joint_name}.pos"] = joint_pos[env_index, joint_index].item()

        return raw_observation

    def _collate_observations(self, obs_list: list[dict[str, Any]]) -> dict[str, Any]:
        """Stack per-env prepared observations into a single batched observation.

        Each entry in ``obs_list`` carries a leading batch dim of 1 (one env),
        so tensors concatenate along dim 0 into a (num_envs, ...) batch that the
        policy's ``select_action`` consumes in one call — keeping its internal
        action/observation queues batch-consistent across envs.
        """
        if len(obs_list) == 1:
            return obs_list[0]
        collated: dict[str, Any] = {}
        for key in obs_list[0]:
            values = [obs[key] for obs in obs_list]
            first = values[0]
            if isinstance(first, torch.Tensor):
                collated[key] = torch.cat(values, dim=0)
            elif isinstance(first, list):
                collated[key] = [item for value in values for item in value]
            else:
                collated[key] = values
        return collated

    def _config_horizon_summary(self) -> str:
        names = ["chunk_size", "n_action_steps", "action_chunk_size", "action_horizon"]
        values = []
        for name in names:
            if hasattr(self.policy.config, name):
                values.append(f"{name}={getattr(self.policy.config, name)}")
        return ", ".join(values) if values else "no known horizon fields found"

    def _prepare_observation(self, raw_observation: dict[str, Any]) -> dict[str, Any]:
        observation = raw_observation_to_observation(
            raw_observation,
            self.lerobot_features,
            self.policy.config.image_features,
        )
        if self.debug_policy_shapes:
            _print_mapping_shapes("[SyncPolicy] Prepared observation:", observation)

        observation = self.preprocessor(observation)
        if self.debug_policy_shapes:
            _print_mapping_shapes("[SyncPolicy] Preprocessed observation:", observation)
        return observation

    def _predict_lerobot_actions(self, observation: dict[str, Any]) -> torch.Tensor:
        with torch.inference_mode():
            action = self.policy.select_action(observation)
        return self.postprocessor(action)

    def _convert_actions_to_leisaac(self, action_tensor: torch.Tensor) -> np.ndarray:
        actions = action_tensor.to("cpu").numpy()
        if actions.shape[-1] != self.action_dim:
            raise ValueError(f"Expected {self.action_dim} action values, got {actions.shape[-1]}.")
        return actions

    def get_action(self, observation_dict: dict) -> torch.Tensor:
        num_envs = observation_dict["joint_pos"].shape[0]
        obs_batch = []
        for env_index in range(num_envs):
            raw_observation = self._build_raw_observation(observation_dict, env_index)
            if self.debug_policy_shapes and env_index == 0:
                _print_mapping_shapes("[SyncPolicy] Raw observation (env 0):", raw_observation)
            obs_batch.append(self._prepare_observation(raw_observation))

        observation = self._collate_observations(obs_batch)
        action_tensor = self._predict_lerobot_actions(observation)
        actions = self._convert_actions_to_leisaac(action_tensor)
        # actions: (num_envs, action_dim) — one action per env for this step.
        return torch.from_numpy(actions)


def preprocess_obs_dict(obs_dict: dict, language_instruction: str):
    obs_dict["task_description"] = language_instruction
    return obs_dict


def get_policy_type(policy_type_arg: str) -> str:
    if not policy_type_arg.startswith("lerobot-"):
        raise ValueError(
            f"rollout.py only supports local LeRobot policies, got '{policy_type_arg}'. "
            "Use --policy_type=lerobot-<type>."
        )
    return policy_type_arg.split("lerobot-", 1)[1]


def get_camera_infos(
    env: ManagerBasedRLEnv, policy_obs_dict: dict
) -> dict[str, tuple[int, int]]:
    camera_infos = {}
    for key, sensor in env.scene.sensors.items():
        if isinstance(sensor, Camera) and key in policy_obs_dict:
            camera_infos[key] = sensor.image_shape
    return camera_infos


def _repo_relative(path: str) -> str:
    relative = os.path.relpath(path)
    return path if relative.startswith("..") else relative


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def _hf_revision(checkpoint: str) -> str | None:
    """Commit of the HF repo a checkpoint was downloaded from (`hf download --local-dir` keeps it in .cache)."""
    for meta in sorted(_Path(checkpoint).glob(".cache/huggingface/download/*.metadata")):
        try:
            return meta.read_text().splitlines()[0].strip()
        except (OSError, IndexError):
            continue
    return None


def _default_run_name(checkpoint: str) -> str:
    """outputs/train/<job>/checkpoints/090000/pretrained_model -> <job>@90k; checkpoints/<name> -> <name>."""
    parts = _Path(checkpoint).resolve().parts
    if "checkpoints" in parts:
        i = len(parts) - 1 - parts[::-1].index("checkpoints")
        if i + 1 < len(parts) and i > 0:
            step = parts[i + 1]
            tag = f"{int(step) // 1000}k" if step.isdigit() else step
            return f"{parts[i - 1]}@{tag}"
    name = _Path(checkpoint).name
    return _Path(checkpoint).parent.name if name == "pretrained_model" else name


def _light_ranges(env_cfg) -> dict:
    ranges = {}
    if hasattr(env_cfg, "light_intensity_range"):
        ranges["intensity"] = tuple(env_cfg.light_intensity_range)
    if hasattr(env_cfg, "light_color_temperature_range"):
        ranges["color_temperature"] = tuple(env_cfg.light_color_temperature_range)
    return ranges


def make_run_writer(env_cfg, task_id: str, env, policy, checkpoint: str, run_name: str) -> tuple[RunWriter, RolloutLogWriter]:
    """Create the run folder with config.json and rollout.jsonl (same format as scripts/rollout.py)."""
    eval_file = _repo_relative(inspect.getsourcefile(type(env_cfg)))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    root = _Path(args_cli.output_dir) / run_name / f"{_Path(eval_file).stem}_seed{args_cli.seed}_{stamp}"
    pcfg = policy.policy.config
    config = {
        "run_name": run_name,
        "task": task_id,
        "eval_file": eval_file,
        "eval_sha256": file_sha256(eval_file),
        "seed": args_cli.seed,
        "checkpoint": os.path.abspath(checkpoint),
        "checkpoint_hf_revision": _hf_revision(checkpoint),
        "policy": {
            "type": args_cli.policy_type,
            "chunk_size": getattr(pcfg, "chunk_size", None),
            "n_action_steps": getattr(pcfg, "n_action_steps", None),
            "horizon": getattr(pcfg, "horizon", None),
            "n_obs_steps": getattr(pcfg, "n_obs_steps", None),
        },
        "episode_length_s": env_cfg.episode_length_s,
        "step_dt": env.step_dt,
        "code_commit": _git("rev-parse", "HEAD"),
        "code_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "host": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "argv": sys.argv,
        "args": vars(args_cli),
    }
    writer = RunWriter(root, config, video_mode=args_cli.video, save_trajectory=not args_cli.no_trajectory)
    header = {
        "eval_file": eval_file,
        "eval_sha256": config["eval_sha256"],
        "task": task_id,
        "seed": args_cli.seed,
        "checkpoint": checkpoint,
        "num_envs": args_cli.num_envs,
        "episode_length_s": env_cfg.episode_length_s,
        "robot_base": asset_pose(env.scene, "robot"),
        "fixed_objects": {name: asset_pose(env.scene, name) for name in getattr(env_cfg, "fixed_object_names", [])},
    }
    rollout_log = RolloutLogWriter(root / "rollout.jsonl", header)
    print(f"[infer] output folder: {root}", flush=True)
    return writer, rollout_log


def restart_randomization(env, env_cfg) -> None:
    """Put every source of episode randomness back to its state right after gym.make, so that each checkpoint of
    a multi-checkpoint run sees the same episodes as a fresh process would: the global seeds, the private RNGs of
    class-based event terms (light, reference forms; they seed themselves in __init__), and the Cup Pyramid
    per-env reset counters that its episode seeds are derived from."""
    env.seed(args_cli.seed)
    for cfgs in getattr(env.event_manager, "_mode_class_term_cfgs", {}).values():
        for term_cfg in cfgs:
            term = term_cfg.func
            if hasattr(term, "_rng"):
                type(term).__init__(term, term_cfg, env)
    for attr in ("_cup_pyramid_reset_count", "_cup_pyramid_progress", "_cup_pyramid_progress_step"):
        if hasattr(env, attr):
            setattr(env, attr, None)


def reset_rollout_round(env, episode_start: int):
    """Reset a round with factors keyed by counted episode id (same as scripts/rollout.py).

    An env that finishes early is auto-reset by IsaacLab; the reset events restore its current factors, so the
    policy's completion time cannot consume later counted episodes."""
    env._rollout_episode_ids = [episode_start + env_id for env_id in range(env.num_envs)]
    env._rollout_explicit_reset = True
    try:
        return env.reset()
    finally:
        env._rollout_explicit_reset = False


def main():
    # Group-writable outputs, so a shared output folder stays writable for the group.
    os.umask(0o002)
    task_id = resolve_task(args_cli.task)
    args_cli.task = task_id
    env_cfg = parse_env_cfg(task_id, device=args_cli.device, num_envs=args_cli.num_envs)
    robot_name = getattr(env_cfg, "robot_name", None)
    if robot_name != "franka_panda":
        raise ValueError(f"infer.py supports Franka Panda tasks only, got robot_name={robot_name!r}.")
    # Same action space and robot settings as data collection.
    env_cfg.use_joint_position_actions()
    env_cfg.seed = args_cli.seed
    print(f"[infer] seed = {env_cfg.seed}", flush=True)
    if args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = args_cli.episode_length_s
    print(f"[infer] episode_length_s = {env_cfg.episode_length_s}", flush=True)

    if args_cli.eval_rounds <= 0:
        raise ValueError("infer.py needs --eval_rounds > 0 (use scripts/rollout.py for open-ended GUI runs).")
    max_episode_count = args_cli.eval_rounds
    env_cfg.recorders = None

    env: ManagerBasedRLEnv = gym.make(task_id, cfg=env_cfg).unwrapped

    # Renderer warm-up before the first reset (see scripts/rollout.py).
    print("[infer] warming up renderer (20 app updates)...", flush=True)
    for _ in range(20):
        simulation_app.update()
    print("[infer] resetting environment...", flush=True)
    # Every env interaction -- reset included -- must run under inference_mode (see scripts/rollout.py).
    with torch.inference_mode():
        obs_dict, _ = reset_rollout_round(env, 0)
    print("[infer] env.reset() returned", flush=True)

    checkpoints = [c.strip() for c in args_cli.policy_checkpoint_path.split(",") if c.strip()]
    names = [n.strip() for n in (args_cli.run_name or "").split(",") if n.strip()]
    if names and len(names) != len(checkpoints):
        raise ValueError(f"--run_name has {len(names)} names for {len(checkpoints)} checkpoints.")
    names = names or [_default_run_name(c) for c in checkpoints]

    def evaluate(checkpoint: str, run_name: str) -> dict:
        def instructions():
            """The task text per env after a reset: --policy_language_instruction for all, or each env's own text."""
            if args_cli.policy_language_instruction is not None:
                return args_cli.policy_language_instruction
            if hasattr(env_cfg, "task_text"):
                return [env_cfg.task_text(env, e) for e in range(env.num_envs)]
            return getattr(env_cfg, "task_description", None)

        restart_randomization(env, env_cfg)
        with torch.inference_mode():
            obs_dict, _ = reset_rollout_round(env, 0)
        start_episode = args_cli.restart_episode
        if start_episode:
            # Every finished episode resets the env twice: IsaacLab's auto-reset when it ends, then the reset that
            # starts the next round. Replaying those resets (without stepping) puts every RNG -- the global seeds,
            # the light and reference-form streams, the Cup Pyramid per-episode seeds -- where episode N starts.
            # Exact for one env; with several envs the order of auto-resets depends on the outcomes.
            if env.num_envs != 1:
                raise ValueError("--restart_episode needs --num_envs 1.")
            if not 0 < start_episode < max_episode_count:
                raise ValueError(f"--restart_episode must be in 1..{max_episode_count - 1}, got {start_episode}.")
            print(f"[infer] fast-forwarding to episode {start_episode} ({2 * start_episode} resets)...", flush=True)
            with torch.inference_mode():
                for _ in range(2 * start_episode - 1):
                    obs_dict, _ = env.reset()
                # The last one is the explicit reset that starts round `start_episode` (counted-episode factors).
                obs_dict, _ = reset_rollout_round(env, start_episode)
        language_instruction = instructions()
        policy_obs_dict = preprocess_obs_dict(obs_dict["policy"], language_instruction)
        camera_infos = get_camera_infos(env, policy_obs_dict)
        print(f"[infer] camera_infos = {camera_infos}; loading policy {checkpoint} ...", flush=True)

        policy = LeRobotSyncPolicy(
            policy_type=get_policy_type(args_cli.policy_type),
            pretrained_name_or_path=checkpoint,
            camera_infos=camera_infos,
            actions_per_chunk=args_cli.policy_action_horizon,
            device=args_cli.device,
            debug_policy_shapes=args_cli.debug_policy_shapes,
        )

        with torch.inference_mode():
            run, rollout_log = make_run_writer(env_cfg, task_id, env, policy, checkpoint, run_name)

        rate_limiter = None if args_cli.no_rate_limit else RateLimiter(args_cli.step_hz)
        controller = None
        if not args_cli.headless:
            controller = Controller()
            controller.reset()
            setup_dual_viewports()

        # What is recorded each step.
        object_names = [n for n in getattr(env_cfg, "tracked_object_names", []) if n in env.scene.rigid_objects]
        has_progress = hasattr(env_cfg, "task_progress")
        num_task_steps = getattr(env_cfg, "num_task_steps", None) if has_progress else None
        object_references = getattr(env_cfg, "object_references", None)
        step_dt = float(env.step_dt)
        frame_every = max(1, round(1.0 / (step_dt * args_cli.video_fps)))
        video_fps = 1.0 / (step_dt * frame_every)
        cam_front = "front" if "front" in camera_infos else next(iter(camera_infos))
        cam_wrist = "wrist" if "wrist" in camera_infos else None
        print(
            f"[infer] video={args_cli.video} at {video_fps:.1f} fps (every {frame_every} steps), "
            f"objects={object_names}, progress={'yes' if has_progress else 'no'}",
            flush=True,
        )

        def episode_seed(e: int) -> int | None:
            if hasattr(env_cfg, "episode_seed"):
                return int(env_cfg.episode_seed(env, e))
            return None

        # Parallel evaluation as in scripts/rollout.py: num_envs episodes per synchronized round; each env's
        # FIRST outcome is latched via done_mask, and nothing of an env is recorded after it is done (IsaacLab
        # auto-resets it in the same step).
        num_envs = env.num_envs
        success_count, episodes_done = 0, start_episode
        run_start = time.time()
        needs_reset = False
        while simulation_app.is_running():
            if episodes_done >= max_episode_count:
                break
            batch = min(num_envs, max_episode_count - episodes_done)
            print(f"[infer] episodes {episodes_done + 1}-{episodes_done + batch} of {max_episode_count} ({num_envs} env(s))", flush=True)

            if needs_reset:
                with torch.inference_mode():
                    obs_dict, _ = reset_rollout_round(env, episodes_done)
            needs_reset = True
            with torch.inference_mode():
                round_factors = start_factors(env.scene, env_cfg, range(batch))
            language_instruction = instructions()
            seeds = [episode_seed(e) for e in range(batch)]
            policy.reset()
            if controller:
                controller.reset()
            recorders = [
                run.new_episode(episodes_done + e, e, video_fps=video_fps, video_scale=args_cli.video_scale, num_task_steps=num_task_steps)
                for e in range(batch)
            ]
            done_mask = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
            success_mask = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
            # A final partial round still steps the full batch; only the first `batch` envs are counted.
            done_mask[batch:] = True
            round_start = time.time()
            step = 0

            while simulation_app.is_running():
                with torch.inference_mode():
                    if controller and controller.reset_state:
                        controller.reset()
                        break

                    policy_obs_dict = preprocess_obs_dict(obs_dict["policy"], language_instruction)
                    t0 = time.perf_counter()
                    actions = policy.get_action(policy_obs_dict)
                    infer_ms = (time.perf_counter() - t0) * 1000.0

                    # Record what the policy saw and did at this step, for every env still running.
                    active = [e for e in range(batch) if not bool(done_mask[e])]
                    if active:
                        state = policy_obs_dict["joint_pos"].cpu().numpy()
                        origins = env.scene.env_origins
                        if object_names:
                            pos = torch.stack(
                                [env.scene[n].data.root_pos_w - origins for n in object_names], dim=1
                            ).cpu().numpy()
                            quat = torch.stack([env.scene[n].data.root_quat_w for n in object_names], dim=1).cpu().numpy()
                        else:
                            pos = quat = np.zeros((num_envs, 0, 3))
                        progress = env_cfg.task_progress(env).cpu().numpy() if has_progress else None
                        act_np = actions.numpy()
                        take_frame = step % frame_every == 0
                        if take_frame:
                            front = policy_obs_dict[cam_front].cpu().numpy().astype(np.uint8)
                            wrist = policy_obs_dict[cam_wrist].cpu().numpy().astype(np.uint8) if cam_wrist else None
                        for e in active:
                            rec = recorders[e]
                            p = int(progress[e]) if progress is not None else None
                            rec.add_step(step * step_dt, state[e], act_np[e], pos[e], quat[e], p, infer_ms)
                            if take_frame:
                                text = f"ep{episodes_done + e:03d}  t={step * step_dt:5.1f}s"
                                if p is not None:
                                    text += f"  progress {p}/{num_task_steps}"
                                text += "  grip " + ("close" if act_np[e, 7] < 0 else "open")
                                rec.add_frame(front[e], wrist[e] if wrist is not None else None, text)

                    obs_dict, _, reset_terminated, reset_time_outs, _ = env.step(actions.to(env.device))
                    step += 1

                    newly_done = (reset_terminated | reset_time_outs) & ~done_mask
                    success_mask |= reset_terminated & newly_done
                    done_mask |= reset_terminated | reset_time_outs
                    if bool(done_mask[:batch].all()):
                        break
                    if rate_limiter:
                        rate_limiter.sleep(env)

            round_wall = time.time() - round_start
            for e in range(batch):
                status = "succeeded" if success_mask[e] else "failed" if done_mask[e] else "aborted"
                instruction = language_instruction[e] if isinstance(language_instruction, list) else language_instruction
                rollout_log.write_episode(episodes_done + e, status, round_factors[e], instruction)
                row = run.finish_episode(
                    recorders[e],
                    status=status,
                    step_dt=step_dt,
                    episode_seed=seeds[e],
                    factors=round_factors[e],
                    instruction=instruction,
                    form=instruction_form(instruction, object_references),
                    object_names=object_names,
                    wall_time_s=round_wall,
                )
                print(
                    f"[infer] ep{episodes_done + e:03d} {status:9s} {row['duration_s']:6.1f}s"
                    + (f" progress {row['progress_max']}/{num_task_steps}" if row.get("progress_max") is not None else "")
                    + (f" tags={row['failure_tags']}" if row["failure_tags"] else ""),
                    flush=True,
                )
            rollout_log.flush()

            round_success = int(success_mask[:batch].sum().item())
            success_count += round_success
            episodes_done += batch
            print(
                f"[infer] cumulative success rate: {success_count / (episodes_done - start_episode):.3f}"
                f" [{success_count}/{episodes_done - start_episode}]",
                flush=True,
            )

        rollout_log.close()
        run.cleanup()
        run.contact_sheet()
        summary = run.summary(light_ranges=_light_ranges(env_cfg), wall_time_s=time.time() - run_start, step_dt=step_dt)
        lo, hi = summary["success_rate_wilson95"]
        rate = summary["success_rate"]
        print(
            f"[infer] Final success rate: {rate if rate is None else f'{rate:.3f}'} "
            f"[{summary['successes']}/{summary['episodes_finished']}], Wilson 95% CI [{lo:.3f}, {hi:.3f}]",
            flush=True,
        )
        print(f"[infer] failure tags: {summary['failure_tags']}", flush=True)
        print(f"[infer] wrote {run.root} ({summary['disk_mb']} MB)", flush=True)
        print(
            f"[infer] coverage check: uv run python scripts/store.py compare --store stores/<repo_name> "
            f"--spec <your spec>.ttl --rollout-log {rollout_log.path}",
            flush=True,
        )
        del policy
        torch.cuda.empty_cache()
        return summary

    results, failed = [], []
    for checkpoint, run_name in zip(checkpoints, names):
        if not simulation_app.is_running():
            break
        print(f"[infer] === {run_name} ({checkpoint}) ===", flush=True)
        try:
            summary = evaluate(checkpoint, run_name)
            results.append((run_name, summary))
        except Exception:
            traceback.print_exc()
            failed.append(run_name)
            print(f"[infer] FAILED {run_name}", flush=True)
    for run_name, summary in results:
        lo, hi = summary["success_rate_wilson95"]
        rate = summary["success_rate"]
        print(
            f"[infer] SWEEP {run_name}: {summary['successes']}/{summary['episodes_finished']}"
            f" = {rate if rate is None else f'{rate:.3f}'} (Wilson 95% [{lo:.3f}, {hi:.3f}])",
            flush=True,
        )
    for run_name in failed:
        print(f"[infer] SWEEP {run_name}: FAILED", flush=True)

    env.close()
    simulation_app.close()
    if failed:
        raise RuntimeError(f"{len(failed)} checkpoint(s) failed: {failed}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        # Isaac Sim can hang on shutdown after an error; exit hard so the shell sees the failure.
        os._exit(1)
