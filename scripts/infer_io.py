"""Output side of ``scripts/infer.py``: per-episode folders, videos, trajectories, metrics and the run summary.

No Isaac Sim / Isaac Lab import here, so the module can be read and reused (for example to rebuild
``summary.json`` from ``episodes.csv``) outside the simulator environment.

Layout of one run (``RunWriter.root``)::

    <output_dir>/<run_name>/<eval>_seed<seed>_<YYYYmmdd-HHMMSS>/
    ├── config.json        CLI flags, checkpoint (+ HF revision), git commit, eval file SHA-256, GPU
    ├── rollout.jsonl      same format as scripts/rollout.py (store.py compare --rollout-log)
    ├── episodes.csv       one row per episode
    ├── summary.json       success rate (+ Wilson 95 % CI), times, progress, failure tags, by-factor rates
    ├── contact_sheet.png  first | last front frame of every episode, green = success, red = fail
    ├── success/ep003_s<episode_seed>/{video.mp4, trajectory.npz, meta.json}
    ├── fail/ep001_s<episode_seed>/...
    └── aborted/...
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np

STATUS_DIRS = {"succeeded": "success", "failed": "fail", "aborted": "aborted"}

# A tracked object whose root drops this far below its start height has fallen off the counter.
FELL_DROP_M = 0.15
# Objects that never moved more than this were never touched.
UNTOUCHED_M = 0.01

THUMB_W, THUMB_H = 160, 120


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion (95 % by default)."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def instruction_form(instruction: str | None, object_references: dict[str, dict[str, str]] | None) -> str | None:
    """``name``, ``color`` or ``mixed``: which reference form the episode text uses (Object Properties axis)."""
    if not instruction or not object_references:
        return None
    forms = set()
    for phrases in object_references.values():
        for form, phrase in phrases.items():
            if phrase and phrase in instruction:
                forms.add(form)
    if len(forms) == 1:
        return forms.pop()
    return "mixed" if forms else None


def _overlay(frame: np.ndarray, text: str) -> np.ndarray:
    try:
        import cv2
    except ImportError:
        return frame
    frame = np.ascontiguousarray(frame)
    scale = max(0.4, frame.shape[0] / 960)
    cv2.putText(frame, text, (8, int(24 * scale / 0.5)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, (8, int(24 * scale / 0.5)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    if img.shape[1] == w and img.shape[0] == h:
        return img
    try:
        import cv2

        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    except ImportError:  # nearest neighbour fallback
        ys = np.linspace(0, img.shape[0] - 1, h).astype(int)
        xs = np.linspace(0, img.shape[1] - 1, w).astype(int)
        return img[ys][:, xs]


class EpisodeRecorder:
    """Buffers one episode of one env: streams the video to disk, keeps the trajectory in memory."""

    def __init__(
        self,
        tmp_dir: Path,
        episode: int,
        env_id: int,
        *,
        video: bool,
        video_fps: float,
        video_scale: float,
        num_task_steps: int | None,
    ):
        self.dir = tmp_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.episode = episode
        self.env_id = env_id
        self.video = video
        self.video_fps = video_fps
        self.video_scale = video_scale
        self.num_task_steps = num_task_steps
        self._writer = None
        self.first_front: np.ndarray | None = None
        self.last_front: np.ndarray | None = None
        self.t: list[float] = []
        self.state: list[np.ndarray] = []
        self.action: list[np.ndarray] = []
        self.obj_pos: list[np.ndarray] = []
        self.obj_quat: list[np.ndarray] = []
        self.progress: list[int] = []
        self.infer_ms: list[float] = []

    # --- per step -------------------------------------------------------------------------------------

    def add_frame(self, front: np.ndarray, wrist: np.ndarray | None, text: str) -> None:
        """``front`` / ``wrist``: HxWx3 uint8 RGB of what the policy saw at this step."""
        if self.first_front is None:
            self.first_front = _resize(front, THUMB_W, THUMB_H)
        self.last_front = front
        if not self.video:
            return
        panels = [front] if wrist is None else [front, _resize(wrist, front.shape[1], front.shape[0])]
        frame = np.concatenate(panels, axis=1)
        if self.video_scale != 1.0:
            w = int(round(frame.shape[1] * self.video_scale / 16) * 16)
            h = int(round(frame.shape[0] * self.video_scale / 16) * 16)
            frame = _resize(frame, w, h)
        frame = _overlay(frame, text)
        if self._writer is None:
            import imageio.v2 as imageio

            self._writer = imageio.get_writer(
                str(self.dir / "video.mp4"),
                fps=self.video_fps,
                codec="libx264",
                quality=None,
                pixelformat="yuv420p",
                macro_block_size=16,
                ffmpeg_params=["-crf", "23", "-preset", "veryfast"],
                ffmpeg_log_level="error",
            )
        self._writer.append_data(frame)

    def add_step(self, t: float, state, action, obj_pos, obj_quat, progress: int | None, infer_ms: float) -> None:
        self.t.append(t)
        self.state.append(np.asarray(state, dtype=np.float32))
        self.action.append(np.asarray(action, dtype=np.float32))
        self.obj_pos.append(np.asarray(obj_pos, dtype=np.float32))
        self.obj_quat.append(np.asarray(obj_quat, dtype=np.float32))
        if progress is not None:
            self.progress.append(int(progress))
        self.infer_ms.append(float(infer_ms))

    # --- end of episode --------------------------------------------------------------------------------

    def close_video(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def metrics(self, status: str, step_dt: float) -> dict:
        n = len(self.t)
        m: dict = {"steps": n, "duration_s": round(n * step_dt, 3)}
        m["time_to_success_s"] = m["duration_s"] if status == "succeeded" else None
        if n == 0:
            m["failure_tags"] = [] if status == "succeeded" else ["no_steps"]
            return m
        act = np.stack(self.action)
        state = np.stack(self.state)
        pos = np.stack(self.obj_pos)  # (T, n_obj, 3)

        grip_closed = act[:, 7] < 0
        m["gripper_close_events"] = int(np.sum(grip_closed[1:] & ~grip_closed[:-1]) + int(grip_closed[0]))
        arm = act[:, :7]
        m["action_delta_mean"] = float(np.linalg.norm(np.diff(arm, axis=0), axis=1).mean()) if n > 1 else 0.0
        m["action_jerk_mean"] = float(np.linalg.norm(np.diff(arm, n=3, axis=0), axis=1).mean()) if n > 3 else 0.0
        m["arm_path_rad"] = float(np.linalg.norm(np.diff(state[:, :7], axis=0), axis=1).sum()) if n > 1 else 0.0
        ms = np.asarray(self.infer_ms)
        m["infer_ms_mean"] = float(ms.mean())
        m["infer_ms_p95"] = float(np.percentile(ms, 95))
        m["infer_ms_max"] = float(ms.max())

        if pos.shape[1] > 0:
            disp = np.linalg.norm(pos - pos[:1], axis=2)  # (T, n_obj)
            m["object_max_displacement_m"] = float(disp.max())
            m["object_fell"] = bool(np.any(pos[:, :, 2] < pos[:1, :, 2] - FELL_DROP_M))
        else:
            m["object_max_displacement_m"] = None
            m["object_fell"] = False

        if self.progress:
            m["progress_max"] = int(max(self.progress))
            m["progress_final"] = int(self.progress[-1])
            m["progress_total"] = self.num_task_steps
        tags: list[str] = []
        if status == "failed":
            tags.append("timeout")
            if m["object_max_displacement_m"] is not None and m["object_max_displacement_m"] < UNTOUCHED_M:
                tags.append("objects_untouched")
            if m["gripper_close_events"] == 0:
                tags.append("gripper_never_closed")
            if self.progress:
                tags.append(f"stalled_at_{m['progress_final']}of{self.num_task_steps}")
                if m["progress_max"] > m["progress_final"]:
                    tags.append("regressed")
        if m["object_fell"]:
            tags.append("object_fell")
        m["failure_tags"] = tags
        return m

    def save_trajectory(self, object_names: list[str]) -> None:
        if not self.t:
            return
        arrays = {
            "t": np.asarray(self.t, dtype=np.float32),
            "state": np.stack(self.state),
            "action": np.stack(self.action),
            "object_pos": np.stack(self.obj_pos),
            "object_quat": np.stack(self.obj_quat),
            "infer_ms": np.asarray(self.infer_ms, dtype=np.float32),
            "object_names": np.asarray(object_names),
        }
        if self.progress:
            arrays["progress"] = np.asarray(self.progress, dtype=np.int16)
        np.savez_compressed(self.dir / "trajectory.npz", **arrays)


class RunWriter:
    """Owns the run folder: config, per-episode folders, episodes.csv, summary.json, contact sheet."""

    def __init__(self, root: Path, config: dict, *, video_mode: str, save_trajectory: bool):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        for d in STATUS_DIRS.values():
            (self.root / d).mkdir(exist_ok=True)
        self.tmp = self.root / "_tmp"
        self.tmp.mkdir(exist_ok=True)
        self.video_mode = video_mode
        self.save_trajectory = save_trajectory
        self.config = config
        (self.root / "config.json").write_text(json.dumps(config, indent=2, default=str))
        self.rows: list[dict] = []
        self.thumbs: list[tuple[np.ndarray | None, np.ndarray | None, str, str]] = []

    def new_episode(self, episode: int, env_id: int, *, video_fps: float, video_scale: float, num_task_steps):
        return EpisodeRecorder(
            self.tmp / f"ep{episode:03d}",
            episode,
            env_id,
            video=self.video_mode != "none",
            video_fps=video_fps,
            video_scale=video_scale,
            num_task_steps=num_task_steps,
        )

    def finish_episode(
        self,
        rec: EpisodeRecorder,
        *,
        status: str,
        step_dt: float,
        episode_seed: int | None,
        factors: dict,
        instruction: str | None,
        form: str | None,
        object_names: list[str],
        wall_time_s: float,
    ) -> dict:
        rec.close_video()
        metrics = rec.metrics(status, step_dt)
        name = f"ep{rec.episode:03d}" + (f"_s{episode_seed}" if episode_seed is not None and episode_seed >= 0 else "")
        dest = self.root / STATUS_DIRS[status] / name
        if self.video_mode == "fail" and status == "succeeded":
            (rec.dir / "video.mp4").unlink(missing_ok=True)
        if self.save_trajectory:
            rec.save_trajectory(object_names)
        meta = {
            "episode": rec.episode,
            "env_id": rec.env_id,
            "status": status,
            "episode_seed": episode_seed,
            "instruction": instruction,
            "instruction_form": form,
            "factors": factors,
            "metrics": metrics,
            "wall_time_s": round(wall_time_s, 2),
        }
        (rec.dir / "meta.json").write_text(json.dumps(meta, indent=2))
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(rec.dir), str(dest))

        row = {
            "episode": rec.episode,
            "env_id": rec.env_id,
            "status": status,
            "episode_seed": episode_seed,
            "steps": metrics.get("steps"),
            "duration_s": metrics.get("duration_s"),
            "time_to_success_s": metrics.get("time_to_success_s"),
            "progress_max": metrics.get("progress_max"),
            "progress_final": metrics.get("progress_final"),
            "failure_tags": ";".join(metrics.get("failure_tags", [])),
            "gripper_close_events": metrics.get("gripper_close_events"),
            "object_max_displacement_m": metrics.get("object_max_displacement_m"),
            "action_delta_mean": metrics.get("action_delta_mean"),
            "action_jerk_mean": metrics.get("action_jerk_mean"),
            "arm_path_rad": metrics.get("arm_path_rad"),
            "infer_ms_mean": metrics.get("infer_ms_mean"),
            "infer_ms_p95": metrics.get("infer_ms_p95"),
            "wall_time_s": round(wall_time_s, 2),
            "instruction_form": form,
            "instruction": instruction,
        }
        for light, (intensity, temperature) in factors.get("lighting", {}).items():
            row[f"{light}.intensity"] = intensity
            row[f"{light}.color_temperature"] = temperature
        for obj, p in factors.get("object_position", {}).items():
            row[f"{obj}.x"], row[f"{obj}.y"], row[f"{obj}.z"] = p
        row["dir"] = str(dest.relative_to(self.root))
        self.rows.append(row)
        self.thumbs.append((rec.first_front, rec.last_front, status, f"ep{rec.episode:03d}"))
        self._write_csv()
        return row

    def _write_csv(self) -> None:
        keys: list[str] = []
        for row in self.rows:
            keys += [k for k in row if k not in keys]
        with (self.root / "episodes.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in sorted(self.rows, key=lambda r: r["episode"]):
                w.writerow(row)

    # --- end of run --------------------------------------------------------------------------------------

    def contact_sheet(self, cols: int = 5) -> None:
        tiles = []
        colors = {"succeeded": (40, 180, 70), "failed": (220, 50, 50), "aborted": (150, 150, 150)}
        for first, last, status, label in sorted(self.thumbs, key=lambda x: x[3]):
            if first is None:
                continue
            pair = np.concatenate([first, _resize(last, THUMB_W, THUMB_H)], axis=1)
            tile = np.zeros((THUMB_H + 8, 2 * THUMB_W + 8, 3), dtype=np.uint8)
            tile[:] = colors[status]
            tile[4:-4, 4:-4] = pair
            tiles.append(_overlay(tile, label))
        if not tiles:
            return
        while len(tiles) % cols:
            tiles.append(np.full_like(tiles[0], 255))
        rows = [np.concatenate(tiles[i : i + cols], axis=1) for i in range(0, len(tiles), cols)]
        import imageio.v2 as imageio

        imageio.imwrite(self.root / "contact_sheet.png", np.concatenate(rows, axis=0))

    def summary(self, *, light_ranges: dict | None, wall_time_s: float, step_dt: float) -> dict:
        finished = [r for r in self.rows if r["status"] != "aborted"]
        succ = [r for r in finished if r["status"] == "succeeded"]
        n, k = len(finished), len(succ)
        out: dict = {
            "run": self.config.get("run_name"),
            "task": self.config.get("task"),
            "seed": self.config.get("seed"),
            "episodes_finished": n,
            "episodes_aborted": len(self.rows) - n,
            "successes": k,
            "success_rate": k / n if n else None,
            "success_rate_wilson95": list(wilson_ci(k, n)),
        }
        tts = [r["time_to_success_s"] for r in succ]
        if tts:
            out["time_to_success_s"] = {
                "mean": float(np.mean(tts)),
                "median": float(np.median(tts)),
                "min": float(np.min(tts)),
                "max": float(np.max(tts)),
            }
        prog = [r["progress_final"] for r in finished if r.get("progress_final") is not None]
        if prog:
            out["progress_final_histogram"] = {str(v): prog.count(v) for v in sorted(set(prog))}
            out["progress_max_mean"] = float(np.mean([r["progress_max"] for r in finished]))
        tags: dict[str, int] = {}
        for r in finished:
            for t in filter(None, r["failure_tags"].split(";")):
                tags[t] = tags.get(t, 0) + 1
        out["failure_tags"] = dict(sorted(tags.items(), key=lambda x: -x[1]))
        out["by_instruction_form"] = _rate_by(finished, lambda r: r.get("instruction_form"))
        out["by_light"] = _light_bins(finished, light_ranges or {})
        ms = [r["infer_ms_mean"] for r in finished if r.get("infer_ms_mean") is not None]
        if ms:
            out["infer_ms_mean"] = float(np.mean(ms))
            out["infer_ms_p95_mean"] = float(np.mean([r["infer_ms_p95"] for r in finished]))
        sim_s = sum((r["steps"] or 0) for r in self.rows) * step_dt
        out["wall_time_s"] = round(wall_time_s, 1)
        out["sim_time_s"] = round(sim_s, 1)
        out["sim_speed_x_realtime"] = round(sim_s / wall_time_s, 3) if wall_time_s > 0 else None
        out["disk_mb"] = round(sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file()) / 2**20, 1)
        (self.root / "summary.json").write_text(json.dumps(out, indent=2))
        return out

    def cleanup(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)


def _rate_by(rows: list[dict], key) -> dict:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(str(key(r)), []).append(r)
    return {
        g: {"n": len(rs), "successes": sum(r["status"] == "succeeded" for r in rs),
            "rate": sum(r["status"] == "succeeded" for r in rs) / len(rs)}
        for g, rs in sorted(groups.items())
    }


def _light_bins(rows: list[dict], ranges: dict, bins: int = 3) -> dict:
    """Success rate per light-intensity bin, per colour-temperature bin and per (intensity, temperature) cell.

    ``ranges``: ``{"intensity": (lo, hi), "color_temperature": (lo, hi)}`` of the eval file; missing ranges are
    taken from the episodes. Bins are equal width (3 x 3 matches the Cup Pyramid light grid).
    """
    out: dict = {}
    for light_col in sorted({k.rsplit(".", 1)[0] for r in rows for k in r if k.endswith(".intensity")}):
        edges = {}
        for factor in ("intensity", "color_temperature"):
            vals = [r[f"{light_col}.{factor}"] for r in rows if r.get(f"{light_col}.{factor}") is not None]
            if not vals:
                continue
            lo, hi = ranges.get(factor) or (min(vals), max(vals))
            edges[factor] = np.linspace(lo, hi, bins + 1)

        def label(r, factor):
            v = r.get(f"{light_col}.{factor}")
            if v is None or factor not in edges:
                return None
            e = edges[factor]
            i = int(np.clip(np.searchsorted(e, v, side="right") - 1, 0, bins - 1))
            return f"[{e[i]:.0f},{e[i + 1]:.0f}]"

        out[light_col] = {
            "intensity": _rate_by(rows, lambda r: label(r, "intensity")),
            "color_temperature": _rate_by(rows, lambda r: label(r, "color_temperature")),
            "grid": _rate_by(rows, lambda r: f"{label(r, 'intensity')}x{label(r, 'color_temperature')}"),
        }
    return out
