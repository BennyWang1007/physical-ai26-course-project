#!/usr/bin/env python3
"""Write summary.json for inference run folders that have episodes.csv but no summary (runs stopped early).

Same fields as RunWriter.summary() (scripts/infer_io.py) except wall/sim time, which are unknown, and the light bins,
which are taken from the episodes. The file carries "rebuilt_from_episodes_csv": true and the episode range.

  python scripts/rebuild_summary.py <run folder>... [--min-episodes 5] [--dry-run]
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer_io import _light_bins, _rate_by, wilson_ci


def conv(v):
    if v is None or v == "":
        return None
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def build(folder: Path) -> dict | None:
    rows = [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(open(folder / "episodes.csv"))]
    cfg = json.loads((folder / "config.json").read_text()) if (folder / "config.json").exists() else {}
    fin = [r for r in rows if r["status"] != "aborted"]
    succ = [r for r in fin if r["status"] == "succeeded"]
    n, k = len(fin), len(succ)
    eps = sorted(r["episode"] for r in rows)
    out = {
        "note": "rebuilt from episodes.csv: the run was stopped early", "rebuilt_from_episodes_csv": True,
        "episode_range": [eps[0], eps[-1]] if eps else None,
        "run": cfg.get("run_name") or folder.parent.name, "task": cfg.get("task"), "seed": cfg.get("seed"),
        "episodes_finished": n, "episodes_aborted": len(rows) - n, "successes": k,
        "success_rate": k / n if n else None, "success_rate_wilson95": list(wilson_ci(k, n)),
    }
    tts = [r["time_to_success_s"] for r in succ if r.get("time_to_success_s") is not None]
    if tts:
        out["time_to_success_s"] = {"mean": float(np.mean(tts)), "median": float(np.median(tts)), "min": float(np.min(tts)), "max": float(np.max(tts))}
    prog = [r["progress_final"] for r in fin if r.get("progress_final") is not None]
    if prog:
        out["progress_final_histogram"] = {str(v): prog.count(v) for v in sorted(set(prog))}
        out["progress_max_mean"] = float(np.mean([r["progress_max"] for r in fin]))
    tags: dict[str, int] = {}
    for r in fin:
        for t in filter(None, (r.get("failure_tags") or "").split(";")):
            tags[t] = tags.get(t, 0) + 1
    out["failure_tags"] = dict(sorted(tags.items(), key=lambda x: -x[1]))
    out["by_instruction_form"] = _rate_by(fin, lambda r: r.get("instruction_form"))
    out["by_light"] = _light_bins(fin, {})
    ms = [r["infer_ms_mean"] for r in fin if r.get("infer_ms_mean") is not None]
    if ms:
        out["infer_ms_mean"] = float(np.mean(ms))
        out["infer_ms_p95_mean"] = float(np.mean([r["infer_ms_p95"] for r in fin if r.get("infer_ms_p95") is not None]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+"); ap.add_argument("--min-episodes", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for f in map(Path, a.folders):
        if (f / "summary.json").exists() or not (f / "episodes.csv").exists():
            print("skip (has summary / no csv):", f); continue
        s = build(f)
        if s["episodes_finished"] < a.min_episodes:
            print("skip (< min episodes):", f, s["episodes_finished"]); continue
        print(f"{'would write' if a.dry_run else 'wrote'} {f.parent.name}/{f.name}: {s['successes']}/{s['episodes_finished']} eps {s['episode_range']}")
        if not a.dry_run:
            (f / "summary.json").write_text(json.dumps(s, indent=2))
