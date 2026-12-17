"""ASL's ``run_batch`` for the Isaac Lab cup pyramid: run one policy on a set of episodes over several GPUs.

Replaces ``asl.runner.run_batch`` (RoboSimStudio's ``bench_run.py``) in ``run_asl_cup.py``. The episodes are split
over one ``episode_worker.py`` per GPU in ``ASL_CUP_GPUS`` (comma-separated CUDA indices; default ``0``); each worker
starts its own Isaac Sim server. The workers' rows are merged into ``<out_dir>/<name>/episode_results.jsonl``, the
file ASL reads; an episode a worker never reported counts as a failure (``Batch.requested``).
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _log(msg: str) -> None:
    print(f"[asl-cup {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gpus() -> list[str]:
    return [g.strip() for g in os.environ.get("ASL_CUP_GPUS", "0").split(",") if g.strip()]


def split(ids: list[int], n: int) -> list[list[int]]:
    parts = [ids[i::n] for i in range(n)]
    return [p for p in parts if p]


def run_batch(cfg, graph_dir, episodes, out_dir, name, *, record=False, capture=True, cameras=None):
    """``asl.runner.run_batch``'s signature; returns an ``asl.runner.Batch``."""
    from asl.runner import Batch, episode_ids, read_batch

    del record, capture, cameras  # outcome-only feedback: no capture, no video
    out_dir = Path(out_dir).resolve()
    ids = list(episode_ids(episodes))
    batch_dir = out_dir / name
    shutil.rmtree(batch_dir, ignore_errors=True)
    batch_dir.mkdir(parents=True)
    policy = out_dir / f"{name}_policy"
    if policy.exists():
        shutil.rmtree(policy)
    shutil.copytree(graph_dir, policy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    devices = gpus()
    parts = split(ids, len(devices))
    _log(f"{name}: {len(ids)} episodes over {len(parts)} GPU(s) {devices[: len(parts)]}")
    procs = []
    for w, (gpu, part) in enumerate(zip(devices, parts)):
        shard = batch_dir / "shards" / f"{w:02d}"
        shard.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1",
                   PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, str(HERE / "episode_worker.py"), "--policy", str(policy), "--episodes",
               ",".join(map(str, part)), "--out", str(batch_dir), "--worker", str(w)]
        log = (shard / "worker.log").open("w")
        procs.append((w, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                          start_new_session=True)))
    deadline = time.time() + float(cfg.execution.timeout_s)
    while any(p.poll() is None for _, p in procs):
        if time.time() > deadline:
            _log(f"{name}: batch exceeded {cfg.execution.timeout_s:.0f} s; stopping the workers")
            for _, p in procs:
                if p.poll() is None:
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            time.sleep(30)
            for _, p in procs:
                if p.poll() is None:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            break
        time.sleep(10)
    for w, p in procs:
        if p.returncode not in (0, None):
            _log(f"{name}: worker {w} exited {p.returncode}; see {batch_dir / 'shards' / f'{w:02d}' / 'worker.log'}")
    rows = []
    for path in sorted((batch_dir / "shards").glob("*/episode_results.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows.sort(key=lambda r: int(r["episode_id"]))
    with (batch_dir / "episode_results.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    slots = [r.get("harness", {}).get("slots_filled") for r in rows]
    _log(f"{name}: {sum(1 for r in rows if r.get('success'))}/{len(ids)} success; slots filled {slots}")
    batch = read_batch(batch_dir)
    batch.requested = len(ids)
    if not batch.rows:
        raise RuntimeError(f"no episode results for {name}; see {batch_dir / 'shards'}")
    return batch
