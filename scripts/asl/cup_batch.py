"""ASL's ``run_batch`` for the Isaac Lab cup pyramid: run one policy on a set of episodes over several GPUs.

Replaces ``asl.runner.run_batch`` (RoboSimStudio's ``bench_run.py``) in ``run_asl_cup.py``. Episodes go to a pool
of ``episode_worker.py --serve`` processes, ``ASL_CUP_SLOTS_PER_GPU`` (default 1) on each GPU of ``ASL_CUP_GPUS``
(comma-separated CUDA indices; default ``0``). Each worker owns an Isaac Sim server and SAM3, and the pool stays up
across batches, so only the first batch pays the ~90 s start-up. Episodes are handed out one at a time to whichever
worker is free, so a slow episode does not hold back the rest of its share. The workers' rows are merged into
``<out_dir>/<name>/episode_results.jsonl``, the file ASL reads; an episode no worker reported counts as a failure
(``Batch.requested``).
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
READY = "ASL_WORKER_READY"
DONE = "ASL_JOB_DONE"


def _log(msg: str) -> None:
    print(f"[asl-cup {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gpus() -> list[str]:
    return [g.strip() for g in os.environ.get("ASL_CUP_GPUS", "0").split(",") if g.strip()]


def slots_per_gpu() -> int:
    return max(1, int(os.environ.get("ASL_CUP_SLOTS_PER_GPU", "1")))


class Worker:
    """One ``episode_worker.py --serve`` process: its sim server, SAM3 and a job channel on stdin/stdout."""

    def __init__(self, slot: int, gpu: str) -> None:
        self.slot, self.gpu = slot, gpu
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue = queue.Queue()

    def start(self) -> None:
        from episode_worker import local_root

        self.log = local_root() / "pool" / f"slot{self.slot:02d}.log"
        self.log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=self.gpu, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1",
                   PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, str(HERE / "episode_worker.py"), "--serve", "--worker", str(self.slot),
               "--log", str(self.log)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1, env=env, start_new_session=True)
        self.lines = queue.Queue()
        threading.Thread(target=self._read, args=(self.proc, self.lines), daemon=True).start()

    @staticmethod
    def _read(proc: subprocess.Popen, lines: queue.Queue) -> None:
        for line in proc.stdout:
            lines.put(line.strip())
        lines.put(None)  # EOF: the worker is gone

    def wait_for(self, marker: str, deadline: float) -> str | None:
        """The next stdout line starting with ``marker``; None if the worker died or the deadline passed."""
        while True:
            left = deadline - time.time()
            if left <= 0:
                return None
            try:
                line = self.lines.get(timeout=min(left, 30.0))
            except queue.Empty:
                continue
            if line is None:
                return None
            if line.startswith(marker):
                return line

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def send(self, job: dict) -> None:
        self.proc.stdin.write(json.dumps(job) + "\n")
        self.proc.stdin.flush()

    def kill(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(self.proc.pid, sig)
                except ProcessLookupError:
                    return
                try:
                    self.proc.wait(timeout=30)
                    return
                except subprocess.TimeoutExpired:
                    continue

    def close(self) -> None:
        if self.alive():
            try:
                self.send({"cmd": "close"})
                self.proc.stdin.close()
                self.proc.wait(timeout=240)
            except Exception:  # noqa: BLE001
                pass
        self.kill()


_POOL: list[Worker] = []


def _close_pool() -> None:
    for w in _POOL:
        w.close()


atexit.register(_close_pool)


def _ensure_pool(deadline: float) -> list[Worker]:
    """Start the pool on first use, and restart any worker that has died; returns the workers that are ready."""
    if not _POOL:
        devices = gpus()
        per = slots_per_gpu()
        _POOL.extend(Worker(i, devices[i % len(devices)]) for i in range(len(devices) * per))
    starting = [w for w in _POOL if not w.alive()]
    # One at a time: Kit start-ups that overlap can hang (4 at once on cp18: one never got ready in 20 min).
    for w in starting:
        for attempt in (1, 2):
            w.start()
            if w.wait_for(READY, min(deadline, time.time() + 600)) is not None:
                break
            _log(f"worker slot {w.slot} (GPU {w.gpu}) did not start (attempt {attempt}); see {w.log}")
            w.kill()
    ready = [w for w in _POOL if w.alive()]
    if starting:
        _log(f"pool: {len(ready)}/{len(_POOL)} workers ready ({slots_per_gpu()} per GPU on {gpus()})")
    return ready


def run_batch(cfg, graph_dir, episodes, out_dir, name, *, record=False, capture=True, cameras=None):
    """``asl.runner.run_batch``'s signature; returns an ``asl.runner.Batch``."""
    from asl.runner import episode_ids, read_batch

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
    deadline = time.time() + float(cfg.execution.timeout_s)
    workers = _ensure_pool(deadline)
    if not workers:
        raise RuntimeError("no ASL cup worker could start; see the pool logs under ASL_CUP_LOCAL")
    _log(f"{name}: {len(ids)} episodes over {len(workers)} worker(s)")
    todo: queue.Queue = queue.Queue()
    for eid in ids:
        todo.put(eid)
    t0 = time.time()

    def serve(w: Worker) -> None:
        while time.time() < deadline:
            try:
                eid = todo.get_nowait()
            except queue.Empty:
                return
            try:
                w.send({"policy": str(policy), "episodes": [eid], "out": str(batch_dir)})
            except (BrokenPipeError, OSError):
                todo.put(eid)
                return
            if w.wait_for(DONE, deadline) is None:
                if w.alive():  # the batch deadline passed mid-episode
                    _log(f"{name}: episode {eid} on slot {w.slot} still running at the deadline; stopping it")
                else:
                    _log(f"{name}: worker slot {w.slot} died during episode {eid}; see {w.log}")
                w.kill()
                return

    threads = [threading.Thread(target=serve, args=(w,), daemon=True) for w in workers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rows = []
    for path in sorted((batch_dir / "shards").glob("*/episode_results.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows.sort(key=lambda r: int(r["episode_id"]))
    with (batch_dir / "episode_results.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    slots = [r.get("harness", {}).get("slots_filled") for r in rows]
    _log(f"{name}: {sum(1 for r in rows if r.get('success'))}/{len(ids)} success in {time.time() - t0:.0f} s; "
         f"slots filled {slots}")
    batch = read_batch(batch_dir)
    batch.requested = len(ids)
    if not batch.rows:
        raise RuntimeError(f"no episode results for {name}; see {batch_dir / 'shards'}")
    return batch
