"""Run one GaP policy on a list of ASL cup-pyramid episodes: the worker half of the ASL Isaac Lab adapter.

Starts its own sim server (``run_sim_server.sh``, Isaac Sim 5.1 on this worker's GPU), connects to it, and for each
episode: resets the scene to the episode's start state, runs the graph with ``gap.execute`` against the tools of
``cup_tools.py`` (trace in ``<out>/traces/<id>/``), lets the server hold the last command until the pyramid
settles or ``--settle-steps`` pass, and appends one result row in RoboSimStudio's format to
``<out>/shards/<worker>/episode_results.jsonl``. ASL's feedback reads the row (success, episode_length,
close_kind) and the trace (``dag_trace.json``, ``graph_result.json``).

Runs in the ASL venv (Python 3.12 with graph-as-policy, torch and transformers).

    python episode_worker.py --policy DIR --episodes 0,1,2 --out BATCH_DIR --worker 0
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import traceback
from multiprocessing.connection import Client
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cup_tools  # noqa: E402

READY = "ASL_SIM_SERVER_READY"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_server(out: Path, worker: int, max_steps: int, timeout_s: float = 1200.0):
    key = out / "shards" / f"{worker:02d}" / "authkey"
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_bytes(secrets.token_hex(16).encode())
    key.chmod(0o600)
    port = free_port()
    log_path = key.parent / "server.log"
    log = log_path.open("w")
    proc = subprocess.Popen(
        ["bash", str(HERE / "run_sim_server.sh"), str(port), str(key), "--max-steps", str(max_steps)],
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    t0 = time.time()
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"the sim server exited ({proc.returncode}) before it was ready; see {log_path}")
        if READY in log_path.read_text(errors="replace"):
            break
        if time.time() - t0 > timeout_s:
            proc.kill()
            raise RuntimeError(f"the sim server was not ready after {timeout_s:.0f} s; see {log_path}")
        time.sleep(2.0)
    conn = Client(("127.0.0.1", port), authkey=key.read_bytes().strip())
    return proc, cup_tools.SimClient(conn)


class Connector:
    """What gap.execute needs: a tool registry and an observation poll."""

    def __init__(self, sim: cup_tools.SimClient, sam3: cup_tools.Sam3) -> None:
        self.tool_registry = cup_tools.build_registry(sim, sam3)
        self._sim = sim

    def get_observation(self) -> dict:
        return {}


def run_episode(policy: Path, episode_id: int, out: Path, sim, sam3, wall_s: float, settle_steps: int) -> dict:
    import gap

    trace_dir = out / "traces" / f"{episode_id:04d}"
    trace_dir.mkdir(parents=True, exist_ok=True)
    started = sim.call("reset", episode_id=int(episode_id))
    box: dict = {}
    view = cup_tools.EpisodeView(sim)

    def target() -> None:
        try:
            box["result"] = gap.execute(
                str(policy / "workflow.json"), connector=Connector(view, sam3),
                inputs={"instruction": started["instruction"]}, trace_dir=str(trace_dir),
            )
        except BaseException as exc:  # noqa: BLE001 - recorded in the trace
            box["error"] = exc
            box["traceback"] = traceback.format_exc()

    thread = threading.Thread(target=target, name=f"gap-ep{episode_id}", daemon=True)
    t0 = time.time()
    thread.start()
    thread.join(timeout=wall_s)
    timed_out = thread.is_alive()
    view.close()
    trace: dict = {}
    result = box.get("result")
    if timed_out:
        trace["graph_result"] = {"still_running_at_episode_end": True, "close_kind": "wall_timeout"}
    elif result is not None:
        trace["graph_result"] = {"success": bool(result.success), "exit": result.exit_status,
                                 "duration_s": round(float(result.duration_s), 2)}
        failure = result.error
        if failure is not None:
            trace["graph_error"] = f"{type(failure).__name__}: {failure}"
            trace["graph_traceback"] = "".join(traceback.format_exception(type(failure), failure, failure.__traceback__))
    if "error" in box:
        trace["error"] = f"{type(box['error']).__name__}: {box['error']}"
        trace["traceback"] = box.get("traceback", "")
        trace.setdefault("graph_error", trace["error"])
        trace.setdefault("graph_traceback", trace["traceback"])
    if timed_out:
        # The graph thread cannot be killed; end the episode so its next motion raises, and move on.
        verdict = sim.call("finish", settle_steps=0)
        verdict["close_kind"] = "wall_timeout"
    else:
        verdict = sim.call("finish", settle_steps=int(settle_steps))
    trace["steps"] = verdict["steps"]
    (trace_dir / "graph_result.json").write_text(json.dumps(trace, indent=2, default=str))
    row = {
        "episode_id": int(episode_id),
        "seed": int(verdict["seed"]) % (1 << 31),
        "success": bool(verdict["success"]),
        "episode_length": int(verdict["steps"]),
        "reward": 1.0 if verdict["success"] else 0.0,
        "close_kind": verdict["close_kind"],
        "metrics": {},
        # Harness only: ASL's outcome-only feedback never renders these.
        "harness": {"slots_filled": verdict["slots_filled"], "wall_s": round(time.time() - t0, 1),
                    "full_seed": int(verdict["seed"]), "light": started.get("light")},
    }
    if trace.get("graph_error"):
        row["graph_error"] = str(trace["graph_error"])[:400]
    gr = trace.get("graph_result") or {}
    if gr.get("exit"):
        row["graph_exit"] = str(gr["exit"])
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--episodes", required=True, help="comma-separated ids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=7800)
    ap.add_argument("--settle-steps", type=int, default=120)
    ap.add_argument("--episode-wall-s", type=float, default=2700.0)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    out = Path(a.out).resolve()
    shard = out / "shards" / f"{a.worker:02d}"
    shard.mkdir(parents=True, exist_ok=True)
    rows_path = shard / "episode_results.jsonl"
    ids = [int(v) for v in a.episodes.split(",") if v.strip()]
    proc, sim = start_server(out, a.worker, a.max_steps)
    sam3 = cup_tools.Sam3()
    try:
        for eid in ids:
            print(f"[worker {a.worker}] episode {eid} start {time.strftime('%H:%M:%S')}", flush=True)
            try:
                row = run_episode(Path(a.policy).resolve(), eid, out, sim, sam3, a.episode_wall_s, a.settle_steps)
            except Exception as exc:  # noqa: BLE001 - an infrastructure failure: the episode counts as failed
                traceback.print_exc()
                row = {"episode_id": eid, "seed": 0, "success": False, "episode_length": 0, "reward": 0.0,
                       "close_kind": "harness_error", "metrics": {},
                       "harness": {"error": f"{type(exc).__name__}: {exc}"}}
                if proc.poll() is not None:
                    with rows_path.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    raise
            row["worker"] = a.worker
            with rows_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[worker {a.worker}] episode {eid} success={row['success']} steps={row['episode_length']} "
                  f"close={row['close_kind']} slots={row.get('harness', {}).get('slots_filled')}", flush=True)
    finally:
        try:
            sim.call("close")
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
