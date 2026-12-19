"""Run GaP policies on ASL cup-pyramid episodes: the worker half of the ASL Isaac Lab adapter.

Starts its own sim server (``run_sim_server.sh``, Isaac Sim 5.1 on this worker's GPU), connects to it, and for each
episode: resets the scene to the episode's start state, runs the graph with ``gap.execute`` against the tools of
``cup_tools.py``, lets the server hold the last command until the pyramid settles or ``--settle-steps`` pass, and
appends one result row in RoboSimStudio's format to ``<out>/shards/<slot>/episode_results.jsonl``. ASL's feedback
reads the row (success, episode_length, close_kind) and the trace (``dag_trace.json``, ``graph_result.json``).

The GaP tracer records every tool call with its arrays (a depth image per deprojection, ~150 MB an episode), so the
trace is written to local disk (``ASL_CUP_LOCAL``, default ``/dev/shm/asl_cup_<uid>``) and only its JSON files are
copied to ``<out>/traces/<id>/`` (all of it with ``ASL_CUP_KEEP_TRACE_ASSETS=1``). Each tool call's wall time goes
to ``<out>/shards/<slot>/timing/<id>.jsonl`` (harness only).

Two modes, in the ASL venv (Python 3.12 with graph-as-policy, torch and transformers):

    python episode_worker.py --policy DIR --episodes 0,1,2 --out BATCH_DIR --worker 0   # one batch, then exit
    python episode_worker.py --serve --worker 3 --log FILE                             # jobs on stdin (cup_batch)

In ``--serve`` mode the server and SAM3 stay up across batches. Each stdin line is a JSON job
``{"policy": DIR, "episodes": [ids], "out": BATCH_DIR}`` (or ``{"cmd": "close"}``); when a job is done the worker
prints ``ASL_JOB_DONE <n>`` on stdout. Everything else it says goes to ``--log``.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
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


def local_root() -> Path:
    root = Path(os.environ.get("ASL_CUP_LOCAL") or f"/dev/shm/asl_cup_{os.getuid()}")
    root.mkdir(parents=True, exist_ok=True)
    return root


def start_server(out: Path, worker: int, max_steps: int, timeout_s: float = 1200.0):
    """Start a sim server whose authkey and log live in ``<out>/shards/<worker>/``; returns (process, client)."""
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

    def __init__(self, sim: cup_tools.SimClient, sam3: cup_tools.Sam3, timer=None) -> None:
        self.tool_registry = cup_tools.build_registry(sim, sam3, timer=timer)
        self._sim = sim

    def get_observation(self) -> dict:
        return {}


def _copy_trace(src: Path, dst: Path) -> None:
    """Copy a GaP trace, by default without its binary assets (arrays, images): only ``*.json`` files."""
    keep_all = os.environ.get("ASL_CUP_KEEP_TRACE_ASSETS") == "1"
    shutil.rmtree(dst, ignore_errors=True)
    if keep_all:
        shutil.copytree(src, dst)
        return
    for f in src.rglob("*.json"):
        target = dst / f.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, target)
    for d in ("scripts",):  # the policy's own scripts, as the trace recorded them (small)
        if (src / d).is_dir():
            shutil.copytree(src / d, dst / d, dirs_exist_ok=True)


def run_episode(policy: Path, episode_id: int, out: Path, sim, sam3, wall_s: float, settle_steps: int,
                slot: int = 0) -> dict:
    import gap

    trace_dir = out / "traces" / f"{episode_id:04d}"
    local = local_root() / f"slot{slot:02d}" / f"{episode_id:04d}"
    shutil.rmtree(local, ignore_errors=True)
    local.mkdir(parents=True)
    timing: list = []

    def timer(name: str, t_start: float, seconds: float) -> None:
        timing.append({"tool": name, "t": round(t_start, 3), "s": round(seconds, 4)})

    started = sim.call("reset", episode_id=int(episode_id))
    box: dict = {}
    view = cup_tools.EpisodeView(sim)

    def target() -> None:
        try:
            box["result"] = gap.execute(
                str(policy / "workflow.json"), connector=Connector(view, sam3, timer=timer),
                inputs={"instruction": started["instruction"]}, trace_dir=str(local),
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
    t_copy = time.time()
    _copy_trace(local, trace_dir)
    shutil.rmtree(local, ignore_errors=True)
    trace_dir.mkdir(parents=True, exist_ok=True)
    (trace_dir / "graph_result.json").write_text(json.dumps(trace, indent=2, default=str))
    tdir = out / "shards" / f"{slot:02d}" / "timing"
    tdir.mkdir(parents=True, exist_ok=True)
    tools_s = sum(x["s"] for x in timing)
    with (tdir / f"{episode_id:04d}.jsonl").open("w") as f:
        f.write(json.dumps({"episode_id": episode_id, "t0": round(t0, 3), "graph_s": round(t_copy - t0, 2),
                            "tools_s": round(tools_s, 2), "copy_s": round(time.time() - t_copy, 2),
                            "calls": len(timing)}) + "\n")
        for x in timing:
            f.write(json.dumps(x) + "\n")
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
                    "full_seed": int(verdict["seed"]), "light": started.get("light"),
                    "final": verdict.get("final")},
    }
    if trace.get("graph_error"):
        row["graph_error"] = str(trace["graph_error"])[:400]
    gr = trace.get("graph_result") or {}
    if gr.get("exit"):
        row["graph_exit"] = str(gr["exit"])
    return row


def run_job(policy: Path, ids: list[int], out: Path, slot: int, sim, sam3, proc, a, say) -> int:
    """Run ``ids`` with one policy; one row per episode in ``<out>/shards/<slot>/episode_results.jsonl``."""
    shard = out / "shards" / f"{slot:02d}"
    shard.mkdir(parents=True, exist_ok=True)
    rows_path = shard / "episode_results.jsonl"
    for eid in ids:
        say(f"[slot {slot}] episode {eid} start {time.strftime('%H:%M:%S')}")
        try:
            row = run_episode(policy, eid, out, sim, sam3, a.episode_wall_s, a.settle_steps, slot=slot)
        except Exception as exc:  # noqa: BLE001 - an infrastructure failure: the episode counts as failed
            say(traceback.format_exc())
            row = {"episode_id": eid, "seed": 0, "success": False, "episode_length": 0, "reward": 0.0,
                   "close_kind": "harness_error", "metrics": {},
                   "harness": {"error": f"{type(exc).__name__}: {exc}"}}
            if proc.poll() is not None:
                with rows_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                raise
        row["worker"] = slot
        with rows_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        say(f"[slot {slot}] episode {eid} success={row['success']} steps={row['episode_length']} "
            f"close={row['close_kind']} slots={row.get('harness', {}).get('slots_filled')} "
            f"wall={row.get('harness', {}).get('wall_s')}")
    return len(ids)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--episodes", help="comma-separated ids (one-batch mode)")
    ap.add_argument("--out", help="batch directory (one-batch mode)")
    ap.add_argument("--worker", type=int, default=0, help="slot number: names the shard and the local trace dir")
    ap.add_argument("--serve", action="store_true", help="take jobs from stdin until {\"cmd\": \"close\"} or EOF")
    ap.add_argument("--log", help="--serve: where the worker and its sim server write (default: local disk)")
    ap.add_argument("--max-steps", type=int, default=7800)
    ap.add_argument("--settle-steps", type=int, default=120)
    ap.add_argument("--episode-wall-s", type=float, default=2700.0)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    if not a.serve:
        out = Path(a.out).resolve()
        ids = [int(v) for v in a.episodes.split(",") if v.strip()]
        proc, sim = start_server(out, a.worker, a.max_steps)

        def say(msg: str) -> None:
            print(msg, flush=True)

        sam3 = cup_tools.Sam3()
        try:
            run_job(Path(a.policy).resolve(), ids, out, a.worker, sim, sam3, proc, a, say)
        finally:
            _close(sim, proc)
        return 0

    # --serve: stdout is the job channel; everything else goes to the log.
    log_path = Path(a.log) if a.log else local_root() / "pool" / f"slot{a.worker:02d}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("a", buffering=1)
    channel = sys.stdout
    sys.stdout = log
    sys.stderr = log

    def say(msg: str) -> None:
        print(msg, file=log, flush=True)

    home = local_root() / "pool" / f"slot{a.worker:02d}"
    home.mkdir(parents=True, exist_ok=True)
    proc, sim = start_server(home, 0, a.max_steps)
    server_log = home / "shards" / "00" / "server.log"
    sam3 = cup_tools.Sam3()
    say(f"[slot {a.worker}] ready {time.strftime('%H:%M:%S')}")
    print("ASL_WORKER_READY", file=channel, flush=True)
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            job = json.loads(line)
            if job.get("cmd") == "close":
                break
            out = Path(job["out"]).resolve()
            n = 0
            try:
                n = run_job(Path(job["policy"]).resolve(), [int(v) for v in job["episodes"]], out, a.worker,
                            sim, sam3, proc, a, say)
            finally:
                shard = out / "shards" / f"{a.worker:02d}"
                shard.mkdir(parents=True, exist_ok=True)
                for src, name in ((log_path, "worker.log"), (server_log, "server.log")):
                    try:
                        shutil.copyfile(src, shard / name)
                    except OSError:
                        pass
                print(f"ASL_JOB_DONE {n}", file=channel, flush=True)
    finally:
        _close(sim, proc)
    return 0


def _close(sim, proc) -> None:
    try:
        sim.call("close")
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.wait(timeout=180)
    except subprocess.TimeoutExpired:
        proc.kill()


if __name__ == "__main__":
    sys.exit(main())
