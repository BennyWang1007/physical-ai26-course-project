#!/usr/bin/env python3
"""File-based job pool for inference runs (stdlib only; claims are atomic renames on the shared filesystem).

queue/infer/{pending,running,done,failed}/<prio>-<name>.json, lowest file name first.

  scripts/pool.py add --ckpt checkpoints/<run>-<tag> --policy act [--total 20] [--start 0] [--prio 50]
                      [--run-name ...] [--task ...] [--seed 42] [--video all] [--extra "..."]
  scripts/pool.py list            # all states, with progress of running jobs
  scripts/pool.py claim --worker <slurm job id>     # worker only: prints `export K=V` lines, exit 1 if empty
  scripts/pool.py finish <file> --rc N --result "..."   # worker only
  scripts/pool.py requeue <file>   # running -> pending (also: pool.py requeue --failed to retry failed ones)
  scripts/pool.py reap             # running jobs whose worker is no longer in squeue go back to pending
"""
import argparse, json, os, re, shlex, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
Q = ROOT / "queue" / "infer"
STATES = ("pending", "running", "done", "failed")


def load(p):
    return json.loads(Path(p).read_text())


def save(p, d):
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(d, indent=2) + "\n")
    os.replace(tmp, p)


def default_run_name(ckpt):
    """checkpoints/<run>-<tag> -> <run>-te<coeff>@<tag> (te from config.json), same as the existing outputs/infer folders."""
    name = Path(ckpt).name
    m = re.match(r"(.*)-(\d+k)$", name)
    run, tag = (m.group(1), m.group(2)) if m else (name, None)
    te = ""
    try:
        c = json.loads((ROOT / ckpt / "config.json").read_text()).get("temporal_ensemble_coeff")
        te = f"-te{c:g}" if c is not None else ""
    except Exception:
        pass
    return f"{run}{te}@{tag}" if tag else f"{run}{te}"


def cmd_add(a):
    name = default_run_name(a.ckpt) if not a.run_name else a.run_name
    job = dict(
        ckpt=a.ckpt, policy=a.policy, task=a.task, run_name=name, seed=a.seed, num_envs=1,
        start_episode=a.start, total_episodes=a.total, video=a.video, extra_args=a.extra, attempts=0,
        note=a.note, added=time.strftime("%F %T"),
    )
    fn = f"{a.prio:02d}-{name.replace('@', '_')}-s{a.start}-t{a.total}.json"
    for st in STATES:
        if (Q / st / fn).exists() and st in ("pending", "running"):
            sys.exit(f"already queued: {st}/{fn}")
    if not (ROOT / a.ckpt / "config.json").exists():
        print(f"warning: {a.ckpt}/config.json not found (job queued anyway)", file=sys.stderr)
    save(Q / "pending" / fn, job)
    print(fn)


def squeue_ids():
    out = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i"], capture_output=True, text=True)
    return set(out.stdout.split()) if out.returncode == 0 else None


def cmd_reap(_a=None):
    ids = squeue_ids()
    if ids is None:
        return
    for p in sorted((Q / "running").glob("*.json")):
        try:
            j = load(p)
        except Exception:
            continue
        if str(j.get("worker")) not in ids:
            j["note_reaped"] = f"worker {j.get('worker')} gone at {time.strftime('%F %T')}"
            dst = Q / ("pending" if j.get("attempts", 0) < 3 else "failed") / p.name
            try:
                save(p, j); os.rename(p, dst); print(f"reaped {p.name} -> {dst.parent.name}")
            except FileNotFoundError:
                pass


def cmd_claim(a):
    cmd_reap()
    for p in sorted((Q / "pending").glob("*.json")):
        dst = Q / "running" / p.name
        try:
            os.rename(p, dst)          # atomic: only one worker wins
        except (FileNotFoundError, OSError):
            continue
        j = load(dst)
        j.update(worker=a.worker, attempts=j.get("attempts", 0) + 1, started=time.strftime("%F %T"))
        save(dst, j)
        env = dict(POOL_FILE=str(dst), CKPT=j["ckpt"], POLICY=j["policy"], TASK=j["task"], N=j["total_episodes"],
                   START=j["start_episode"], SEED=j["seed"], NUM_ENVS=j["num_envs"], VIDEO=j["video"],
                   RUN_NAME=j["run_name"], EXTRA_ARGS=j.get("extra_args") or "")
        for k, v in env.items():
            print(f"export {k}={shlex.quote(str(v))}")
        return
    sys.exit(1)


def cmd_finish(a):
    p = Path(a.file)
    j = load(p)
    j.update(rc=a.rc, result=a.result, finished=time.strftime("%F %T"))
    if a.rc == 0:
        dst = "done"
    elif a.rc == 143 or j.get("attempts", 0) < 2:
        dst = "pending"                 # TERM (time limit/scancel) or first failure: retry
        if a.rc == 143:
            j["attempts"] = max(0, j.get("attempts", 1) - 1)
    else:
        dst = "failed"
    save(p, j)
    os.rename(p, Q / dst / p.name)
    print(f"{p.name} -> {dst}")


def cmd_requeue(a):
    srcs = sorted((Q / "failed").glob("*.json")) if a.failed else [Path(a.file)]
    for p in srcs:
        j = load(p); j["attempts"] = 0
        save(p, j); os.rename(p, Q / "pending" / p.name); print(f"{p.name} -> pending")


def progress(j):
    wk = j.get("worker")
    logs = list((ROOT / "logs").glob(f"*_{wk}.out")) if wk else []
    if not logs:
        return ""
    last = ""
    with open(logs[0], "rb") as f:
        f.seek(max(0, os.path.getsize(logs[0]) - 200000))
        for line in f.read().decode(errors="replace").splitlines():
            if "cumulative success rate" in line:
                last = line.split("rate:")[1].strip()
    return last


def cmd_list(_a):
    for st in STATES:
        files = sorted((Q / st).glob("*.json"))
        print(f"== {st} ({len(files)})")
        for p in files:
            j = load(p)
            extra = f"  worker={j.get('worker')} {progress(j)}" if st == "running" else (f"  {j.get('result','')}" if st in ("done", "failed") else "")
            print(f"  {p.name}   eps {j['start_episode']}..{j['total_episodes']}{extra}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("add")
    s.add_argument("--ckpt", required=True); s.add_argument("--policy", default="act", choices=["act", "diffusion"])
    s.add_argument("--task", default="eval/cup_pyramid_eval.py"); s.add_argument("--total", type=int, default=20)
    s.add_argument("--start", type=int, default=0); s.add_argument("--prio", type=int, default=50)
    s.add_argument("--run-name"); s.add_argument("--seed", type=int, default=42)
    s.add_argument("--video", default="all"); s.add_argument("--extra", default=""); s.add_argument("--note", default="")
    s.set_defaults(f=cmd_add)
    s = sub.add_parser("claim"); s.add_argument("--worker", required=True); s.set_defaults(f=cmd_claim)
    s = sub.add_parser("finish"); s.add_argument("file"); s.add_argument("--rc", type=int, required=True)
    s.add_argument("--result", default=""); s.set_defaults(f=cmd_finish)
    s = sub.add_parser("requeue"); s.add_argument("file", nargs="?"); s.add_argument("--failed", action="store_true")
    s.set_defaults(f=cmd_requeue)
    sub.add_parser("reap").set_defaults(f=cmd_reap)
    sub.add_parser("list").set_defaults(f=cmd_list)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
