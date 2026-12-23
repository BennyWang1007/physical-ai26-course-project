#!/usr/bin/env python3
"""Staged scheduling on top of scripts/pool.py (the pool claims lowest file name first = lowest prio number first).

  prio 10  stage 1: every checkpoint up to 20 episodes
  prio 30  stage 2: checkpoints >= 400k up to 30 episodes
  prio 50  stage 3: the best two (by success rate at >= 30 episodes) up to 100 episodes
  prio 70  filler : older checkpoints (< 400k) up to 30 (runs only when nothing else is pending)

Episodes already done are read from outputs/infer/<run>@<tag>/*/episodes.csv, and from logs/infer-*.out when a job was
stopped at 20 episodes (no outputs folder). New jobs continue with --start = episodes already covered (done or queued).
  python scripts/pool_stage.py [--dry-run] [--loop 300]
"""
import argparse, csv, glob, json, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pool
from pool import ROOT, Q, load

PREFIX = "cup_pyramid-e1-act-base200v3-"
SKIP = {"cup_pyramid-e1-act-base200v3-ft450k-500k-350k"}   # running on Brev
LATE_K = 400   # only checkpoints >= this (k steps) go to 30 at stage-2 priority; older ones are fillers (prio 70)
STAGE = dict(s1=(10, 20), s2=(30, 30), s3=(50, 100), fill=(70, 30))


def tag_key(name):
    m = re.search(r"-(\d+)k$", name)
    return int(m.group(1)) if m else 0


def csv_eps(run):
    eps = {}
    for f in glob.glob(str(ROOT / "outputs/infer" / run.replace("@", "@") / "*/episodes.csv")):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                eps[int(r["episode"])] = r["status"] == "succeeded"
    return eps


def log_eps(run):
    """best (n, k) from finished-or-killed infer-*.out logs: last cumulative line of the run's segment."""
    best = (0, 0)
    for f in glob.glob(str(ROOT / "logs/infer-*.out")):
        cur = False
        for line in open(f, errors="replace"):
            if line.startswith("[infer] === "):
                cur = (" " + run + " (") in line
            elif cur and "cumulative success rate" in line:
                m = re.search(r"\[(\d+)/(\d+)\]", line)
                if m and int(m.group(2)) > best[0]:
                    best = (int(m.group(2)), int(m.group(1)))
    return best


def result(run):
    eps = csv_eps(run)
    n_c = 0
    while n_c in eps:
        n_c += 1
    ln, lk = log_eps(run)
    if n_c >= ln:
        return n_c, sum(eps[i] for i in range(n_c))
    n, k = ln, lk
    while n in eps:
        k += eps[n]; n += 1
    return n, k


def queued(run):
    """highest episode index already covered by a pending/running pool job of this run (contiguous from `have`)."""
    cov = []
    for st in ("pending", "running"):
        for p in (Q / st).glob("*.json"):
            j = load(p)
            if j["run_name"] == run:
                cov.append((j["start_episode"], j["total_episodes"]))
    return cov


def slurm_plain(c):
    out = subprocess.run(["squeue", "-u", "wangyuhao", "-h", "-o", "%j"], capture_output=True, text=True).stdout
    return ("infer-" + c) in out.split()


def enqueue(ck, have, want, prio, dry):
    run = pool.default_run_name(ck)
    for p in (Q / "pending").glob("*.json"):   # same job already pending at another priority: just re-prioritise it
        if load(p)["run_name"] == run and load(p)["total_episodes"] == want and not p.name.startswith(f"{prio:02d}-"):
            new = f"{prio:02d}-" + p.name.split("-", 1)[1]
            print(f"{'would reprio' if dry else 'reprio'}: {p.name} -> {new}")
            if not dry:
                p.rename(p.with_name(new))
    cov = queued(run)
    start = have
    for s, t in sorted(cov):
        if s <= start:
            start = max(start, t)
    if start >= want:
        return
    # drop pending jobs of this run with a different priority/total (re-plan), then add
    for p in (Q / "pending").glob("*.json"):
        j = load(p)
        if j["run_name"] == run and (j["total_episodes"] != want or not p.name.startswith(f"{prio:02d}-")):
            if not dry:
                p.unlink()
            start = have
    print(f"{'would add' if dry else 'add'}: {run}  eps {start}..{want}  prio {prio}")
    if not dry:
        ns = argparse.Namespace(ckpt=ck, policy="act", task="eval/cup_pyramid_eval.py", total=want, start=start, prio=prio,
                                run_name=None, seed=42, video="all", extra="", note="pool_stage")
        pool.cmd_add(ns)


def cycle(dry):
    cks = sorted(p.name for p in (ROOT / "checkpoints").glob(PREFIX + "*") if p.name not in SKIP)
    res = {}
    plain = {c for c in cks if slurm_plain(c)}
    for c in cks:
        ck = f"checkpoints/{c}"
        res[c] = result(pool.default_run_name(ck))
    print("== state (done episodes: success/total)")
    for c in cks:
        n, k = res[c]; print(f"  {c[len(PREFIX):]:20s} {k}/{n}")
    for c in cks:
        ck = f"checkpoints/{c}"
        n, k = res[c]
        if c in plain:
            continue   # a plain Slurm infer job (watcher stops it at 20) still covers this checkpoint
        enqueue(ck, n, 20, STAGE["s1"][0], dry)
    ready1 = all(res[c][0] >= 20 for c in cks)
    for c in cks:
        ck = f"checkpoints/{c}"; n, k = res[c]
        if c in plain:
            continue
        if n >= 20 and n < 30:
            enqueue(ck, n, 30, STAGE["s2"][0] if tag_key(c) >= LATE_K else STAGE["fill"][0], dry)
    busy = any(load(p)["total_episodes"] <= 30 and p.name[:2] in ("10", "30") for st in ("pending", "running") for p in (Q / st).glob("*.json"))
    if ready1 and not busy:
        ranked = sorted((c for c in cks if res[c][0] >= 30 and res[c][1] > 0), key=lambda c: (-res[c][1] / res[c][0], -res[c][0]))
        print("== stage 3 candidates:", [(c[len(PREFIX):], res[c]) for c in ranked[:4]])
        latch = Q / "stage3.json"   # the best two are fixed the first time they are chosen (results at 100 would reshuffle the ranking)
        if latch.exists():
            chosen = json.loads(latch.read_text())
        else:
            chosen = ranked[:2]
            if not dry and len(chosen) == 2:
                latch.write_text(json.dumps(chosen))
        for c in chosen:
            enqueue(f"checkpoints/{c}", res[c][0], 100, STAGE["s3"][0], dry)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--loop", type=int, default=0)
    a = ap.parse_args()
    while True:
        print(time.strftime("%F %T"), flush=True)
        cycle(a.dry_run)
        if not a.loop:
            break
        time.sleep(a.loop)
