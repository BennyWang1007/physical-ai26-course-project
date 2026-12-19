#!/usr/bin/env python3
"""Manage the training runs described by training/runs/<run>.yaml.

Run from the repo root with the project venv:

  python training/tools/runs.py submit  training/runs/<run>.yaml [--dry-run] [sbatch args...]
  python training/tools/runs.py collect training/runs/<run>.yaml
  python training/tools/runs.py upload  training/runs/<run>.yaml [--step 50000] [--tag 50k]
  python training/tools/runs.py summary

submit   downloads the dataset to $HOME/pa26_datasets/<repo_id> if needed, then sbatch training/train.sbatch.
collect  reads the Slurm log and sacct into `result` (status, steps, final loss, wall time, peak GPU memory).
upload   pushes one checkpoint to the run's own public HF repo (default <your HF user>/<run>),
         tags it with the step (50k) and records the repo, tag and HF commit in the run file.
summary  prints a markdown table of every run, grouped by task.

A run name starts with its task: <task>-<experiment>-<policy>-<data>[-<variant>], e.g. cup_pyramid-e1-act-base100.

The run file is rewritten by submit, collect and upload: comments in it are not kept.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "training" / "runs"
STEP_LINE = re.compile(r"step:(\S+) .*?loss:(\S+)")
SMI_LINE = re.compile(r"^\S+ \S+, (\d+) MiB, \d+ %$")


TASKS = ("cup_stacking", "cup_pyramid")  # Entry, Advanced
DEFAULT_SAVE_FREQ = 10_000  # a checkpoint every 10k steps: 100k steps -> 10 checkpoints (10k ... 100k)


def load(path: Path) -> dict:
    run = yaml.safe_load(path.read_text())
    if run.get("task") not in TASKS:
        sys.exit(f"{path}: task must be one of {', '.join(TASKS)}")
    if not run["run"].startswith(run["task"] + "-"):
        sys.exit(f"{path}: run name must start with '{run['task']}-'")
    if path.stem != run["run"] and path.parent == RUNS_DIR:
        sys.exit(f"{path}: file name must be {run['run']}.yaml")
    return run


def save(path: Path, run: dict) -> None:
    path.write_text(yaml.safe_dump(run, sort_keys=False, allow_unicode=True))


def output_dir(run: dict) -> Path:
    return ROOT / run.get("output_dir", f"outputs/train/{run['run']}")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def dataset_root(run: dict) -> Path:
    return Path.home() / "pa26_datasets" / run["dataset"]["repo_id"]


def ensure_dataset(run: dict, dry_run: bool) -> Path:
    ds = run["dataset"]
    root = dataset_root(run)
    meta = root / ".cache/huggingface/download/meta/info.json.metadata"
    if meta.exists():
        local = meta.read_text().splitlines()[0]
        if ds.get("revision") and local != ds["revision"]:
            sys.exit(f"{root} is at {local}, the run wants {ds['revision']}: move it away or change the run file")
        return root
    cmd = ["hf", "download", ds["repo_id"], "--repo-type", "dataset", "--local-dir", str(root)]
    if ds.get("revision"):
        cmd += ["--revision", ds["revision"]]
    print("downloading:", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)
    return root


def cmd_submit(path: Path, dry_run: bool, sbatch_args: list[str]) -> None:
    run = load(path)
    resume = os.environ.get("RESUME") == "1"  # continue the run in its folder (train.sbatch RESUME=1)
    if resume and not (output_dir(run) / "checkpoints" / "last").exists():
        sys.exit(f"RESUME=1 but {output_dir(run)}/checkpoints/last does not exist.")
    if output_dir(run).exists() and not resume:
        sys.exit(f"{output_dir(run)} exists: LeRobot refuses to overwrite it. Rename the run or remove the folder.")
    if git("status", "--porcelain", "--", "training", "scripts", "packages"):
        print("warning: uncommitted changes under training/, scripts/ or packages/; code_commit will not match them")
    train, slurm = run["train"], run.get("slurm", {})
    env = {
        "RUN": run["run"],
        "REPO": run["dataset"]["repo_id"],
        "DATASET_REVISION": run["dataset"].get("revision", ""),
        "DATASET_ROOT": str(ensure_dataset(run, dry_run)),
        "POLICY": run["policy"],
        "OUTPUT_DIR": str(output_dir(run).relative_to(ROOT)),
        "STEPS": str(train["steps"]),
        "SAVE_FREQ": str(min(train.get("save_freq", DEFAULT_SAVE_FREQ), train["steps"])),
        "BATCH_SIZE": str(train.get("batch_size", 8)),
        "SEED": str(train.get("seed", 1000)),
        "EXTRA_ARGS": " ".join(train.get("extra_args") or []),
        "PRETRAINED": str(train.get("pretrained") or ""),  # start from this checkpoint (--policy.path)
    }
    cmd = ["sbatch", "--parsable", "-J", run["run"], "-o", f"logs/{run['run']}_%j.out"]
    if slurm.get("gres"):
        cmd += [f"--gres={slurm['gres']}"]
    if slurm.get("time"):
        cmd += [f"--time={slurm['time']}"]
    cmd += [*sbatch_args, "training/train.sbatch"]
    print(" ".join(f"{k}={v}" for k, v in env.items() if v), " ".join(cmd))
    if dry_run:
        return
    (ROOT / "logs").mkdir(exist_ok=True)
    job = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **env}, check=True,
                         capture_output=True, text=True).stdout.strip().split(";")[0]
    result = run.setdefault("result", {}) or {}
    run["result"] = result
    if resume and result.get("slurm_job"):  # keep the earlier jobs' ids: their logs hold the earlier steps
        result["previous_jobs"] = [*result.get("previous_jobs", []), result["slurm_job"]]
    result.update(status="queued", slurm_job=int(job), code_commit=git("rev-parse", "--short", "HEAD"))
    save(path, run)
    print(f"submitted job {job}")


def sacct(job: int) -> dict:
    out = subprocess.run(["sacct", "-j", str(job), "-X", "-n", "-P", "-o", "State,Elapsed"],
                         capture_output=True, text=True).stdout.strip()
    if not out:
        return {}
    state, elapsed = out.splitlines()[0].split("|")
    return {"state": state.split()[0], "elapsed": elapsed}


def cmd_collect(path: Path) -> None:
    run = load(path)
    result = run.get("result") or {}
    job = result.get("slurm_job")
    if not job:
        sys.exit("no result.slurm_job in the run file")
    logs = glob.glob(str(ROOT / "logs" / f"*_{job}.out"))
    if not logs:
        sys.exit(f"no log for job {job} under logs/")
    text = Path(logs[0]).read_text(errors="replace")
    steps = STEP_LINE.findall(text)
    mem = [int(m.group(1)) for line in text.splitlines() if (m := SMI_LINE.match(line))]
    gpu = re.search(r"^(NVIDIA [^,]+), \d+ MiB", text, re.M)
    acct = sacct(job)
    finished = "End of training" in text
    status = "done" if finished else {"RUNNING": "running", "PENDING": "queued"}.get(acct.get("state"), "failed")
    result.update(status=status, log=str(Path(logs[0]).relative_to(ROOT)))
    if steps:
        result["logged_steps"] = len(steps) * 100  # --log_freq=100
        result["final_loss"] = float(steps[-1][1])
    if acct:
        result["wall_time"] = acct["elapsed"]
    if gpu:
        result["gpu"] = gpu.group(1)
    if mem:
        result["peak_gpu_mem_mib"] = max(mem)
    run["result"] = result
    save(path, run)
    print(yaml.safe_dump({"result": result}, sort_keys=False, allow_unicode=True))


def step_tag(step: int) -> str:
    return f"{step // 1000}k" if step % 1000 == 0 else str(step)


def model_card(run: dict, repo: str, step: int, tag: str) -> str:
    ds, train, result = run["dataset"], run["train"], run.get("result") or {}
    name = {"act": "ACT", "diffusion": "Diffusion Policy"}.get(run["policy"], run["policy"])
    return f"""---
library_name: lerobot
tags: [robotics, lerobot, {run['task'].replace('_', '-')}]
datasets: [{ds['repo_id']}]
---
# {run['run']} (step {step:,})

{name} trained on [{ds['repo_id']}](https://huggingface.co/datasets/{ds['repo_id']}) (revision `{ds.get('revision', 'main')[:10]}`).

- Experiment: {run.get('experiment', '-')}; tag `{tag}`
- Steps {train['steps']:,}, batch size {train.get('batch_size', 8)}, seed {train.get('seed', 1000)}, image augmentation on
- Training code: branch `training` commit `{result.get('code_commit', '-')}`; run file `training/runs/{run['run']}.yaml`; full settings in `train_config.json`
- Final train loss: {result.get('final_loss', '-')}

## Use it

```bash
hf download {repo} --revision {tag} --local-dir checkpoints/{run['run']}-{tag}
python scripts/rollout.py --policy_type=lerobot-{run['policy']} \\
    --policy_checkpoint_path=checkpoints/{run['run']}-{tag} ...
```
"""


def cmd_upload(path: Path, tag: str | None, step: int | None) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    run = load(path)
    step = step or run["train"]["steps"]
    tag = tag or step_tag(step)
    repo = run.get("hf_repo") or f"{api.whoami()['name']}/{run['run']}"
    if api.repo_exists(repo) and tag in {t.name for t in api.list_repo_refs(repo).tags}:
        sys.exit(f"{repo} already has tag {tag}: tags are never moved; pick another tag")
    src = output_dir(run) / "checkpoints" / f"{step:06d}" / "pretrained_model"
    if not src.is_dir():
        sys.exit(f"no checkpoint at {src}")
    stage = ROOT / "outputs" / "hf_upload" / f"{run['run']}-{step}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    for f in src.iterdir():
        if f.name != "train_config.json":
            os.link(f, stage / f.name)
    # Replace machine paths so they are not published.
    config = (src / "train_config.json").read_text()
    for var in ("THOME", "HOME"):
        if os.environ.get(var):
            config = config.replace(os.environ[var], f"${var}")
    (stage / "train_config.json").write_text(config)
    (stage / "README.md").write_text(model_card(run, repo, step, tag))

    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    api.update_repo_settings(repo, private=False)  # every model repo is public
    info = api.upload_folder(repo_id=repo, folder_path=stage, repo_type="model",
                             commit_message=f"{run['run']} step {step}")
    api.create_tag(repo, tag=tag, revision=info.oid, tag_message=f"{run['run']} step {step}")
    run["hf_repo"] = repo
    run["result"] = run.get("result") or {}
    run["result"].setdefault("hf", []).append({"tag": tag, "step": step, "commit": info.oid})
    save(path, run)
    print(f"uploaded {repo}@{tag} = {info.oid}")


def cmd_summary() -> None:
    runs = [load(p) for p in sorted(RUNS_DIR.glob("*.yaml"))]
    for task, level in zip(TASKS, ("Entry", "Advanced")):
        rows = [r for r in runs if r["task"] == task]
        print(f"\n**{level}：{task}**\n")
        if not rows:
            print("（還沒有 run）")
            continue
        print_table(rows)


def print_table(rows: list[dict]) -> None:
    print("| run | owner | exp | policy | dataset | steps | status | final loss | wall time | HF repo (tags) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        res = r.get("result") or {}
        tags = ", ".join(f"`{h['tag']}` ({h['commit'][:10]})" for h in res.get("hf", []))
        hf = f"[{r['hf_repo']}](https://huggingface.co/{r['hf_repo']}) {tags}" if tags else "-"
        print(f"| {r['run']} | {r.get('owner', '-')} | {r.get('experiment', '-')} | {r['policy']} "
              f"| {r['dataset']['repo_id'].split('/')[-1]} | {r['train']['steps']:,} | {res.get('status', 'planned')} "
              f"| {res.get('final_loss', '-')} | {res.get('wall_time', '-')} | {hf} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("run", type=Path)
    s.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("collect")
    c.add_argument("run", type=Path)
    u = sub.add_parser("upload")
    u.add_argument("run", type=Path)
    u.add_argument("--tag", help="default: the step, e.g. 50k")
    u.add_argument("--step", type=int)
    sub.add_parser("summary")
    args, rest = ap.parse_known_args()
    if args.cmd == "submit":
        cmd_submit(args.run, args.dry_run, rest)
    elif rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    elif args.cmd == "collect":
        cmd_collect(args.run)
    elif args.cmd == "upload":
        cmd_upload(args.run, args.tag, args.step)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
