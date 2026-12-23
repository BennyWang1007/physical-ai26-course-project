"""ASL (agentic-self-learning, github.com/graph-robots/agentic-self-learning @ 6987542) on the six-cup pyramid in
Isaac Lab / Isaac Sim 5.1, with no privileged information.

The loop is ASL's own (``asl.loop.Loop``): one resumed Claude Code session writes a GaP policy, the training batch
runs, FEEDBACK.md is rendered for the run's feedback condition, the session edits the policy; ASL delivers the best
training iterate and scores the held-out episodes at k = 0, every ``eval_every`` and the last k. What this driver
changes is plumbing:

  simulator  asl.loop.run_batch -> cup_batch.run_batch: episode_worker.py per GPU, each with its own Isaac Sim
             server (cup_pyramid_sim_server.py). The policy's tools (cup_tools.py) read the robot's joints, gripper
             and cameras and run SAM3; none reports a cup pose.
  agent      ASL's Claude Code session, plus `--effort <agent_effort>`, `--strict-mcp-config` (no MCP servers) and
             `--setting-sources project` (only the workspace's own settings, which hold ASL's deny rules).
  workspace  also holds TASK.md (scene, cups, pyramid site, success rule: what is the same in every episode).
  revision   recorded as this repository's commit instead of a RoboSimStudio checkout.
  seed       with --seed-k0 DIR, k0 is the policy in DIR (e.g. an earlier run's k000/workflow) instead of one the
             agent writes; it is checked, trained and scored like any iterate, and the agent's first call, at k1,
             starts a new session that improves it from k0's feedback.

    python run_asl_cup.py --config config.yaml [--task-md FILE] [--seed-k0 DIR] [--run-dir DIR] [--set key=value ...]

Run it in the ASL venv on a GPU node, with ASL_CUP_GPUS listing the CUDA indices the workers may use.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import asl.agent as AG  # noqa: E402
import asl.loop as L  # noqa: E402
from asl.check import check_workflow  # noqa: E402
from asl.config import load_config  # noqa: E402

import cup_batch  # noqa: E402

TASK_MD = HERE / "TASK.md"
EFFORT = os.environ.get("ASL_CUP_EFFORT", "medium")
EXTRA_CLAUDE_ARGS = ["--effort", EFFORT, "--strict-mcp-config", "--setting-sources", "project"]


class _ClaudeSubprocess:
    """``subprocess`` for asl.agent, with the extra flags put on every ``claude`` command."""

    def __init__(self, binary: str) -> None:
        self.binary = binary

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def run(self, cmd, *args, **kwargs):
        if cmd and cmd[0] == self.binary:
            cmd = [cmd[0], *EXTRA_CLAUDE_ARGS, *cmd[1:]]
        return subprocess.run(cmd, *args, **kwargs)


class CupAgent(AG.Agent):
    """ASL's Claude Code session; the workspace also holds TASK.md."""

    def prepare(self, workflow, instructions, feedback, frames=None) -> None:
        super().prepare(workflow, instructions, feedback, frames)
        ws = self.workspace
        task = ws / "TASK.md"
        if task.exists():
            task.chmod(0o644)
        task.write_text(TASK_MD.read_text())
        task.chmod(0o444)
        ins = ws / "INSTRUCTIONS.md"
        text = ins.read_text()
        anchor = "- `WORKFLOW_FORMAT.md`: the workflow format."
        if anchor not in text:
            raise SystemExit("asl.agent MECHANICS changed: the workspace list was not found")
        ins.write_text(text.replace(anchor, "- `TASK.md`: the scene, the robot, the cups, where the pyramid must "
                                            "stand and what counts as success. Read it first.\n" + anchor))
        settings = ws / ".claude" / "settings.json"
        doc = json.loads(settings.read_text())
        doc["permissions"]["deny"] += [f"{t}({AG._pattern(task)})" for t in ("Edit", "Write")]
        settings.write_text(json.dumps(doc, indent=2) + "\n")


class CupLoop(L.Loop):
    def __init__(self, cfg, run_dir=None, seed_k0: Path | None = None):
        super().__init__(cfg, run_dir)
        self.agent = CupAgent(cfg, self.run_dir)
        self.seed_k0 = seed_k0

    def _propose(self, it_dir, previous, brief, feedback, frames):
        if self.seed_k0 is None or previous is not None or it_dir.name != "k000":
            return super()._propose(it_dir, previous, brief, feedback, frames)
        # k0 is the given policy: the loop copies it from the workspace, as it would an agent's.
        target = self.agent.workspace / "workflow"
        shutil.rmtree(target, ignore_errors=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.seed_k0, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        errors = check_workflow(target, self.tools)
        (it_dir / "seeded_from.txt").write_text(f"{self.seed_k0}\n")
        self.log("seed", k=0, source=str(self.seed_k0), errors=len(errors))
        return errors


def _git_rev() -> str:
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "scripts/asl"], capture_output=True,
                           text=True).stdout.strip()
    return f"physical-ai26-course-project {r.stdout.strip()}{' (scripts/asl modified)' if dirty else ''}; Isaac Sim 5.1"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--task-md", help="what the agent gets as TASK.md (default: scripts/asl/TASK.md)")
    ap.add_argument("--seed-k0", help="a policy directory (workflow.json + scripts/) to use as k0")
    a = ap.parse_args()
    global TASK_MD
    if a.task_md:
        TASK_MD = Path(a.task_md).resolve()
    cfg = load_config(a.config, a.set)
    AG.subprocess = _ClaudeSubprocess(cfg.agent.claude_binary)
    L.run_batch = cup_batch.run_batch
    type(cfg).rss = lambda self: REPO
    L._revision = lambda _repo: _git_rev()
    seed = Path(a.seed_k0).resolve() if a.seed_k0 else None
    if seed is not None and not (seed / "workflow.json").is_file():
        raise SystemExit(f"--seed-k0 {seed}: no workflow.json")
    loop = CupLoop(cfg, Path(a.run_dir) if a.run_dir else None, seed)
    report = loop.run()
    print(json.dumps({k: report.get(k) for k in ("train_curve", "eval_curve", "best_by_train", "agent_usd",
                                                 "stopped")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
