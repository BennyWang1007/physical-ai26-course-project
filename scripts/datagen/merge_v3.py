"""Merge the clean Base 200 (sequence) dataset with the recovery datasets into the v3 dataset.

    python scripts/datagen/merge_v3.py --out $HOME/pa26_datasets/BennyWang/cup_pyramid_base200v3 \
        --base $HOME/pa26_datasets/LouisChang/cup_pyramid_base200_sequence \
        --recovery datasets/wangyuhao/cup_pyramid_recovery_p1 datasets/wangyuhao/cup_pyramid_recovery_p2 ...

Run it in a venv that has lerobot (not the simulator venv). Source datasets that are missing or empty are skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lerobot.datasets.aggregate import aggregate_datasets


def episodes(root: Path) -> int:
    info = root / "meta" / "info.json"
    return json.loads(info.read_text())["total_episodes"] if info.exists() else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo_id", default="BennyWang/cup_pyramid_base200v3")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--recovery", type=Path, nargs="+", required=True)
    ap.add_argument("--repeat", type=int, default=1, help="include every recovery dataset this many times (oversampling)")
    args = ap.parse_args()

    roots = [args.base] + [r for r in args.recovery if episodes(r) > 0] * args.repeat
    for r in roots:
        print(f"{r}: {episodes(r)} episodes")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; remove it first")
    repo_ids = [f"local/{r.name}" for r in roots]
    aggregate_datasets(repo_ids=repo_ids, aggr_repo_id=args.repo_id, roots=roots, aggr_root=args.out)
    info = json.loads((args.out / "meta" / "info.json").read_text())
    print(f"merged: {info['total_episodes']} episodes, {info['total_frames']} frames -> {args.out}")


if __name__ == "__main__":
    main()
