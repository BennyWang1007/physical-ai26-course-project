#!/usr/bin/env python3
"""Offline probe: does a LeRobot policy use its camera images? (no simulator needed)

For sampled dataset frames, predict the action chunk under four conditions and compare:
  orig        the frame's own images and state
  img_swap    images from another episode at the same frame index (other cup layout), own state
  state_swap  state from that other episode, own images
  img_black   all camera images black
If the prediction barely changes when the images are swapped, while the two episodes' ground-truth actions differ a
lot, the policy is not using vision. At frame 0 every episode has the same state, so any spread in the predictions
across episodes can only come from the images.

  python training/tools/probe_vision.py --ckpt outputs/train/<run>/checkpoints/090000/pretrained_model \
      --root $HOME/pa26_datasets/<repo_id> --repo <repo_id> --out outputs/probe/<run>-90k.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--first_episode", type=int, default=0, help="probe episodes first_episode ... (e.g. ones not seen in training)")
    ap.add_argument("--seconds", default="0,3,15,40", help="frame times (s) to probe in each episode")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = json.loads((Path(args.ckpt) / "config.json").read_text())
    policy = get_policy_class(cfg["type"]).from_pretrained(args.ckpt)
    policy.to(args.device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.ckpt,
                                         preprocessor_overrides={"device_processor": {"device": args.device}})
    chunk = getattr(policy.config, "chunk_size", None) or getattr(policy.config, "horizon")

    probe = LeRobotDataset(args.repo, root=args.root, video_backend="pyav")
    fps = probe.fps
    ds = LeRobotDataset(args.repo, root=args.root, video_backend="pyav",
                        delta_timestamps={"action": [i / fps for i in range(chunk)]})
    img_keys = [k for k in cfg["input_features"] if k.startswith("observation.images.")]
    eps = probe.meta.episodes
    starts = [int(eps[i]["dataset_from_index"]) for i in range(len(eps))]
    lengths = [int(eps[i]["length"]) for i in range(len(eps))]
    n_ep = min(args.first_episode + args.episodes, len(starts))

    def predict(item: dict) -> np.ndarray:
        obs = {k: item[k] for k in ["observation.state", *img_keys]}
        obs["task"] = item["task"]
        batch = pre(obs)
        with torch.no_grad():
            a = policy.predict_action_chunk(batch)
        return post(a).squeeze(0).float().cpu().numpy()  # (chunk, action_dim)

    results = {}
    for sec in [float(s) for s in args.seconds.split(",")]:
        f = int(round(sec * fps))
        ids = [e for e in range(args.first_episode, n_ep) if f < lengths[e] - chunk]
        items = {e: ds[starts[e] + f] for e in ids}
        rows, preds = [], {}
        for j, e in enumerate(ids):
            o = ids[(j + 1) % len(ids)]  # partner episode
            it, ot = items[e], items[o]
            gt, gt_o = it["action"].numpy(), ot["action"].numpy()
            p = predict(it)
            preds[e] = p
            p_img = predict({**it, **{k: ot[k] for k in img_keys}})
            p_state = predict({**it, "observation.state": ot["observation.state"]})
            p_black = predict({**it, **{k: torch.zeros_like(it[k]) for k in img_keys}})
            arm = slice(0, 7)
            rows.append({
                "err_orig": float(np.abs(p[:, arm] - gt[:, arm]).mean()),
                "gt_diff_between_episodes": float(np.abs(gt[:, arm] - gt_o[:, arm]).mean()),
                "d_img_swap": float(np.abs(p[:, arm] - p_img[:, arm]).mean()),
                "d_state_swap": float(np.abs(p[:, arm] - p_state[:, arm]).mean()),
                "d_img_black": float(np.abs(p[:, arm] - p_black[:, arm]).mean()),
                "err_img_swap_vs_own_gt": float(np.abs(p_img[:, arm] - gt[:, arm]).mean()),
                "grip_orig_vs_gt": float(np.abs(p[:, 7] - gt[:, 7]).mean()),
            })
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        P = np.stack([preds[e][:, :7] for e in ids]); G = np.stack([items[e]["action"].numpy()[:, :7] for e in ids])
        agg["pred_spread_across_episodes"] = float(P.std(0).mean())
        agg["gt_spread_across_episodes"] = float(G.std(0).mean())
        agg["n"] = len(ids)
        results[f"{sec:g}s"] = agg
        print(f"t={sec:>5g}s n={len(ids):3d}  " + "  ".join(f"{k}={v:.4f}" for k, v in agg.items() if k != "n"), flush=True)

    out = {"ckpt": args.ckpt, "repo": args.repo, "units": "mean |Δ| over the chunk, arm joints in rad", "results": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
