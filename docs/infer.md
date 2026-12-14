# Inference with saved episodes (`scripts/infer.py`)

`scripts/infer.py` runs the same policy, environment and episode loop as
[`scripts/rollout.py`](rollout.md), with the same flags, and also saves every
episode: a video, the trajectory, and metrics. Successful and failed episodes
go into separate folders. Use it for evaluation runs whose failures you want
to look at, report on, or turn into new data.

## Run

On the HPC, Isaac Sim 5.x runs on cp16 / cp18 only:

```bash
CKPT=checkpoints/cup_pyramid-e1-act-base100-100k-90k POLICY=act \
TASK=eval/cup_pyramid_eval.py N=100 RUN_NAME=cup_pyramid-e1-act-base100-100k@90k \
sbatch -J infer-e1-act-base100-90k scripts/infer.sbatch
```

Directly, in the simulator shell:

```bash
python scripts/infer.py --task=eval/cup_pyramid_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path=<ckpt> --eval_rounds=100 --device=cuda --enable_cameras --headless \
    --run_name=<run>@<tag> [--video all|fail|none] [--video_fps 30] [--video_scale 1.0] [--no_trajectory] [--no_rate_limit]
```

`infer.py` (like `rollout.py`) may rewrite the `config.json` of the checkpoint
it loads, to remove fields the simulator's LeRobot does not know. Copy the `pretrained_model` folder to
`checkpoints/<run>-<tag>` first rather than pointing at `outputs/train/`.
`--no_rate_limit` (set by the sbatch) only removes the wall-clock pacing;
physics and results are unchanged. Episode seeds depend on `--seed` and
`--num_envs`, so compare models with the same values of both.

### Several checkpoints in one job

`CKPT` (and `--policy_checkpoint_path`) take a comma-separated list; `RUN_NAME` a matching list. Isaac Sim
starts once, and before each checkpoint every source of episode randomness is reset, so all checkpoints run on
the same N episodes (same starts, light and instruction form as a separate run with the same `--seed`).

```bash
CKPT=checkpoints/<run>-100k,checkpoints/<run>-80k,checkpoints/<run>-60k POLICY=act \
RUN_NAME=<run>@100k,<run>@80k,<run>@60k TASK=eval/cup_pyramid_eval.py N=100 sbatch scripts/infer.sbatch
```

**Checkpoint order.** Evaluate the checkpoints of a run (one every 10k steps) in this order:
100k, 80k, 60k, 40k, 20k, then 90k, 70k, 50k, 30k, 10k. The every-20k points give the trend over training
first; the in-between points fill it in when there is time. Group them per job by time:

| Task | Time per checkpoint (100 episodes) | Checkpoints per job |
|---|---|---|
| Cup Stacking (20 s episodes) | about 20-30 min | all 10 |
| Cup Pyramid (130 s episodes) | up to about 7 h when most episodes fail | 3 (100/80/60k, 40/20/90k, 70/50/30k, 10k) |

### Continuing a stopped run (`--restart_episode`)

A run that was stopped (scancel, time limit) keeps the episodes it finished. To finish it later with exactly the
same remaining episodes, run the same checkpoint with the same `--seed`, `--num_envs 1` and `--eval_rounds`,
plus `--restart_episode N`, where N is the number of episodes already done (the next episode index):

```bash
CKPT=checkpoints/<run>-100k POLICY=act TASK=eval/cup_pyramid_eval.py N=100 RUN_NAME=<run>@100k \
EXTRA_ARGS="--restart_episode 70" sbatch scripts/infer.sbatch
```

Before the first episode the environment is reset 2N more times without stepping (every finished episode resets
it twice: the auto-reset when it ends and the reset that starts the next one), which puts the seeds and the
light / reference-form / Cup Pyramid episode-seed streams where episode N starts. Episode numbering continues
from N and the new run goes into its own folder; `collect_status.py` merges it with episodes 0..N-1 of the
stopped run (same model, checkpoint and seed) into one row.

Limits: one env only (with several, the order of auto-resets depends on the outcomes). For Cup Stacking with
Diffusion Policy the starts can still differ slightly, since DP's sampling draws from the same global RNG as
Cup Stacking's object placement. Not yet tested on the cluster.

## Output

```
outputs/infer/<run_name>/<eval>_seed<seed>_<YYYYmmdd-HHMMSS>/
├── config.json        flags, checkpoint (+ HF revision if downloaded), git commit, eval file SHA-256, GPU, host
├── rollout.jsonl      same format as rollout.py: store.py compare --rollout-log <this>
├── episodes.csv       one row per episode (columns below)
├── summary.json       run-level metrics (below)
├── contact_sheet.png  first | last front frame per episode; green = success, red = fail, grey = aborted
├── success/ep003_s<episode_seed>/
│   ├── video.mp4        front | wrist side by side, overlay: episode, time, progress, gripper
│   ├── trajectory.npz   t, state (T,9), action (T,8), object_pos (T,n,3), object_quat (T,n,4),
│   │                    progress (T,) if the task has one, infer_ms (T,), object_names
│   └── meta.json        status, episode seed, instruction (+ name/color form), start factors, metrics
├── fail/ep001_s<episode_seed>/   (same files)
└── aborted/
```

`_s<episode_seed>` is the Cup Pyramid per-episode seed (`factor.episode_seed`);
tasks without one, such as Cup Stacking, have only `ep<NNN>`. A Cup Stacking
episode can be reproduced only by rerunning the run with the same `--seed`
and `--num_envs`.

### Per-episode metrics (`episodes.csv`, `meta.json`)

| Metric | Meaning |
|---|---|
| `status`, `duration_s`, `time_to_success_s` | outcome; time is simulated seconds |
| `progress_max`, `progress_final` | Cup Pyramid: slots filled (0–6), best and at the end; partial credit for failed episodes |
| `failure_tags` | `timeout`, `stalled_at_<k>of<N>`, `regressed` (built more than it ended with), `object_fell` (an object dropped > 15 cm), `objects_untouched`, `gripper_never_closed` |
| `gripper_close_events` | open→close switches of the action; many = regrasping |
| `object_max_displacement_m` | how far any object moved from its start |
| `action_delta_mean`, `action_jerk_mean`, `arm_path_rad` | smoothness and path length of the arm |
| `infer_ms_mean`, `infer_ms_p95` | policy time per step (chunked policies: most steps only pop the queue) |
| start factors | object positions and light (intensity, colour temperature), as in `rollout.jsonl` |

### Run metrics (`summary.json`)

The success rate with its Wilson 95 % interval. With N = 100 the interval is
about ±10 points, so a difference smaller than that between two models is
not meaningful. Also: the mean, median, minimum and maximum time to success,
the histogram of final progress, failure-tag counts, the success rate per
instruction form (name / color), and the success rate per light intensity
bin, colour-temperature bin and 3 × 3 cell. The bins split the eval file's
ranges, which matches the Cup Pyramid light grid. Finally the wall time, the
simulation speed relative to real time, and the disk use.

## Data flywheel

1. Look at `failure_tags` and the per-factor rates in `summary.json` to see
   where the policy fails. `contact_sheet.png` and the videos in `fail/` show
   how it fails.
2. `store.py compare --rollout-log rollout.jsonl` lists the failed starts that
   the training dataset does not cover; record there next
   ([Data Verification §5](data_verification.md#5-compare-the-dataset-with-a-rollout)).
3. `trajectory.npz` of failed episodes shows the step where progress stopped:
   the start state for targeted recordings.

## Disk use

Measured on the first runs: see `disk_mb` in `summary.json`. Estimate: video
at 1280 × 480, 30 fps, H.264 CRF 23 is about 0.15–0.3 MB per simulated second.
A Cup Pyramid failure (130 s) is about 20–40 MB, a success about 10–25 MB.
`trajectory.npz` is about 1–2 MB per episode. 100 Cup Pyramid episodes come to
about 2–4 GB; 100 Cup Stacking episodes (20 s) about 0.3–0.6 GB.
`--video fail` or `--video_scale 0.5` cuts this by roughly half to two thirds.
