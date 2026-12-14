# Dataset Comparison: Cup Stacking (Entry), v2-200 vs v3-200

**Datasets:** v2-200 (`cup-basic-v2-200`) vs v3-200 (`luluboy/cup-basic-v3-200`), 200 demos each
**Models:** ACT and Diffusion Policy trained on each dataset. dfhuang trained both datasets with the same config, so only the dataset differs. Benny trained v2-200 with a checkpoint sweep.
**Evaluation:** `eval/cup_stacking_eval.py`, `scripts/infer.py`. Seed 42, 100 episodes. The start conditions (cup positions and lighting) are identical across runs, verified per episode, so every row below sees the same 100 scenes.
**Date:** 2026-12-14
**Related sheets:** `cup_stacking-entry-cup-basic-v3-200_root_cause.md` (details of the v3 investigation), `cup_stacking-e1-act-basicv2_200_60k_90k_seed_check.md`

## Bottom line

- **v2-200 is the dataset to use now.** Its best models reach 82–83%. Every v3-200 model scores 1–5%, for both ACT and DP and at both 60k and 100k.
- **The v3 gap is not a problem with the demos.** The v3 demos are valid, the training is normal, and the model predicts the grasp correctly offline. The failure appears only in closed loop: the policy carries the gripper about 4.5 cm past the cup and closes beside it.
- **v3's slower, longer demo script appears to make the policy sensitive to a timing mismatch between recording and eval.** In eval the robot follows actions about twice as fast as in the recordings. Both datasets have this mismatch, but v2 tolerates it.
- **v3 does fix v2's coverage hole, but this cannot pay off until the closed-loop drift is solved.** A test with a shorter action horizon is running (see the last section).

## 1. Success rates (seed 42, 100 episodes)

| Model | Checkpoint | v2-200 | v3-200 |
|---|---|---|---|
| ACT (dfhuang, same config for both datasets) | 60k | – | **3%** [0.01, 0.08] |
| ACT (dfhuang) | 100k | **79%** [0.70, 0.86] | **5%** [0.02, 0.11] |
| DP (dfhuang) | 60k | – | **1%** [0.00, 0.05] |
| DP (dfhuang) | 100k | **71%** [0.61, 0.79] | **4%** [0.02, 0.10] |
| ACT (Benny e1) | 60k | **83%** (seed 0: 81%, **82% over 200 eps**) | – |
| DP (Benny e1) | 100k | **83%** (seed 0 not run yet) | – |

Brackets give Wilson 95% intervals. The target is 90%.

Benny's v2-200 sweep, for reference:

| Checkpoint | 10k | 20k | 30k | 40k | 50k | 60k | 70k | 80k | 90k | 100k |
|---|---|---|---|---|---|---|---|---|---|---|
| ACT | 39% | 17% | 19% | 60% | 63% | **83%** | 47% | 73% | 84% | 75% |
| DP | – | 0% | – | 22% | running | 16% | 40% | 59% | 72% | **83%** |

ACT's success rate jumps by up to 37 points between neighbouring checkpoints. Pick checkpoints with at least two seeds.

## 2. The datasets

| | v2-200 | v3-200 |
|---|---|---|
| Demos that lift and stack the cup | 196/200 | 194/200 |
| Episode length | ~595 frames | ~950 frames |
| Approach | Continuous | Slower, with a ~34-frame stop just before the gripper closes |
| Lift height | ~17 cm | ~37 cm |
| Approach left after t=200 | ~35 frames | none (already at the grasp point) |
| Cup ranges, lighting, robot start pose, front camera | same | same (camera aligned to 0.16 px) |
| Lag from action to robot state | 8 frames | 8 frames |
| Eval-environment lag | 4 frames | 4 frames |

**Coverage (spec grid `specs/cup_stacking/object_pose.ttl`: 4×4 cells of 5 cm, min 3 demos per cell):**

- v2-200 lacks the corner at blue x 8.80–8.85, high y (6.48–6.58), with 0/2/3 demos in those cells. 8 of the 13 grasp failures of v2 ACT 100k start there.
- v3-200 fills that corner (14/12/31 demos) but is thinner elsewhere. For example, the cell at x 8.95–9.00, y 6.43–6.48 holds 3 demos (v2: 24).

## 3. How the models fail

| | v2-200 (ACT 100k, 21 failures) | v3-200 (ACT 60k, 97 failures) |
|---|---|---|
| Main failure | 13 grasp failures, mostly in the corner that has few demos | 96 never lift the cup: the gripper closes beside it at ~4.5 s and pushes it away |
| Other | 8 placement offsets (released 2–10 cm off centre, tips over on the rim) | 1 knocked over |
| Where | Clustered in sparse cells | **Everywhere**, so coverage is not the cause |
| Grasp xy error at first close | (+1.0, +0.3) cm | (−4.2, +1.8) cm, std ~1 cm |
| Policy's own action target at close | 1.1 cm from the cup | 5.0 cm from the cup |

**Per episode (same 100 scenes):**

- Across the four v3 runs, 10 distinct episodes succeed at least once. v2 ACT 60k also succeeds on 8 of them. The v3 successes are easy scenes, not the corner that v3 was meant to fix.
- 11 episodes fail under both v2 ACT models (60k Benny, 100k dfhuang): 6, 10, 20, 36, 56, 62, 64, 66, 67, 88, 89. v3 succeeds on 2 of them (36, 89). At a 3–5% success rate this is noise, so it says nothing yet about the corner coverage.
- v3's successful episodes take 17–19 s of the 20 s limit, because its demo script is slower.

## 4. Why v3 fails in closed loop

From the root-cause sheet, summarised here.

**Ruled out:**

| Possible cause | Check | Result |
|---|---|---|
| Data content | demo success, grasp pose vs cup (R² ≈ 0.99), ranges, camera | same quality as v2 |
| Training | config identical except dataset; loss 0.048 @ 60k (v2: 0.040) | normal |
| Model | offline on v3 frames, predicted grasp within 0.2 cm; on v2-rollout eval frames, within ~0.5 cm | fine |
| Pipeline | offline replay reproduces executed actions to 0.3 cm | matches eval |

**What happens:** the offset from the demos grows from 0 at t=60 to about 5 cm at t=210. With ACT `n_action_steps=100`, the chunk predicted at t=100 already ends 3.2 cm past the cup. The chunk at t=200 then closes in place, at frame ~271 instead of the demos' ~297.

**Likely mechanism:** the eval robot follows actions about twice as fast as the recordings (lag 4 vs 8 frames, per-step gain 0.28 vs 0.125 on joints 5–7). The arm therefore runs ahead of where the training data expects it, and each long open-loop chunk adds to the drift. A v3 demo is already at the grasp point by t=200, so the policy has no room left to correct. A v2 demo still has about 35 frames of approach after t=200. This mismatch may also explain part of v2's placement offsets.

## 5. Test in progress: shorter action horizon

v3 ACT 60k is being re-run with `--policy_action_horizon=20` and `=30`, so the policy re-plans every 20 or 30 steps instead of every 100. Same seed, same 100 episodes. Jobs 831308 and 831309 on cp18, output in `outputs/infer/cup_stacking-entry-act-cup-basic-v3-200@60k-h{20,30}/`.

| Horizon | Success rate |
|---|---|
| 100 (default) | 3% |
| 30 | _pending_ |
| 20 | _pending_ |

- **Clear rise:** open-loop overshoot is confirmed as the main cause. Then also run v2 ACT 60k with a short horizon, which may improve placement.
- **No change:** the cause lies elsewhere. The next suspect is the recording controller settings.

## Recommendations

1. **Keep v2-200 as the main dataset** for training and reporting: ACT 60k at 82% (two seeds). Run seed 0 for DP 100k (83% on seed 42) to see whether it is the better model.
2. **To reach 90% with v2:** close v2's coverage hole (the low-x, high-y corner) by adding v3-style corner demos recorded with v2's script timing, rather than switching to v3 as a whole.
