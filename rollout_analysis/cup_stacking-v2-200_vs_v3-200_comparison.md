# Dataset Comparison: Cup Stacking (Entry), v2-200 vs v3-200

**Datasets:** v2-200 (`cup-basic-v2-200`) vs v3-200 (`luluboy/cup-basic-v3-200`), 200 demos each
**Models:** ACT and Diffusion Policy trained on each dataset. dfhuang trained both datasets with the same config, so only the dataset differs. Benny trained v2-200 with a checkpoint sweep.
**Evaluation:** `eval/cup_stacking_eval.py`, `scripts/infer.py`. Seed 42, 100 episodes. The start conditions (cup positions and lighting) are identical across runs, verified per episode, so every row below sees the same 100 scenes.
**Date:** 2026-12-14 (updated in the evening: the "2x faster" mechanism is disproven, sections 4–5)
**Related sheets:** `cup_stacking-entry-cup-basic-v3-200_root_cause.md` (details of the v3 investigation), `cup_stacking-e1-act-basicv2_200_60k_90k_seed_check.md`

## Bottom line

- **v2-200 is the dataset to use now.** Its best models reach 82–83%. Every v3-200 model scores 1–5%, for both ACT and DP and at both 60k and 100k.
- **The v3 gap is not a problem with the demos.** The v3 demos are valid, the training is normal, and the model predicts the grasp correctly offline. The failure appears only in closed loop: the policy carries the gripper about 4.5 cm past the cup and closes beside it.
- **Recording and eval are not mismatched.** Both use the same controller, and the recorded v3 actions replay open-loop with 50/50 success in the eval environment. The earlier "eval robot follows actions twice as fast" was a fitting artefact.
- **The v3 policy amplifies small early deviations.** A handover test shows that its grasp failure arises in the first 30–60 frames under policy control, and that it also loses about 40% after the grasp. v3 was recorded with a `--wait_for_arrival` option that is not in this repository: longer demos of varying length, a pause before the close and a higher lift. Which of these differences causes the sensitivity has not been isolated.
- **v3 does fix v2's coverage hole, but its closed-loop sensitivity outweighs that.** Re-planning more often (action horizon 20 or 30) does not help (7%, 2%).

## 1. Success rates (seed 42, 100 episodes)

| Model | Checkpoint | v2-200 | v3-200 |
|---|---|---|---|
| ACT (dfhuang, same config for both datasets) | 60k | – | **3%** [0.01, 0.08] |
| ACT (dfhuang) | 100k | **79%** [0.70, 0.86] | **5%** [0.02, 0.11] |
| DP (dfhuang) | 60k | – | **1%** [0.00, 0.05] |
| DP (dfhuang) | 100k | **71%** [0.61, 0.79] | **4%** [0.02, 0.10] |
| ACT (Benny e1) | 60k | **83%** (seed 0: 81%, **82% over 200 eps**) | – |
| DP (Benny e1) | 100k | **83%** (seed 0: 84%, **83.5% over 200 eps**) | – |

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
| Episode length | 595 frames in every demo | 883–966 frames (median 958) |
| Approach | Continuous; close at frame 235 in every demo | Slower, with a stop just before the gripper closes; close at frames 291–307 |
| Lift height | ~17 cm | ~37 cm |
| Approach left after t=200 | ~35 frames | none (already at the grasp point) |
| Cup ranges, lighting, robot start pose, front camera | same | same (camera aligned to 0.16 px) |
| Recording option | repository script | `--wait_for_arrival` (Hub commit), not in this repository |
| Open-loop replay of the recorded actions in eval | 30/30 succeed | 50/50 succeed |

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

**Disproven mechanism:** an earlier version proposed that the eval robot follows actions about twice as fast as the recordings (lag 4 vs 8 frames, gain 0.28 vs 0.125). Recording and eval call the same `use_joint_position_actions()` controller, and the recorded actions replay as recorded, so this was a fitting artefact: the scripted policy's actions sit only one small IK step ahead of the state.

**What the handover test shows** (demo actions up to frame k, then the policy; demos 1–10):

| Handover k | 0 | 30 | 60 | 100 | 200–650 |
|---|---|---|---|---|---|
| v3 ACT 60k: success / lifted | 1/10 / 2/10 | 0/10 / 1/10 | 3/10 / 8/10 | 13/20 / 18/20 | 5–6/10 / 9–10/10 |
| v2 ACT 60k: success / lifted | 9/10 / 9/10 | 8/10 / 10/10 | 9/10 / 10/10 | – | 8–10/10 / 10/10 |

The v3 policy's early commands are no further from its demo than v2's (about 0.1 rad), yet v3 turns these deviations into a miss at the grasp. Details are in the root-cause sheet, sections 3–4.

## 5. Test: shorter action horizon (done)

v3 ACT 60k was re-run with `--policy_action_horizon=20` and `=30` (re-planning every 20 or 30 steps instead of every 100). Same seed, same 100 episodes, jobs 831308 and 831309.

| Horizon | Success rate |
|---|---|
| 100 (default) | 3% |
| 30 | 2% [0.01, 0.07] |
| 20 | 7% [0.03, 0.14] |

No meaningful change, so open-loop chunk length is not the cause.

## Recommendations

1. **Keep v2-200 as the main dataset** for training and reporting: ACT 60k at 82% (two seeds). DP 100k is equal within noise (83.5% over two seeds) and is kept as the comparison model.
2. **To reach 90% with v2:** close v2's coverage hole (the low-x, high-y corner) by recording extra corner demos with the repository's v2 script and without `--wait_for_arrival`, as described in `cup_stacking-v2-corner_recording_plan.md`.
