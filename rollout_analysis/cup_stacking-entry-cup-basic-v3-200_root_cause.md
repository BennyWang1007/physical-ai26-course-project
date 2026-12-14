# Root Cause Check: Cup Stacking, v3-200 (ACT and DP) fail at 1–4%

**Models:** `cup_stacking-entry-{act,dp}-cup-basic-v3-200` @ 60k and @ 100k (trained by dfhuang on `luluboy/cup-basic-v3-200`)
**Compared with:** `cup_stacking-entry-act-cup-basic-v2-200` @ 100k (same trainer, same config, v2 data)
**Evaluation:** `eval/cup_stacking_eval.py`, seed 42, 100 episodes, `scripts/infer.py` on cp18
**Date:** 2026-12-14

## All results so far (Cup Stacking, Entry)

| Data | Model | Checkpoint | seed 42 | seed 0 | Note |
|---|---|---|---|---|---|
| v2-200 | ACT (Benny e1) | **60k** | 83% | 81% | **82% over 200 eps: current best** |
| v2-200 | ACT (Benny e1) | 90k | 84% | 68% | 76% over 200 eps |
| v2-200 | ACT (dfhuang) | 100k | 79% | – | |
| v2-200 | DP (dfhuang) | 100k | 71% | – | |
| v3-200 | ACT (dfhuang) | 60k | 3% | – | |
| v3-200 | ACT (dfhuang) | 100k | 1/39 so far | – | still running at 11:28 |
| v3-200 | DP (dfhuang) | 60k | 1% | – | |
| v3-200 | DP (dfhuang) | 100k | 4% | – | |

The target is 90%. Benny's seed 42 numbers come from earlier sheets.

## Summary

**The v3 data, the training and the trained model are all fine. The failure appears only in closed loop in the eval environment:** the policy carries the gripper about 4.5 cm past the blue cup and closes beside it. This happens in every start cell, so coverage is not the cause. v3 does fill the corner that v2 lacked, but that is not the bottleneck here. A likely mechanism is given below. It has not been tested yet.

## Ruled out

| Check | Result |
|---|---|
| Do the v3 demos succeed? | 194/200 lift the cup and stack it (v2: 196/200) |
| Does the demo grasp pose follow the cup? | R² 0.82–0.99 from cup xy to joints at the grasp frame, the same as v2 |
| Cup ranges, lighting, start pose | Same in v2, v3 and eval (blue x 8.80–9.00, y 6.38–6.58; light 2.5k–8k, 3.0k–6.5k K) |
| Front camera | v2 vs v3 frame 0 aligned to 0.16 px (phase correlation) |
| Training config | `config.json`, `train_config.json` and the processors are identical except the dataset |
| Loss curve | Normal: 0.048 @ 60k (v2: 0.040), no NaN |
| Model offline on v3 dataset frames | Predicted fingertip at grasp within 0.2 cm of ground truth (v2 model on v2 data: 0.2 cm) |
| Model offline on eval frames | Given the **v2 rollout's** eval frames near the cup, the v3 model predicts the grasp within ~0.5 cm |

The offline replay of the v3 rollout reproduces the actions that were executed to within 0.3 cm, so the offline setup matches eval.

## What goes wrong

Fingertip positions come from Panda forward kinematics (robot base at (9.0, 6.0, 0.9), rotated 90° about z). Checked against the demos: fingertip at grasp is 0.4–0.5 cm from the cup.

1. **Constant overshoot.** At the first gripper close, the fingertip is at the correct height but off in xy. For v3 ACT 60k the offset from the cup is (−4.2, +1.8) cm with a std of about 1 cm. A regression of grasp xy on blue cup xy has slope 1.1, so the policy does follow the cup. For v2 ACT 100k the offset is (+1.0, +0.3) cm.
2. **The policy's own targets miss.** The action target at close is 5.0 cm from the cup (v2: 1.1 cm). This is not the robot failing to follow the policy.
3. **The drift builds up during the approach.** Relative to the demos, the rollout offset grows from 0 at t=60 to about 5 cm at t=210. With ACT `n_action_steps=100`, the chunk predicted from the observation at t=100 already ends 3.2 cm past the cup. The chunk at t=200 then closes in place.
4. **The close comes early.** The rollout closes at frame ~271 (median). The demos close at ~297.
5. **Wrist video** (ep002): in the v3 rollout the cup ends up outside the right finger at close. In the v2 rollout and the v3 demo it sits between the fingers.

The v3 DP checkpoints show the same failure (xy offset of 8.0–8.4 cm at the first close).

## Likely mechanism (not tested)

- **The eval robot follows actions about twice as fast as the recorded data.** State lags action by 4 frames in eval and by 8 frames in both datasets. The per-step tracking gain is 0.28 vs 0.125 on joints 5–7. This holds for both v2 and v3 rollouts, so the arm runs ahead of where the training data expects it, and each open-loop chunk pushes further.
- **The v3 script is more sensitive to this.** v3 demos approach more slowly, stop for about 34 frames just before closing, lift to about 37 cm (v2: 17 cm), and run about 950 frames (v2: 595). By t=200 a v3 demo is already at the grasp point and about to close, so the policy has no room left to correct. A v2 demo still has about 35 frames of approach after t=200.

This mismatch may also explain part of v2's placement offsets.

## Recommendations

1. **Cheap test, no retraining:** re-run v3 ACT 60k with `--policy_action_horizon=20` (or 30), so the policy re-plans more often. If the success rate rises clearly, the open-loop overshoot is confirmed. Run v2 ACT 60k the same way, since it may improve too.
2. **Ask the data recorder** whether the controller settings used for recording (joint stiffness, damping, decimation) match the eval environment. The lag of 8 vs 4 frames suggests they do not.
3. Hold off on more v3 recording or training until 1 and 2 are answered.
