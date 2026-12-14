# Root Cause Check: Cup Stacking, v3-200 (ACT and DP) fail at 1–7%

**Models:** `cup_stacking-entry-{act,dp}-cup-basic-v3-200` @ 60k and @ 100k (trained by dfhuang on `luluboy/cup-basic-v3-200`)
**Compared with:** v2-200 models (`cup_stacking-entry-act-cup-basic-v2-200` @ 100k, same trainer and config; `cup_stacking-e1-act-basicv2_200` @ 60k, Benny)
**Evaluation:** `eval/cup_stacking_eval.py`, seed 42, 100 episodes, `scripts/infer.py` on cp18
**Date:** 2026-12-14 (updated in the evening with the open-loop replay and handover tests)

## All results so far (Cup Stacking, Entry)

| Data | Model | Checkpoint | seed 42 | seed 0 | Note |
|---|---|---|---|---|---|
| v2-200 | ACT (Benny e1) | **60k** | 83% | 81% | **82% over 200 eps: main model** |
| v2-200 | ACT (Benny e1) | 90k | 84% | 68% | 76% over 200 eps |
| v2-200 | ACT (dfhuang) | 100k | 79% | – | |
| v2-200 | DP (Benny e1) | 100k | 83% | 84% | 83.5% over 200 eps |
| v2-200 | DP (dfhuang) | 100k | 71% | – | |
| v3-200 | ACT (dfhuang) | 60k | 3% | – | |
| v3-200 | ACT (dfhuang) | 60k, `--policy_action_horizon=20` | 7% [0.03, 0.14] | – | re-plans every 20 steps |
| v3-200 | ACT (dfhuang) | 60k, `--policy_action_horizon=30` | 2% [0.01, 0.07] | – | re-plans every 30 steps |
| v3-200 | ACT (dfhuang) | 100k | 5% | – | |
| v3-200 | DP (dfhuang) | 60k | 1% | – | |
| v3-200 | DP (dfhuang) | 100k | 4% | – | |

The target is 90%. Brackets give Wilson 95% intervals.

## Summary

- **The v3 data, the training, the trained model, the pipeline and the environment are all fine.** Replaying the recorded v3 actions open-loop in today's eval environment succeeds 50/50.
- **The failure is the policy's closed-loop behaviour, and it starts in the first 30–60 frames.**
  - When the policy drives from the start, it lifts the cup in only 2/10 runs.
  - When the demo drives the first 60 frames, it lifts the cup in 8/10 runs; after 100 frames, in 18/20.
  - The v2 policy lifts the cup from any handover point.
  - In those first frames, the v3 policy's commands are no further from its demo than the v2 policy's are from its own (about 0.1 rad). So v3 does not start out wrong: it amplifies small early deviations that v2 tolerates.
- **v3 is also weaker after the grasp.** With the cup already lifted or in hand, the v3 policy succeeds only 5–6/10; v2 succeeds 10/10.
- **v3 was recorded differently from v2.** Its Hub commit says it was recorded "with `--wait_for_arrival`", a flag that is not in our repository. Its demos are longer and vary in length, pause before the grasp and lift higher. This is the most likely reason for the higher sensitivity, but which of these changes matters has not been tested.
- **The earlier "likely mechanism" is disproven.** That was the claim that the eval robot follows actions twice as fast as in the recordings. Recording and eval use the same controller.

## 1. How v3 was recorded

The Hub history of `luluboy/cup-basic-v3-200` has one data commit (2026-12-12):

> v3: full eval-range collection with `--wait_for_arrival` (cp18 + luluboy)

`--wait_for_arrival` is not in `scripts/datagen/generate.py`, and no commit on any branch of this repository contains it. The recording code is only on luluboy's side, so **ask luluboy for the exact changes.** The name suggests that each phase of the scripted policy waits until the arm reaches its waypoint before moving on.

What the data shows:

| | v2-200 | v3-200 |
|---|---|---|
| Episode length | all 595 frames | 883–966 frames (median 958) |
| First gripper close | frame 235 in every episode | frames 291–307 |
| Gripper open (release) | frame 515 in every episode | frames 803–886 |
| Near-static frames in the 2 s before the close (joint motion < 0.001 rad per frame) | 0 | ~10 (median) |
| Lift height | ~17 cm | ~37 cm |
| Arm motion in the first 100 frames | same as v3 | same as v2 |

v2 matches the repository's scripted policy exactly. Its phases last 160/80/20/100/120/40/80 steps (600 in total). The LeRobot recorder drops the first 5 steps, which gives 595 frames, the close at frame 235 and the release at frame 515. Both datasets are time-driven in the sense that the grasp time does not depend on the cup position (correlation 0.07 for v3), so time-triggered grasping is not what separates them.

## 2. Ruled out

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
| Offline replay of the rollout | Reproduces the executed actions to within 0.3 cm, so the offline setup matches eval |
| Coverage | Failures happen in every start cell |
| Action horizon | Re-planning every 20 or 30 steps gives 7% and 2% (default 100: 3%) |
| **Recording vs eval controller** | Both `scripts/datagen/generate.py` and `scripts/infer.py` call `use_joint_position_actions()`: absolute joint-position targets, stiffness 80, damping 4, decimation 1, 60 Hz |
| **Recording vs eval environment** | Open-loop replay of the recorded actions succeeds 50/50 for v3 (section 3) |

## 3. Open-loop replay of the recorded demos

**Method** (`outputs/replay/replay_dataset.py`, job 831316):
1. Reset the eval environment.
2. Put the robot joints and both cups at the demo's recorded frame-0 state.
3. Execute the recorded actions step by step, with no policy.

We ran 50 v3 demos and 30 v2 demos as a control.

| | v3-200 (50 demos) | v2-200 (30 demos) |
|---|---|---|
| Reach the eval success condition | **50/50** | **30/30** |
| Joint error vs recording (median of per-episode means) | 0.0068 rad | 0.0089 rad |
| Blue cup path vs recording, until release | within ~2 cm | within ~2 cm |
| Lift height, recorded / replayed | 30–44 / 30–44 cm | 14–18 / 16–19 cm |

- **The demos replay as recorded**, so recording and eval behave the same.
- **The "2x faster" fit was an artefact.** The scripted policy sends "current joints plus one small, clamped IK step" as its action, so the recorded action always sits only slightly ahead of the state. Fitting a lag and gain to such actions gives smaller values than fitting them to a policy's action chunks.
- **A side note that does not affect the score:** the eval success condition fires about 11 frames before the gripper opens, while the cup is still held. After the release, the cup slips off the pink cup in replay in 26/50 v3 and 9/30 v2 demos, although the recordings stay stacked. The release is sensitive to very small differences.

## 4. Handover test: where the policy goes wrong

**Method** (`outputs/handover/handover.py`; jobs 831319, 831322, 831323):
1. Reset the eval environment to the demo's recorded frame-0 state: robot joints, cups, lighting and instruction.
2. Execute the demo's actions up to frame k.
3. Let the policy take over until the eval success condition fires or the 20 s budget (1200 steps from frame 0) runs out.

The policy wrapper is `LeRobotSyncPolicy` taken verbatim from `scripts/infer.py`. Demos 1–10 of each dataset; v3 ACT 60k on v3 demos, v2 ACT 60k (Benny) on v2 demos.

| Handover k | Demo phase (v3) | v3 success | v3 lifted | v2 success | v2 lifted |
|---|---|---|---|---|---|
| 0 | policy from the start | **1/10** | **2/10** | **9/10** | 9/10 |
| 30 | moving towards the blue cup | 0/10 | 1/10 | 8/10 | 10/10 |
| 60 | moving towards the blue cup | 3/10 | 8/10 | 9/10 | 10/10 |
| 100 | moving towards the blue cup | 13/20 | 18/20 | – | – |
| 150 | (v2: approach) | – | – | 8/10 | 10/10 |
| 200 | approach | 6/10 | 10/10 | – | – |
| 230 | (v2: just before the close at 235) | – | – | 10/10 | 10/10 |
| 260 | approach | 6/10 | 9/10 | – | – |
| 290 | pause before the close | 5/10 | 10/10 | – | – |
| 320 | just grasped | 5/10 | 10/10 | – | – |
| 450 | lifting | 5/10 | 10/10 | – | – |
| 650 | carrying | 6/10 | 10/10 | – | – |

- **The setup reproduces the eval.** At k=0, v3 scores 1/10 (eval: 3%) and v2 scores 9/10 (eval: 82%).
- **The v3 grasp failure arises in the first 30–60 frames under policy control.** If the demo drives those frames, the v3 policy lifts the cup in most runs.
- **v3's early commands are not grossly wrong.** The summed joint difference between the policy's commands and its demo's at t = 10, 30, 60, 100 is about 0.1 rad for both v3 and v2. v3 turns a deviation of the same size into a miss at the grasp. This matches the drift reported below, which builds up from t=60 to t=210.
- **v3 also loses about 40% after the grasp,** even when handed over with the cup in hand (k=650: 6/10). v2 does not. These post-grasp failures have not yet been classified.
- **Caveat:** a teleported scene needs a re-render and the camera data marked as outdated before the first observation, as `env.reset()` does. Without that, the policy plans from a stale image. The first run's k=1 results (v2: 1/9) were invalid for that reason and are left out of the table.

## 5. What goes wrong in closed loop (from the rollouts)

Fingertip positions come from Panda forward kinematics (robot base at (9.0, 6.0, 0.9), rotated 90° about z). Checked against the demos: fingertip at grasp is 0.4–0.5 cm from the cup.

1. **Constant overshoot.** At the first gripper close, the fingertip is at the correct height but off in xy. For v3 ACT 60k the offset from the cup is (−4.2, +1.8) cm with a std of about 1 cm. A regression of grasp xy on blue cup xy has slope 1.1, so the policy does follow the cup. For v2 ACT 100k the offset is (+1.0, +0.3) cm.
2. **The policy's own targets miss.** The action target at close is 5.0 cm from the cup (v2: 1.1 cm). This is not the robot failing to follow the policy.
3. **The drift builds up during the approach.** Relative to the demos, the rollout offset grows from 0 at t=60 to about 5 cm at t=210. With ACT `n_action_steps=100`, the chunk predicted from the observation at t=100 already ends 3.2 cm past the cup. The chunk at t=200 then closes in place.
4. **The close comes early.** The rollout closes at frame ~271 (median). The demos close at ~297.
5. **Wrist video** (ep002): in the v3 rollout the cup ends up outside the right finger at close. In the v2 rollout and the v3 demo it sits between the fingers.

The v3 DP checkpoints show the same failure (xy offset of 8.0–8.4 cm at the first close).

## 6. Disproven: "the eval robot follows actions twice as fast"

An earlier version of this sheet proposed that the eval robot tracks actions about twice as fast as the recordings (lag 4 vs 8 frames, per-step gain 0.28 vs 0.125 on joints 5–7). Sections 2 and 3 disprove this: recording and eval use the same controller, and the recorded actions replay as recorded. The difference came from the shape of the actions being fitted, not from the robot.

## 7. Remaining explanation (not tested)

What is left is that v3's demos make the policy sensitive to small closed-loop deviations. The candidates are the ways in which v3 was recorded differently, presumably through `--wait_for_arrival`:
- episode lengths that vary from demo to demo, where v2's are fixed;
- slower motion overall (1.6x longer);
- a pause before the close;
- a higher lift.

Which of these matters has not been isolated. It would take recording small v3-style variants that change one factor at a time, which is outside the current scope (no re-recording of v3).

## Recommendations

1. **No further v3 work is needed for the 90% goal.** Keep v2-200 as the main dataset. ACT v2 60k is the main model (see `cup_stacking-e1-v2_200_act60k_vs_act100k_vs_dp100k.md`).
2. **Record new data only with the repository's v2 script and settings.** Do not use `--wait_for_arrival`. Check that every episode has 595 frames, closes at frame 235 and releases at frame 515 (`cup_stacking-v2-corner_recording_plan.md`).
3. **Ask luluboy** for the `--wait_for_arrival` code and the full list of v3 changes, to document them.
4. **Optional:** classify v3's post-grasp failures (handover k ≥ 320) to see whether they are placement offsets like v2's.
