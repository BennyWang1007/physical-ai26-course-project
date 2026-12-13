# Rollout Analysis Feedback: Cup Stacking, ACT v2-200 @ 100k

**Model:** `cup_stacking-entry-act-cup-basic-v2-200` @ 100k (ACT, trained by dfhuang on `luluboy/cup-basic-v2-200`, 200 episodes)
**Evaluation:** `eval/cup_stacking_eval.py`, 100 episodes, seed 42, `scripts/infer.py` (Slurm job 831180, cp18)
**Date:** 2026-12-13

## Result

| | |
|---|---|
| Success rate | **79% (79/100)**, Wilson 95% CI [0.700, 0.858] |
| Target | 90% (gap: 11 points) |
| Failures | 21 |

## How we analysed the failures

1. **Why the logged "timeout" is not used as the cause.** The run file (`failures: 21 timeout`) and `summary.json` (`failure_tags: {"timeout": 21}`) list all 21 failures as timeout. But the eval ends an episode in only two ways: success, or the 20 s limit. So every failure is tagged timeout, whatever went wrong. The tag says how an episode ended, not why it failed. We classified each failure by its actual cause instead.
2. **Per-episode signals from `trajectory.npz`:** cup position and orientation, finger width, and gripper command at every step.
   - *Grasp failure:* the blue cup never rises off the table, and the fingers close to 0 width. That means they closed on air; on a held cup the width is ~0.053.
   - *Placement offset:* the cup is lifted and carried over the pink cup, then tips over (>45°) right after the gripper opens. The offset is measured at the moment the fingers start to open.
   - *Knocked over / dropped in transit / stuck or oscillating:* checked with pink-cup motion and tilt, cup height while carried, and arm motion in the last 5 s.
3. **Start conditions** (cup positions, lighting, instruction form) come from `episodes.csv` / `meta.json`, not from video.
4. **Video check:** key frames from all 21 failure videos were reviewed. Every classification matched.
5. **Data coverage:** we compared the eval start positions with frame 0 of all 200 training episodes (`object_position.*` in the dataset).

## Failure breakdown

| Category | Episodes | What happens |
|---|---|---|
| Grasp failure | **13** | The first grasp (~3.8 s) closes in front of the cup. Afterwards the policy either keeps re-grasping near the cup (8) or moves to the pink cup with an empty gripper and stays there (5: ep025 036 062 063 067). |
| Placement offset | **8** | The cup is carried correctly but released 2.0–10.2 cm off-center (tolerance ±2 cm). It lands on the pink cup's rim and tips over. No consistent offset direction. |
| Dropped in transit / Knocked over / Stuck or oscillating | 0 | The pink cup never moved more than 1.3 cm. The cup was never dropped while carried. |

Lighting and instruction form show no clear effect: color phrasing failed 11/44, name phrasing 10/56.

## Root cause of grasp failures: a gap in the training data

Grasp failures cluster where the **blue cup starts at low x and high y**.

| Blue cup start region | Training episodes | Eval episodes | Grasp failures |
|---|---|---|---|
| x ≤ 8.847 and y > 6.522 | **0 / 200** | 6 | **6 / 6** |
| x ≤ 8.887 and y > 6.522 | **0 / 200** | 13 | 8 / 13 |
| Everywhere else | 200 | 87 | 5 / 87 |

- For grasp-failure episodes, the nearest training start is **2.5 cm** away on average. For successes it is **0.7 cm**.
- Most grasp-failure starts have **no training episode within 2 cm**. Successes have about 7.
- The training data covers the eval x and y ranges on each axis separately, but not this corner together. Checking each axis alone misses the gap.

## Recommendations

1. **Record demonstrations in the empty corner:** blue cup x ≈ 8.80–8.89, y ≈ 6.48–6.58 (world frame), with the pink cup still sampled as in eval. Neighboring cells hold 15–20 training episodes each, so ~30 new episodes should bring this area to similar density. This addresses up to 13 failures.
2. **Placement offset (8 failures):** check whether the demonstrations release over the pink cup's center or near its rim. If the demos are tight, more steps or a shorter action chunk may help the final alignment.
3. **Re-evaluate** with the same seed (42) and episode count (100), so results stay comparable. 【ps: v3-200 已補上這個角落，先看它的 rollout 結果再決定要不要補錄】

## Files

The rollout output is not in git (`outputs/` is ignored). On the HPC it is at `/mnt/bapve/thome/dfhuang/physical-ai26-course-project/outputs/infer/cup_stacking-entry-act-cup-basic-v2-200@100k/cup_stacking_eval_seed42_20261213-132427/`. A copy is in srgu's repo at the same relative path; only that copy has `failure_classification.csv`.

- `failure_classification.csv`: category, evidence, start conditions and video note for every failure
- `rollout.jsonl`, `episodes.csv`, `summary.json`: rollout log and metrics
- `fail/epXXX/video.mp4`: failure videos
