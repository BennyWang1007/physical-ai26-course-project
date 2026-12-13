# Rollout Analysis Feedback: Cup Stacking, ACT v2-200 @ 90k (Benny)

**Model:** `cup_stacking-e1-act-basicv2_200` @ 90k (ACT, trained by Benny on `luluboy/cup-basic-v2-200`, 200 episodes)
**Evaluation:** `eval/cup_stacking_eval.py`, 100 episodes, seed 42, `scripts/infer.py` (cp16, 2026-12-13)
**Date:** 2026-12-13

## Result

| | |
|---|---|
| Success rate | **84% (84/100)**, Wilson 95% CI [0.756, 0.899] |
| Target | 90% (gap: 6 points) |
| Failures | 16 |

This rollout uses the same seed and episode count as dfhuang's `cup_stacking-entry-act-cup-basic-v2-200` @ 100k (79%). The start conditions (cup positions, lighting, wording) are identical episode by episode, so the two models can be compared per episode.

## How we analysed the failures

1. **Why the logged "timeout" is not used as the cause.** The eval ends an episode in only two ways: success, or the 20 s limit. So every failure is tagged timeout, whatever went wrong. We classified each failure by its actual cause instead.
2. **Per-episode signals from `trajectory.npz`:** cup position and orientation, finger width, and gripper command at every step (same method and thresholds as the 100k analysis).
3. **Start conditions** from `episodes.csv` / `meta.json`.
4. **Video check:** key frames from all 16 failure videos were reviewed. Every classification matched.
5. **Data coverage:** blue cup start cells from `specs/cup_stacking/object_pose.ttl` (4×4 grid, 5 cm cells) compared with frame 0 of the 200 training episodes.

## Failure breakdown

| Category | Episodes | What happens |
|---|---|---|
| Grasp failure | **10** | The first grasp (~3.8 s) closes in front of the cup (finger width 0). Afterwards the policy keeps re-grasping near the cup (7, with 9–13 gripper closes in 5 of them) or moves to the pink cup with an empty gripper (3: ep036 062 063). |
| Placement offset | **6** | The cup is carried correctly but released 2.5–4.6 cm off-center, **always toward −x** (dx −2.5 to −4.6 cm, dy within ±1.3 cm). It lands on the rim and tips over. |
| Dropped in transit / Knocked over / Stuck or oscillating | 0 | The pink cup never moved more than 0.9 cm. The cup was never dropped while carried. |

## Comparison with  100k (same episodes)

| | 100k fail | 100k success |
|---|---|---|
| **90k fail** | 13 (11 same category) | 3 (ep024, ep030 grasp; ep047 placement) |
| **90k success** | 8 (3 grasp, 5 placement) | 76 |

- **The same 8 grasp failures appear in both models** (ep001 006 036 062 063 067 081 093). Two separately trained ACT models fail on the same starts. That points to the training data, not to one model.
- 90k mostly gains on placement: 5 of the 100k placement failures succeed at 90k.

## Root cause analysis

**Grasp failures: the same training-data gap as the 100k model.**

- 9 of 10 grasp failures start in blue-cup cells with ≤ 3 training episodes (x 8.80–8.90 at high y). The exception is ep093, in a cell with 10 episodes.
- 22 eval episodes start in those sparse cells: 9 failed to grasp (41%). In the other 78 episodes, 1 failed to grasp.

**Placement offset: a consistent −x bias.** Unlike the 100k model, whose offsets went both ways, all 6 offsets here are in the same direction. In the wrist view the pink cup is always visible behind and to the right of the blue cup before release. That is a systematic bias, not noise.

## Recommendations

1. **Data gap:** `cup-basic-v3-200` already fills this corner (14 / 12 / 31 episodes in the three sparse cells). Check the v3-200 rollouts before recording more.
2. **Placement bias:** check whether the v2-200 demonstrations themselves release slightly toward −x of the pink cup's center. If they do, the bias is learned from the data. If not, try a shorter action chunk for the final alignment.
3. **Checkpoint choice:** 90k (84%) vs 60k (83%) vs 100k (75%) on the same 100 episodes. The CI half-width is about ±7 points, so confirm the best checkpoint on a second seed before reporting it as the best.
4. **Re-evaluate** with seed 42 and 100 episodes, so results stay comparable.

## Files

The rollout output is not in git (`outputs/` is ignored). On the HPC it is at `/mnt/bapve/thome/wangyuhao/physical-ai26-course-project/outputs/infer/cup_stacking-e1-act-basicv2_200@90k/cup_stacking_eval_seed42_20261213-221237/`.

- `cup_stacking-e1-act-basicv2_200_90k_failure_classification.csv` (in this folder, in git): category, evidence, start conditions, the same episode's 100k outcome, and video note for every failure
- `rollout.jsonl`, `episodes.csv`, `summary.json`: rollout log and metrics
- `fail/epXXX/video.mp4`: failure videos
