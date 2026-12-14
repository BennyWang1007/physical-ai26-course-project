# Seed Check: Cup Stacking, ACT v2-200 @ 60k vs 90k (Benny)

**Model:** `cup_stacking-e1-act-basicv2_200` @ 60k and @ 90k (ACT, trained by Benny on `luluboy/cup-basic-v2-200`)
**Evaluation:** `eval/cup_stacking_eval.py`, 100 episodes per run, seeds 42 and 0, `scripts/infer.py` on cp18
**Date:** 2026-12-14

## Why

90k scored 84% on seed 42, the best single result so far, but 60k scored 83% on the same episodes. With 100 episodes the 95% CI is about ±7 points. We re-ran both checkpoints on a second seed (seed 0, a different set of 100 start conditions) before choosing one.

## Result

| | seed 42 | seed 0 | both seeds (200 eps) |
|---|---|---|---|
| **60k** | 83% [0.745, 0.891] | 81% [0.722, 0.875] | **82%** [0.761, 0.867] |
| **90k** | 84% [0.756, 0.899] | 68% [0.583, 0.763] | **76%** [0.696, 0.814] |

**60k is stable across seeds. 90k is not:** its 84% on seed 42 was a favourable draw.

## Where the difference comes from

Failures are split by one signal from `trajectory.npz`: whether the blue cup was ever lifted more than 5 cm. "Not lifted" corresponds to the grasp failures of the earlier sheets. "Lifted" failures were mostly placement offsets on seed 42. The seed 0 failures were not classified into the five categories and the videos were not reviewed.

| | 60k s42 | 60k s0 | 90k s42 | 90k s0 |
|---|---|---|---|---|
| Failure: not lifted (grasp) | 6 | 14 | 10 | **26** |
| Failure: lifted | 11 | 5 | 6 | 6 |

Results by blue cup start cell. Sparse cells are those with ≤ 3 training episodes, using the same 4×4 grid as before:

| | 60k | 90k |
|---|---|---|
| Sparse cells (42 eps over both seeds) | 24/42 (57%) | **13/42 (31%)** |
| Other cells (158 eps) | 140/158 (89%) | 139/158 (88%) |

- **The two checkpoints differ almost only in the sparse cells.** Elsewhere they are equal (89% vs 88%).
- From 60k to 90k, the extra training appears to fit the well-covered starts more tightly and to lose the sparse corner. This is a likely explanation, not a tested one.
- Even 60k is only 57% in the sparse cells. Missing training data in that corner is still the main obstacle to 90%.

## Recommendations

1. **Report 60k (82% over 200 episodes) as the v2-200 ACT result,** not 90k seed 42's 84%.
2. For future checkpoint choices, evaluate on two seeds (42 and 0). One seed cannot separate checkpoints that are a few points apart.
3. The data gap remains the priority. See the note on v3-200 below.

## Note: v3-200 @ 60k (dfhuang, preliminary)

`cup_stacking-entry-act-cup-basic-v3-200` @ 60k, seed 42: **3% (3/100)**.

- 96 failures never lift the blue cup. The gripper closes next to it at about 4.5 s and pushes it aside, then keeps re-grasping (checked on the ep000 video). 1 failure knocks the blue cup over.
- The 3 successes take 17–19 s.
- Failures occur at every start position, so this is not a coverage effect. Check the v3 training run (loss, normalisation stats, data format) and later checkpoints before drawing conclusions about v3.

## Files

The rollout outputs are not in git (`outputs/` is ignored). On the HPC:
- 60k seed 42: `/mnt/bapve/thome/wangyuhao/physical-ai26-course-project/outputs/infer/cup_stacking-e1-act-basicv2_200@60k/cup_stacking_eval_seed42_20261213-184625/`
- 60k seed 0: `/mnt/bapve/thome/srgu/physical-ai26-course-project/outputs/infer/cup_stacking-e1-act-basicv2_200@60k/cup_stacking_eval_seed0_20261214-010336/`
- 90k seed 42: `/mnt/bapve/thome/wangyuhao/physical-ai26-course-project/outputs/infer/cup_stacking-e1-act-basicv2_200@90k/cup_stacking_eval_seed42_20261213-221237/`
- 90k seed 0: `/mnt/bapve/thome/srgu/physical-ai26-course-project/outputs/infer/cup_stacking-e1-act-basicv2_200@90k/cup_stacking_eval_seed0_20261214-000458/`
- v3-200 60k seed 42: `/mnt/bapve/thome/dfhuang/physical-ai26-course-project/outputs/infer/cup_stacking-entry-act-cup-basic-v3-200@60k/cup_stacking_eval_seed42_20261214-045004/`

`cup_stacking-e1-act-basicv2_200_60k_90k_seed_check.csv` (in this folder): one row per seed and episode. It gives the blue cup start, the number of training episodes in its cell, and the 60k and 90k result (`success` / `fail_not_lifted` / `fail_lifted`). Within a seed, the two checkpoints had identical start conditions.
