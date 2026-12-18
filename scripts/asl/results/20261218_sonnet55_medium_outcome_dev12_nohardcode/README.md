# ASL run 2026-12-18: 12 dev scenes, no hard-coded placement targets

Second ASL run on HCIS-CupPyramid-SingleArm-v0 through the `scripts/asl` adapter
(Isaac Sim 5.1, commit 5b6fe51). Everything is the same as
`../20261217_sonnet55_medium_outcome` (Sonnet 5.5 medium, outcome-only feedback
`form: []`, 7 iterations, test at k0, k3, k6, no privileged state), except:

1. Dev (train) scenes are ids 0-11 instead of 0-7 (ids 8-11 are new). The test
   scenes are the same ids 1000-1032.
2. The agent's task text is `scripts/asl/tasks/pyramid6_no_hardcoded.md`: TASK.md
   plus a rule that middle-row and top placement targets must be computed in each
   episode from where the cameras show the cups below to be, not hard-coded.

The harness ran 3 RTX 3090 on cp18 with one simulator per GPU, which does not affect results.
It also recorded a final-state diagnosis for each episode (spacing, collinearity, tilt, release).
The agent never sees this diagnosis.

| k | train (12 dev) | test (33) | agent USD |
|---|---|---|---|
| 0 | 7 | 26 | 0.54 |
| 1 | 7 | | 0.35 |
| 2 | 10 | | 0.37 |
| 3 | 11 | 25 | 0.18 |
| 4 | 9 (only error text changed) | | 0.09 |
| 5 | 11 | | 0.24 |
| 6 | 12 | 23 | 0.15 |

Delivered: `policy/` = k6 (best train). Total agent cost $1.92, wall time 3 h 29 min.

Compared with run 1 (test 10 / 28 / 30), k0 starts much higher (26 vs 10), but test
does not improve with train: 26 → 25 → 23 while train goes 7 → 11 → 12.

The policy follows the rule:
- Middle and top targets are midpoints of cups re-measured after placement.
- Bottom side cups go 8.3 cm either side of the measured centre cup.
- The only fixed coordinates are the task's bottom-row spots, plus scan and parking positions.

k6 test failures (10), from the harness diagnosis:
- 1002, 1007, 1008: the descent to grasp height stalled about 3 cm short.
  The policy treats this as a failed grasp and aborts, leaving 3-4 slots.
- 1004, 1009, 1011, 1022, 1025: all six cups placed, none tipped, but only 5 slots count.
  The policy's own camera check reports the cups near their targets.
- 1021, 1029: all six slots filled, but the right bottom gap is 9.58 / 9.51 cm (max 9.5).
  The camera measurement underestimates this gap by about 1 cm,
  so the agent cannot see it (dev 11 at k3: measured 8.27 cm, true 9.60 cm).

## Re-scored with the relaxed spacing rule (2026-12-18)

After this run the bottom spacing maximum was relaxed from 9.5 cm to 13.1 cm (`geometry.SPACING_MAX`,
the gap the upper cup can no longer sit across). Re-scoring each episode's recorded final state
(six slots filled, released, row straight, spacing within 7.2-13.1 cm):
- train: 9, 9, 10, 12, 9, 11, 12;
- test: k0 26, k3 27, k6 25.

The agent ran under the old rule, so these numbers are not what a run under the new rule would give.
