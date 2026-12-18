# ASL run 2026-12-17: Sonnet 5.5 (medium), outcome-only feedback

ASL (graph-robots/agentic-self-learning) on HCIS-CupPyramid-SingleArm-v0 through the
`scripts/asl` adapter (Isaac Sim 5.1). The policy sees no simulator state: joints,
gripper, TCP pose, front and wrist RGB-D with calibration, SAM3 and deprojection only.

- Scenes: dev (train) episode ids 0-7, test (held-out) ids 1000-1032.
- Loop: 7 iterations (k0 + 6 edits), test at k0, k3, k6; feedback `form: []`.
- Delivered: `policy/` = k6 (best train, ties to the latest).

| k | train (8 dev) | test (33) | agent USD |
|---|---|---|---|
| 0 | 1 | 10 | 0.71 |
| 1 | 4 | | 0.35 |
| 2 | 2 | | 0.20 |
| 3 | 8 | 28 | 0.21 |
| 4 | 7 (same code as k3) | | 0.33 |
| 5 | 6 (same code as k3) | | 0.08 |
| 6 | 8 | 30 | 0.16 |

Total agent cost $2.04, wall time 5 h 45 min on 2 RTX 3090 (cp18).
k3, k4 and k5 ran identical code on the same seeds and scored 8, 7 and 6 of 8:
the simulation is not bit-reproducible, so a 1-2 episode difference is noise.

## Re-scored with the relaxed spacing rule (2026-12-18)

The bottom spacing maximum is now 13.1 cm instead of 9.5 cm (`geometry.SPACING_MAX`). This run recorded no
final-state diagnostics. Only test 1015 at k6 can be re-scored: its bottom spacing was 9.66 cm from wrist
depth, so it now passes and k6 test becomes 31/33. The other six-slot failures keep their verdicts because
their cause is unknown: test 1023 at k3, dev 4 at k4 and dev 2 at k5.
