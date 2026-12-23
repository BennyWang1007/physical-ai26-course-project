# ASL run 2026-12-19: run 1's k0 as the seed, camera-measured upper targets

Third ASL run on HCIS-CupPyramid-SingleArm-v0 through the `scripts/asl` adapter (Isaac Sim 5.1,
commit d7f27f3). It repeats run 2 (`../20261218_sonnet55_medium_outcome_dev12_nohardcode`): Sonnet 5.5 medium,
outcome-only feedback `form: []`, 12 dev scenes (ids 0-11), 7 iterations, test at k0, k3 and k6, no
privileged state. Only these things changed:

1. **k0 is run 1's k0.** It is copied from `../20261217_sonnet55_medium_outcome` iteration k000
   (`run_asl_cup.py --seed-k0`), not written by the agent. It is checked, trained and tested like any iterate.
   The agent is first called at k1, in a new session with the improve prompt.
   So unlike runs 1 and 2, the session that edits the policy did not write k0.
2. **Task text** is `scripts/asl/tasks/pyramid6_measured_targets.md`. Run 2's rule section is replaced by
   the user's sentence: "The middle row and the top cup, must be computed from where the cameras show the
   cups below it to be, after they have been placed."
3. **Test set** is 50 scenes (ids 1000-1049) from the start. Run 2 tested 33 and was extended to 50 afterwards.
   The bottom spacing rule is the relaxed one (7.2-13.1 cm) throughout.

Run conditions:
- Slurm job 832340 on cp18, 3 RTX 3090, one simulator per GPU, as in run 2 (`job.sh`).
- A 2-GPU copy (job 832410) was queued at the same time to take whichever started first. It was cancelled.
- Wall time 3 h 11 min (01:52-05:04), agent cost $1.00.

| k | train (12 dev) | test (50) | agent USD (cumulative) |
|---|---|---|---|
| 0 | 4 | 9 | 0 (seed) |
| 1 | 7 | | 0.47 |
| 2 | 10 | | 0.61 |
| 3 | **11** | **38** | 0.71 |
| 4 | 8 | | 0.79 |
| 5 | 9 | | 0.90 |
| 6 | 8 | 39 | 1.00 |

Delivered: `policy/` = k3 (best train, 11/12), test 38/50.
The run used all 7 iterations: no early stop, because dev never reached 12/12.

## Comparison (50 test scenes, relaxed spacing rule)

| run | k0 | k3 | k6 | delivered |
|---|---|---|---|---|
| 1 (8 dev, agent-written k0) | 14 | 41 | 45 | k6: 45 |
| 2 (12 dev, no hard-coded targets) | 42 | 41 | 38 | k6: 38 |
| 3 (12 dev, run 1's k0, measured targets) | 9 | 38 | 39 | k3: 38 |

- The same k0 code scored 9/50 here and 14/50 in run 1 (Fisher p = 0.34): simulator noise.
- Run 3 delivered 38 and run 1 delivered 45: Fisher p = 0.11, not significant at n = 50.
- Run 3 matches run 2's delivered 38.

## What the agent changed

- **k1:** removed k0's main failure. k0 aborted with "bottom row incomplete" in 8 of 12 dev episodes and
  41 of 50 test episodes, with nothing tipped.
  - The agent guessed the cause: middle cups hide the bottom cups' bases from the wrist camera.
  - It now measures each level once, while that level is still fully visible, and builds all three levels
    in one script.
- **k2:** faster moves, a lower give-up threshold for steps, and the middle cups are re-measured before the top cup.
- **k3:** to find loose cups, the front camera now removes points near known pyramid cups.
  Wrist-depth search is the fallback.
- **k4-k6:** dev dropped to 8, 9 and 8. The edits were:
  - k4: a larger search area;
  - k5: a wrist search from five hover points;
  - k6: remember failed pick spots.

  None of them helped on dev, and k6's test (39) matches k3's (38).

The delivered k3 follows the rule:
- Middle targets are midpoints of the bottom cups, measured by the wrist camera once the bottom row is done.
- The top target is the midpoint of the two middle cups, re-measured before the top cup is placed.
- The only fixed coordinates are the bottom-row spots: pyramid centre (9.00, 6.40) and ±8.6 cm.

## Test failures

k3 (12):
- 1004, 1006, 1010, 1027, 1028: "no loose cups found" while building the middle or top. 5 slots, none tipped.
- 1012, 1036, 1039, 1041: the policy ended without an error, but only 4-5 slots count.
- 1001, 1021 (a cup tipped, 96°) and 1020: out of steps.

k6 (11):
- 1000, 1001, 1007, 1010, 1015, 1016, 1020, 1039: out of steps. 1007 and 1016 had a cup tipped.
- 1023, 1041, 1048: the policy ended without an error, 5 slots.
