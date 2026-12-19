# Extra test scenes 1033-1049 (2026-12-18)

The test set grows from 33 scenes (ids 1000-1032) to 50 (ids 1000-1049). The six frozen, evaluated
policies were each run on the 17 new scenes:
- run 1 (`../20261217_sonnet55_medium_outcome`): k0, k3, k6;
- run 2 (`../20261218_sonnet55_medium_outcome_dev12_nohardcode`): k0, k3, k6.

The policy for each is `iterations/kXXX/eval_policy` of that run. The new scenes are scored with
the relaxed spacing rule (13.1 cm, commit a1c9fc2). Every run used cp18 with one simulator per GPU:
- `a.sh`, job 832276: run 1 k6, k3, k0 and run 2 k0;
- `d.sh`, job 832285: run 2 k6 and k3.

A first try on cp16 hung at the first front-camera capture and was cancelled.

| policy | 33 old (re-scored) | 17 new | 50 |
|---|---|---|---|
| run 1 k0 | 10 | 4 | 14 |
| run 1 k3 | 28 | 13 | 41 |
| run 1 k6 (delivered) | 31 | 14 | 45 |
| run 2 k0 | 26 | 16 | 42 |
| run 2 k3 | 27 | 14 | 41 |
| run 2 k6 (delivered) | 25 | 13 | 38 |

Run 1's 33 old scenes have no final-state diagnostics. Only 1015 is re-scored for them.
Test 1023 at k3 (bottom gap 9.53 cm measured from wrist depth) keeps its failure.

95% intervals at n = 50 are about ±8 to ±12 points. The two delivered k6 differ by 45 vs 38
(Fisher p ≈ 0.11), and run 2's k0, k3 and k6 (42, 41, 38) do not differ.
