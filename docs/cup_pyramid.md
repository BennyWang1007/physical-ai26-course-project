# Advanced Level: Cup Pyramid

Cups start scattered on the kitchen counter. The robot stacks them, mouth
down, into a speed-stacking pyramid: six cups into a 3-2-1 pyramid, or (the
smaller rung of the scope ladder) three cups into a 2-1 pyramid.
Demonstrations are collected with a **code policy**: a short program over a
small primitive API, in the style of Code as Policies, with no language
model at run time. Collection mode is **Uniform**: every episode starts from
a fresh uniform scatter and the policy builds the whole pyramid.

| Item | Six cups | Three cups |
|---|---|---|
| Task id (recording) | `HCIS-CupPyramid-SingleArm-v0`; `HCIS-CupPyramid-LightGap-SingleArm-v0` (light from the seven grid cells Base 100 left empty, section 2.3); `HCIS-CupPyramid-Sequence-SingleArm-v0` (fixed colour order, section 3.2); `HCIS-CupPyramid-LastCup-SingleArm-v0` (curriculum: slots 1–5 already built, section 2.3) | `HCIS-CupPyramid3-SingleArm-v0` |
| Cups | red, orange, yellow, green, blue, purple | red, green, blue |
| Episode length | 130 s (the code policy needs about 75 s) | 70 s |
| Eval files | `eval/cup_pyramid_eval.py`, `eval/cup_pyramid_ooc_eval.py`, `eval/cup_pyramid_perturbed_eval.py`, `eval/cup_pyramid_lastcup_eval.py` | `eval/cup_pyramid3_eval.py` |
| Simulator | Isaac Sim 5.1 / Isaac Lab 2, the course baseline (`.venv-sim` or the container) | same |
| Data collection | `CupPyramidCodePolicy` through `scripts/datagen/generate.py` | same class |

## 1. Files

| File | Content |
|---|---|
| [`tasks/cup_pyramid/geometry.py`](../packages/simulator/src/simulator/tasks/cup_pyramid/geometry.py) | Cup constants, slot layouts, start regions, success tolerances (with their derivation), the per-slot check `slots_filled` / `pyramid_ok`, the start-state samplers, the light grid (`LIGHT_GRID_*`, `LIGHT_GAP_CELLS`, `sample_light_from_cells`). No Isaac Lab import |
| [`tasks/cup_pyramid/mdp.py`](../packages/simulator/src/simulator/tasks/cup_pyramid/mdp.py) | Isaac Lab terms: cup state, success term `pyramid_settled`, one-off check `pyramid_built`, reset events (cups, and the light-cell event `randomize_light_cells`) |
| [`tasks/cup_pyramid/cup_pyramid_env_cfg.py`](../packages/simulator/src/simulator/tasks/cup_pyramid/cup_pyramid_env_cfg.py) | Scenes and env configurations `CupPyramidEnvCfg` (six cups), `CupPyramidLightGapEnvCfg` (six cups, light-gap cells), `CupPyramidSequenceEnvCfg` (six cups, fixed colour order), `CupPyramidLastCupEnvCfg` (last cup only) and `CupPyramid3EnvCfg` (three cups), dataset-column hooks |
| [`tasks/cup_pyramid/__init__.py`](../packages/simulator/src/simulator/tasks/cup_pyramid/__init__.py) | `gym.register` of the three task ids |
| [`datagen/state_machine/cup_pyramid.py`](../packages/simulator/src/simulator/datagen/state_machine/cup_pyramid.py) | The code policy `CupPyramidCodePolicy` (both layouts) |
| [`assets/objects/speed_cups/`](../packages/simulator/assets/objects/speed_cups/) | The six cups (`cup_<colour>.usda`) |
| [`scripts/assets/make_speed_cups.py`](../scripts/assets/make_speed_cups.py) | Generates the cups from scratch with `pxr`, reading the constants from `geometry.py` |
| [`eval/cup_pyramid*_eval.py`](../eval/) | The five evaluation tasks (section 6) |
| [`scripts/datagen/slice_last_cup.py`](../scripts/datagen/slice_last_cup.py) | Cuts the last-cup segment out of a six-cup dataset (section 4.1) |
| [`tests/test_cup_pyramid_geometry.py`](../tests/test_cup_pyramid_geometry.py) | Unit tests of `geometry.py` (run by `make test`) |
| [`specs/cup_pyramid/`](../specs/cup_pyramid/) | Specs for the three verification axes (values `TODO`, as shipped for the other tasks) |

The tasks are registered through `simulator/tasks/__init__.py`, and the code
policy in `TASK_REGISTRY` of `scripts/datagen/generate.py`. The LeRobot
recorder gained a generic opt-in hook for extra columns (section 5). No Entry
Level file, the template, or `dependencies/IsaacLab/` is changed.

## 2. Task

### 2.1 Objects

The six cups are authored from scratch by `make_speed_cups.py`; no Entry
Level asset is reused.

- Tapered cup: height 9.5 cm, mouth Ø 7.5 cm, base Ø 5.6 cm, mass 60 g.
- Visual mesh: hollow cup with a 2 mm wall.
- Collider: the closed outer frustum as a convex hull. Stacked cups rest on
  each other and never nest, which is what a pyramid needs.
- The root prim is the centre of the mouth, so a cup at pyramid level `k`
  has its root at `0.875 + k · 0.095` m (counter top z = 0.875).

The constants live in `geometry.py`. To regenerate the cups:

```bash
uv run --no-project --with usd-core python scripts/assets/make_speed_cups.py packages/simulator/assets/objects/speed_cups
```

This needs only the `usd-core` package (no Isaac Sim; the script loads
`geometry.py` as a single file) and reproduces the shipped `.usda` files
byte for byte.

### 2.2 Slots

Slot numbers are the **build order** of the code policy. The bottom row runs
along x, centred on (cx, cy) = (9.00, 6.40) env-local; s = 0.079 m (7.5 cm
mouth + 4 mm gap):

```text
six cups                         three cups
          6          level 2
      4       5      level 1         3        level 1
  1       3       2  level 0      1     2     level 0
 -x ------------> +x             -x ---> +x
```

| Slot | Position | Nominal xy | Level | Rests on |
|---|---|---|---|---|
| 1 | bottom left | (cx − s, cy) | 0 | counter (anchored) |
| 2 | bottom right | (cx + s, cy) | 0 | counter (anchored) |
| 3 | bottom centre | (cx, cy) | 0 | counter (anchored) |
| 4 | middle left | (cx − s/2, cy) | 1 | slots 1 and 3 |
| 5 | middle right | (cx + s/2, cy) | 1 | slots 3 and 2 |
| 6 | top | (cx, cy) | 2 | slots 4 and 5 |

Three cups: slot 1 (cx − s/2, cy, level 0), slot 2 (cx + s/2, cy, level 0),
slot 3 on top of both (cx, cy, level 1).

A figure that numbers the six positions by reading order (bottom row left to
right, then the middle row, then the top) maps to the slots as
1 → 1, 2 → 3, 3 → 2, 4 → 4, 5 → 5, 6 → 6: only the bottom centre and bottom
right swap, because the policy places both ends before the centre (the centre
cup then goes exactly between where the ends landed).

### 2.3 Reset

`reset_cups_scatter` (`mdp.py`) places every cup mouth down with a **fixed
rotation** (identity quaternion (w, x, y, z) = (1, 0, 0, 0), no yaw) at
z = 0.877 (2 mm above the counter). Only the xy positions are random:

- cup centres are sampled one after the other, **uniformly over the union of
  three rectangles** (a rectangle is chosen with probability proportional to
  its area, then a uniform point in it);
- a sample closer than **9 cm** to an earlier cup is rejected (200 tries per
  cup, then the layout restarts; after 20 restarts a deterministic layout,
  evenly spaced along the back rectangle, is used);
- the rectangles form a U around the pyramid site, so no cup starts on or
  next to a slot.

| Region (cup centres, env-local, m) | Back | Left | Right |
|---|---|---|---|
| Training (in coverage) | x 8.685–9.315, y 6.585–6.615 | x 8.685–8.715, y 6.305–6.585 | x 9.285–9.315, y 6.305–6.585 |
| Out of coverage (eval only) | x 8.655–9.345, y 6.570–6.630 | x 8.655–8.745, y 6.270–6.570 | x 9.255–9.345, y 6.270–6.570 |

The regions are parameters of the reset event (`scatter_regions` of the env
cfg), so eval files override them. The out-of-coverage region contains the
training region, which covers 37 % of it.

The light (`rect_light`) is fixed for an episode and drawn at every reset.

- `HCIS-CupPyramid-SingleArm-v0` draws it as in Cup Stacking: intensity
  4500–5500, colour temperature 5300–5900 K (`light_intensity_range`,
  `light_color_temperature_range`). Base 100 was recorded with it.
- The proposal (A5) splits the light range 2500–8000 × 3000–6500 K into a
  3 × 3 grid of equal cells (`geometry.light_grid_cells`; rows 2500–4333,
  4333–6167, 6167–8000; columns 3000–4167, 4167–5333, 5333–6500 K). Base
  100 falls only in cells (1, 1) and (1, 2) (middle intensity row, upper
  two temperature columns).
- `HCIS-CupPyramid-LightGap-SingleArm-v0` (`CupPyramidLightGapEnvCfg`)
  sets `light_cells = geometry.LIGHT_GAP_CELLS`, the other seven cells. At
  each reset `mdp.randomize_light_cells` picks one of them uniformly, then a
  uniform point inside it, from a private `random.Random` seeded with
  `--seed` and the light's name. Everything else is the recording setup of
  Base 100. Episodes 101–200 of Base 200 were recorded with it, so Base 200
  covers all nine cells.

**Last-cup start (curriculum).** `HCIS-CupPyramid-LastCup-SingleArm-v0`
(`CupPyramidLastCupEnvCfg`) starts with slots 1–5 already built:
`mdp.reset_cups_prebuilt` / `geometry.sample_prebuilt_start` put the red,
orange, yellow, green and blue cup on slots 1–5, 2 mm above their resting
height.

- Offsets: the bottom ends move outward by U[0, 4 mm] and across by ±4 mm;
  slot 3 stands on their midpoint ±4 mm; each upper cup stands on the
  midpoint of its supports ±2 mm across the row.
- The purple cup is scattered over the training region, and the arm starts
  at its home pose. The policy only puts the purple cup on top (about 14 s;
  episode length 30 s).
- The task text is "put the purple cup / object on top of the pyramid."
- `factor.slots_filled` starts at 5, and `factor.step_index` stays at 6.

The task text names the cups by
name ("red cup") or by colour ("red object"), each with weight 0.5, in
training as in evaluation.

### 2.4 Episode seeds and reproducibility

Every reset draws from a **private** `torch.Generator` (CPU), one per env and
episode, seeded with

```text
episode_seed = (cfg.seed or 0) * 1_000_003 + reset_count * 101 + env_id + offset     (mod 2**63)
```

where `reset_count` counts that env's resets from 0
(`env._cup_pyramid_reset_count`) and `offset` is the cfg's
`episode_seed_offset`: 0 in the recording tasks, `EVAL_SEED_OFFSET` =
2^62 + 2^31 in the four eval cfgs (section 6). The seed of the running
episode is kept in
`env.cup_pyramid_episode_seed` (CPU LongTensor, one per env) and recorded in
the column `factor.episode_seed`. The code policy draws its wrist yaw jitter
from a generator seeded with the same episode seed. Nothing uses the global
torch / numpy / random state, and the light and text randomizers have their
own RNGs seeded with `cfg.seed`.

So a run with `--seed S` reproduces the same start states and the same wrist
jitter, episode by episode. `generate.py` sets `cfg.seed` from `--seed`
(without `--seed` it uses the current time, so pass one); `scripts/rollout.py`
uses `--seed` (default 42). The reset count restarts at 0 in every process:
when you continue a dataset with `--resume`, use a new `--seed`, or the new
episodes repeat the start states of the first run.

**Keep recording and evaluation seeds apart.** `scripts/rollout.py` runs
every eval file with `--seed 42` unless told otherwise. Without the offset, a
dataset recorded with `generate.py --seed 42` would give in-coverage eval
episode k exactly the start state (and wrist jitter) of training episode k,
and the eval would measure replay rather than generalisation. The eval
offset prevents that for the cup start states: it changes the low 32 bits of
the seed (torch's CPU generator ignores the rest) and puts the
`factor.episode_seed` of eval episodes above 2^62, where recording seeds
never reach. The light and text randomizers are not covered by the offset:
they are seeded from `cfg.seed` alone, so a dataset recorded with the eval
seed would still repeat the eval light and task-text sequence. So **never
record with `--seed 42` or with any seed you later evaluate with**; use, for
example, `--seed 1` for the first run and `--seed 2`, `3`, ... for resumed
runs.

### 2.5 Success check

`terminations.success` is `mdp.pyramid_settled`, a stateful term. Every step
it evaluates `pyramid_built` and keeps, per env, a count of consecutive steps
where it holds; the term is true once the count reaches
`ceil(settle_time / step_dt)` = 60 steps (1.0 s at 60 Hz). The count restarts
at each reset. `pyramid_built` (stateless) is true when `pyramid_ok` holds
and every finger joint is open by at least 3 cm (fully open = 4 cm).

`pyramid_ok` (`geometry.py`) works slot by slot (`slots_filled`). A cup
counts for a slot only if it is

- upright (tilt < 15°),
- slower than 5 cm/s,
- not held (`geometry.held_mask`: some finger joint below 3 cm, the cup's
  axis within 3 cm (xy) of `panda_hand`, and the hand at most 12 cm above the
  cup's closed top),
- on the slot's level: root z within 1.2 cm of `0.875 + level · 0.095`.

Then:

- **Anchored slots (bottom row):** the nearest such cup within 2.5 cm (xy) of
  the slot's nominal position.
- **Upper slots:** both supporting slots filled, and a cup within 1.5 cm of
  the xy midpoint of the two cups that actually fill them.
- Each cup fills at most one slot. The result depends only on where the cups
  are, not on the order they were placed, so a learned policy may build in
  any order. Which colour sits where does not matter.

`pyramid_ok` is true when every slot is filled and

- each bottom pair ((1, 3) and (3, 2); three cups: (1, 2)) is 7.2–13.1 cm
  apart (the maximum only rejects a gap the upper cup cannot sit across;
  with every slot filled it never binds),
- (six cups) the bottom row is straight: d13 + d32 − d12 ≤ 1 cm.

The 12 cm height bound in "held" is a deliberate addition to the plain rule
(fingers closed and hand over the cup). A grasped cup has the hand about
6.3 cm above its top (at most 10.3 cm even for a grasp at the very top). While
the top cup is carried to slot 6, the hand is about 25 cm above the top of the
slot-3 cup straight below it. Without the bound that cup would count as held,
slots 3, 4 and 5 would drop out, and `factor.slots_filled` /
`factor.step_index` would fall from 5 to 2 during the last placement. The
unit tests cover all of these cases. `Tolerances(held_z_max=float("inf"))`
gives the plain rule.

How the tolerances follow from the cup (all of them at least twice the code
policy's 6 mm placement error):

| Tolerance | Value | Why |
|---|---|---|
| spacing, minimum | 2 · R_mouth − 3 mm = 7.2 cm | cups on the counter touch at 7.5 cm; the margin absorbs the 32-gon collider and contact offsets |
| spacing, maximum | 2 · (R_mouth + R_base) = 13.1 cm | the upper cup's rim reaches R_mouth + R_base − d/2 into each support's flat top; wider than this it misses the tops and drops between the supports. Narrower gaps are judged by the upper slots' own checks (height, tilt, xy, settle). The 2.5 cm bottom anchor already caps a filled pair at 12.9 cm. Until 2026-12-18 this was 9.5 cm (≥ 1.8 cm of overlap kept) |
| upper xy | 1.5 cm | at the nominal spacing the rim overlaps each support's top by 2.6 cm; 1.5 cm off still leaves 1.1 cm |
| bottom xy | 2.5 cm | under half the slot pitch (3.95 cm): one cup can never fill two bottom slots |
| z | 1.2 cm | a resting cup is within a few mm; far below half a level (4.75 cm) |
| tilt | 15° | a straddling cup tilts a few degrees; a cup on one support much more |
| settle | 1.0 s, < 5 cm/s, gripper open | the pyramid has to stand on its own |

The pyramid is built at a fixed site. Slot positions, regions and tolerances
are data in `geometry.py`; the unit tests cover them.

## 3. Code policy

`CupPyramidCodePolicy` subclasses the Cup Stacking state machine. It
inherits the same damped-least-squares IK, so the recorded actions are the
8-D joint-position + gripper actions of the rollout contract. It runs one
environment (`--num_envs 1`) and serves both layouts: it reads
`env.cfg.layout_name` and the cups from `env.cfg.tracked_object_names`.

### 3.1 Primitives

| Primitive | What it does |
|---|---|
| `get_cup_poses()` | Cup positions (and tilt) from the simulator |
| `move_to(target, grip)` | Moves the hand in a straight line at a fixed speed until it converges |
| `hold(grip, steps)` | Keeps the hand still |
| `pick(cup)` | Hovers, descends, closes across the cup's closed top, lifts to the travel height |
| `place_at(cup, target)` | Carries the cup above the target, servos it into place, releases, backs off |

### 3.2 Program

1. **Read the start state.** `slots_filled` says which slots are already
   filled (only in the perturbed-start evaluation); those cups stay and the
   program continues from the first unfilled slot.
2. **Fill the slots in slot order.** Targets:
   - bottom ends (slots 1 and 2): their nominal positions;
   - six-cup bottom centre (slot 3): the measured midpoint of the cups in
     slots 1 and 2;
   - upper slots: the measured midpoint of the two supporting cups, one cup
     height up.

   For every slot the policy takes the free cup nearest to the target
   (`geometry.choose_next_cup`), unless the cfg sets `pick_order`.
   - **Fixed colour order.** `HCIS-CupPyramid-Sequence-SingleArm-v0`
     (`CupPyramidSequenceEnvCfg`) sets `pick_order` to red, orange, yellow,
     green, blue, purple: slot k gets the k-th cup of that list. This is
     also the order the task text lists the cups in.
   - **Why.** With the nearest rule, the next cup is often ambiguous from
     the images. In Base 200 the first cup is 18.5–23.6 cm from slot 1, and
     in 110 of the 200 episodes the nearest and second-nearest cup differ
     by less than 2 cm. For a learned policy this is a multimodal target
     (similar images, different cups). ACT's L1 loss and temporal
     ensembling can average it into a hand that hovers between two cups.
     With a fixed order, the colour alone says which cup comes next.
   - **Light.** The Sequence task also draws the light uniformly over the
     whole 2500–8000 × 3000–6500 K grid, the in-coverage evaluation range.
   - **Cost.** The policy travels further: a cup can come from the far
     side of the U. The hand always lifts to at least 1.17 m, and 3.5 cm
     above the highest placed cup, before it travels, so it clears the
     partial pyramid.
3. **Back off** away from the pyramid.
4. **Settle.** The episode ends successfully once `pyramid_built` has held
   for 1.0 s in a row (the success term's rule). If that does not happen
   within 3 s, the episode fails. `success_mask` returns this result.

Each placement prints a line such as
`[code-policy] slot 4: cup_blue -> level 1 at (8.960, 6.400), xy error 0.21 cm ...`.

### 3.3 Placing: why it is closed loop

Three physical effects matter here; keep them when changing the policy.

- **Arm sag.** The arm sags a few millimetres under the held cup, so
  commanded heights are not reached. `place_at` servos the hand, for up to
  six iterations, on the *measured* cup position.
- **Release jump.** When the fingers open, the cup springs back under the
  hand along the finger axis. `predicted_release()` predicts where the cup
  will land from its offset to the hand, and the servo aligns that
  prediction with the target:

  ```text
  landing ≈ cup + (−0.12, −0.90) · (cup − hand)
  ```

  The gain was fitted on 49 releases.
- **No pressing.** The fingers open with the cup's rim 4 mm above its
  support. Pressing the cup into its support makes it jump.

The wrist yaw has two valid solutions, 0 and π, with joint 7 about π apart.
The policy always picks the one that keeps joint 7 nearest 0 (about −0.8).
This keeps all episodes in one wrist mode. A small yaw jitter per episode
(±0.12 rad, from the episode seed) adds variety.

An episode is aborted (and not saved) when:

- a placement misses by more than 1.2 cm (xy) or 1.2 cm (z);
- a cup that is not held tips over;
- the policy runs out of steps before the pyramid is built (7200 steps, at
  most the episode length: 4200 for three cups);
- the finished pyramid does not settle within 3 s.

## 4. Recording the Uniform datasets (Isaac Sim 5.1)

In the Isaac Sim 5.1 shell (`make launch-sim`, or the `.venv-sim` on a node
whose driver runs 5.1):

```bash
# six cups
python scripts/datagen/generate.py \
    --task HCIS-CupPyramid-SingleArm-v0 --num_envs 1 --step_hz 1000 \
    --num_demos 50 --seed 1 \
    --device cuda --enable_cameras --headless \
    --record --use_lerobot_recorder \
    --lerobot_dataset_repo_id ${HF_USER}/cup_pyramid_uniform

# three cups
python scripts/datagen/generate.py \
    --task HCIS-CupPyramid3-SingleArm-v0 --num_envs 1 --step_hz 1000 \
    --num_demos 50 --seed 1 \
    --device cuda --enable_cameras --headless \
    --record --use_lerobot_recorder \
    --lerobot_dataset_repo_id ${HF_USER}/cup_pyramid3_uniform
```

| Argument | Why |
|---|---|
| `--num_envs 1` | Required by the code policy |
| `--step_hz 1000` | Removes the real-time limit, so recording runs as fast as the simulator can step |
| `--num_demos` | Episodes to run, successful or not; only successful ones are saved |
| `--seed` | Makes the run reproducible (section 2.4); always pass one. Never 42 (the `scripts/rollout.py` default) or any other seed used for evaluation |
| `--resume` | Continues an interrupted dataset: existing episodes count toward `--num_demos`. Use a new `--seed` (again not an eval seed) |

To run the policy without recording, leave out the last two lines. Two
environment variables help with debugging:

- `CUP_PYRAMID_DEBUG=<dir>` prints the hand, finger and cup state at every
  grasp and release.
- `CUP_PYRAMID_DEBUG_IMAGES=1`, together with the first, also saves both
  camera images there.

**Frame rate.** Frames are recorded at 60 fps, one per control step, but the
two cameras refresh every 1/30 s (`update_period` of the template, as in the
Entry Level tasks), so consecutive frames share each image.

### 4.1 Recorded Uniform datasets

The datasets are on the Hugging Face Hub (public, LeRobot v3.0) and were
recorded on Isaac Sim 5.1. The policy was the code policy of section 3,
every episode is a success, and the distribution is Uniform (section 2.3).
Pilot 10 and Base 100 were recorded with `HCIS-CupPyramid-SingleArm-v0`.
Base 200 is Base 100 (its episodes 0–99, unchanged) followed by 100
episodes recorded with `HCIS-CupPyramid-LightGap-SingleArm-v0`. Base 200
Sequence is 200 new episodes recorded with
`HCIS-CupPyramid-Sequence-SingleArm-v0` (fixed colour order, section 3.2;
light uniform over the whole grid). LastCup 200 is 200 new episodes
recorded with `HCIS-CupPyramid-LastCup-SingleArm-v0` (section 2.3).

| Dataset | Episodes | Frames | `--seed` | Episode seeds |
|---|---|---|---|---|
| [`LouisChang/cup_pyramid_pilot10`](https://huggingface.co/datasets/LouisChang/cup_pyramid_pilot10) | 10 | 45,047 | 0 | 0 + 101·k |
| [`LouisChang/cup_pyramid_base100`](https://huggingface.co/datasets/LouisChang/cup_pyramid_base100) | 100 | 449,727 | 100, 110, …, 190 (one per 10 episodes) | `seed`·1,000,003 + 101·k |
| [`LouisChang/cup_pyramid_base200`](https://huggingface.co/datasets/LouisChang/cup_pyramid_base200) | 200 | 900,300 | Base 100, then 200, 210, …, 290 (one per 10 episodes) | `seed`·1,000,003 + 101·k |
| [`LouisChang/cup_pyramid_base200_sequence`](https://huggingface.co/datasets/LouisChang/cup_pyramid_base200_sequence) | 200 | 895,461 | 300, 310, …, 490 (one per 10 episodes; +1 on a retry run) | `seed`·1,000,003 + 101·k |
| [`LouisChang/cup_pyramid_lastcup200_sliced`](https://huggingface.co/datasets/LouisChang/cup_pyramid_lastcup200_sliced) | 200 | 182,760 | cut from Base 200 Sequence | as Base 200 Sequence |
| [`LouisChang/cup_pyramid_lastcup200`](https://huggingface.co/datasets/LouisChang/cup_pyramid_lastcup200) | 200 | 180,325 | 500, 510, …, 690 (one per 10 episodes; +1 on a retry run) | `seed`·1,000,003 + 101·k |

- **How it was recorded.**
  - Base 100 was recorded as ten 10-episode parts on 4 GPUs in parallel,
    with seed 100 + 10·c for part c.
  - Base 200's new episodes were recorded the same way as parts c = 10–19
    (seeds 200–290) on 2 GPUs. They were merged after Base 100.
  - The parts were merged in part order with
    `lerobot.datasets.aggregate.aggregate_datasets`.
  - The merged dataset was uploaded after every finished part.
- **Light coverage of Base 200.** Episodes per cell of the 3 × 3 light grid
  (section 2.3; rows are intensity, columns colour temperature):

  | Intensity \ temperature | 3000–4167 K | 4167–5333 K | 5333–6500 K |
  |---|---|---|---|
  | 2500–4333 | 13 | 13 | 17 |
  | 4333–6167 | 15 | 9 | 91 |
  | 6167–8000 | 14 | 13 | 15 |

  - The 9 and 91 in the middle row are Base 100.
  - Episodes 100–199 all lie in the other seven cells: intensity
    2585–7999, 3032–6464 K.
  - Every cell has at least 9 episodes.
- **Base 200 Sequence.**
  - Recorded as twenty 10-episode parts (seed 300 + 10·c for part c) on 6
    GPUs.
  - Every episode ends with slots 1–6 holding the red, orange, yellow,
    green, blue and purple cup (checked on the last frame of all 200).
  - 4,159–4,730 frames per episode (median 4,485).
  - Light 2556–7996, 3003–6485 K; 18–28 episodes in each of the nine grid
    cells.
  - 3 of 203 attempts failed, all the same way: the green cup tipped over
    after it had been placed on slot 4. Failed episodes are not saved; the
    next run of the part continued with `--seed` + 1.
  - 3 runs crashed at start-up because parallel jobs collided on the lock of
    Isaac Lab's HDF5 recorder file. They were retried the same way, so some
    parts also used `--seed` + 1.
  - No episode seed repeats, and none is shared with Base 200.
- **LastCup 200 Sliced.**
  - Made with `scripts/datagen/slice_last_cup.py` from Base 200 Sequence.
    No new simulation: every episode was cut from the frame where
    `factor.slots_filled` first reaches 5 to its end. That is 806–1049
    frames (median 910, about 15 s), starting at frame 3288–3783.
  - Every column is copied unchanged and checked frame by frame. The
    videos were decoded and re-encoded (mean absolute pixel difference
    about 1.3 of 255). The task text is the LastCup text in the episode's
    form (93 "cup", 107 "object").
  - **Start state.** The arm starts above the pyramid, right after
    releasing the fifth cup, and the first five cups stand where the code
    policy placed them. `HCIS-CupPyramid-LastCup-SingleArm-v0` and its eval
    instead start at the home pose with pre-built cups. The recorded
    LastCup dataset matches that eval.
  - In 8 episodes, `factor.slots_filled` drops to 4 for 6–15 frames while
    the purple cup is placed: a lower cup wobbles.
- **LastCup 200.**
  - Recorded as twenty 10-episode parts (seed 500 + 10·c for part c) on
    one GPU of cp16. Five parts started on cp18 recorded nothing because
    of an NFS stall there; they were cancelled and run again on cp16.
  - Same colour order as Base 200 Sequence: slots 1–5 hold red, orange,
    yellow, green and blue from the start, and every episode ends with
    the purple cup on slot 6 (checked on the last frame of all 200).
  - 805–1,029 frames per episode (median 902, about 15 s); the arm starts
    at its home pose.
  - Light 2501–7985, 3024–6497 K; 17–30 episodes in each of the nine grid
    cells. Task text: 94 "cup", 106 "object".
  - `factor.slots_filled` starts at 5 in 191 episodes. In the other 9 it
    reads 2–4 for the first 6–15 frames while the pre-built upper cups
    settle from their 2 mm drop. The five pre-built cups move at most
    2.7 mm over a whole episode.
  - 1 of 201 attempts failed: a pre-built green cup tipped over before the
    policy moved. It was not saved; the next run of the part continued
    with `--seed` + 1 (part 11).
  - No episode seed repeats, and none is shared with Base 200 Sequence.
- **Seeds.**
  - No episode seed repeats within or across the recorded datasets (LastCup
    200 Sliced reuses the episodes, and so the seeds, of Base 200 Sequence).
  - No recording seed is 42, and none uses `EVAL_SEED_OFFSET`.
- **Outcomes.**
  - Every episode ends with all 6 slots filled, after 4,294–4,725 frames
    (about 72–79 s).
  - The code policy made no failed attempt in all 210 episodes.
- **Label fix.** Pilot 10 and Base 100 were recorded before the debounce
  fix of section 5; the 100 new episodes of Base 200 were recorded after it
  and start at (1, 0) without correction. In 99 of the 110 earlier
  episodes, every episode after the first of a recording run, frames 0–4 of `factor.step_index` / `factor.slots_filled`
  still held the previous episode's final values (6, 6). These were
  corrected after recording to frame 5's values (1, 0), together with the
  per-episode and global stats of the two columns.
  - The correction is exact. The debounce switched to (1, 0) at frame 5,
    which it does only after the raw count held 0 for six updates, so
    frames 0–5 had a raw count of 0.
  - No other column changed.
- **Recording on a cluster with NFS home directories.** Point
  `HF_LEROBOT_HOME` at node-local disk while recording and copy the dataset
  afterwards. LeRobot writes one PNG per camera frame before encoding, and
  on NFS the simulator mostly waits on I/O.

## 5. Dataset columns

Besides the standard columns and the verification columns of every task
(`object_position.<cup>`, `lighting.rect_light`, `object_color.<cup>`, the
per-episode task text), the cup pyramid cfgs add these columns through the
recorder's opt-in hooks `extra_factor_features()` / `extra_factor_frame()`.
None of them starts with `observation.` or `action`, so policies ignore them.

| Column | dtype, shape | Value |
|---|---|---|
| `factor.step_index` | float32 (1,), `["step"]` | `min(slots filled + 1, num_task_steps)`: the slot being worked on (1–6, or 1–3) |
| `factor.slots_filled` | float32 (1,), `["slots"]` | slots filled (`slots_filled`, any order), debounced: a new count is taken after it has held for 6 steps (0.1 s) |
| `factor.episode_seed` | int64 (1,), `["seed"]` | the episode seed (section 2.4) |
| `object_orientation.<cup>` | float32 (4,), `["w","x","y","z"]` | world orientation of every cup |

`factor.episode_seed` is int64 so seeds above 2^53 stay exact. LeRobot 0.4.4
with numpy 1.26 in `.venv-sim` writes and reads it (checked with a save /
load round trip). The env cfg also offers `task_progress(env)` (slots filled
per env, debounced) and `episode_seed(env, env_id)`.

The debounce (`progress_hold_steps = 6`) exists because the raw count
flickers for a frame or two while a cup lands or another cup touches it (its
speed briefly exceeds `max_speed`). Without it, a recorded 3-cup episode on
Isaac Sim 5.1 showed `step_index` going 2 → 3 → 2 → 3 within three frames.
The logic is the pure function `geometry.debounce_progress` (unit-tested).
A new episode takes the count as is from its first frame, so a perturbed
start begins at 3 slots. The new episode is recognised by the per-env reset
count (`env._cup_pyramid_reset_count`), not by the episode step: the LeRobot
recorder skips the first five steps of every episode, so the first frame
comes at step 6.

The debounce keeps a dip when a placed cup really moves: if it moves faster
than `max_speed` for at least 6 steps, for example when the next cup bumps
it, the count drops and then comes back. Base 100 has 8 such dips (6–26
frames each).

Note: a held cup never counts, so `factor.slots_filled` does not count the
cup being placed until the fingers open.

## 6. Evaluation files

Each file calls `configure_seed(42)`, defines its own cfg class and
registers one `TASK_ID` for `scripts/rollout.py --task=<file>`.

| File | Task id | Start | Light | Episode |
|---|---|---|---|---|
| `eval/cup_pyramid_eval.py` | `HCIS-CupPyramid-Eval-InCov-v0` | training region | 2500–8000, 3000–6500 K (the whole grid that Base 200 covers) | 130 s |
| `eval/cup_pyramid_ooc_eval.py` | `HCIS-CupPyramid-Eval-OutCov-v0` | out-of-coverage region | 1500–10000, 2500–7500 K (wider than the grid on both axes) | 130 s |
| `eval/cup_pyramid_perturbed_eval.py` | `HCIS-CupPyramid-Eval-Perturbed-v0` | three random cups already on slots 1–3, the rest over the training region | 2500–8000, 3000–6500 K | 130 s |
| `eval/cup_pyramid_lastcup_eval.py` | `HCIS-CupPyramid-Eval-LastCup-v0` | slots 1–5 already built, purple cup over the training region | 2500–8000, 3000–6500 K | 30 s |
| `eval/cup_pyramid3_eval.py` | `HCIS-CupPyramid3-Eval-InCov-v0` | training region, three cups | 4500–5500, 5300–5900 K (no three-cup light-gap data was recorded) | 70 s |

All use the text weights 0.5 / 0.5 and the success term of section 2.5, and
set `episode_seed_offset = EVAL_SEED_OFFSET`, so their start states differ
from the recorded ones even for the same `--seed` (section 2.4).

Perturbed start: slots 1 and 2 are moved outward along the row by
U[0, 6 mm] (never inward: neighbouring bottom cups are only 4 mm apart) and
across it by U[−6, 6] mm; the slot 3 cup stands on the midpoint of the two
plus its own U[−6, 6] mm across the row. The draws come from the same private
per-episode generator as the scatter. The code policy also solves this start
(section 3.2, step 1).

## 7. Notes for training and verification

- An episode of the six-cup task is about 4,500 frames (75 s at 60 Hz).
- **Front camera.** It is the Cup Stacking camera. It looks along the
  bottom row, so the bottom cups partly hide each other; the wrist camera
  shows each placement.
- **`object_pose` spec.** The start positions are continuous over the three
  rectangles of section 2.3; the spec's grid should cover those rectangles
  and need not depend on the colour.
