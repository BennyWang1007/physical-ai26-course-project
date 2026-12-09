# Advanced Level: Cup Pyramid

Six cups start scattered on the kitchen counter. The robot stacks them,
mouth down, into a 3-2-1 speed-stacking pyramid. Demonstrations are
collected with a **code policy**: a short program over a small primitive
API, in the style of Code as Policies, with no language model at run time.

| Item | Value |
|---|---|
| Task id (recording) | `HCIS-CupPyramid-SingleArm-v0` |
| Eval file (rollout) | `eval/cup_pyramid_eval.py` (task id `HCIS-CupPyramid-Eval-v0`) |
| Episode length | 130 s (the code policy needs about 75 s) |
| Simulator | Isaac Sim 5.1 / Isaac Lab 2, the course baseline (`.venv-sim` or the container) |
| Data collection | `CupPyramidCodePolicy` through `scripts/datagen/generate.py` |

## 1. Files

| File | Content |
|---|---|
| [`tasks/cup_pyramid/cup_pyramid_env_cfg.py`](../packages/simulator/src/simulator/tasks/cup_pyramid/cup_pyramid_env_cfg.py) | Scene (kitchen + six cups), scatter reset, success check `pyramid_built`, env configuration |
| [`tasks/cup_pyramid/__init__.py`](../packages/simulator/src/simulator/tasks/cup_pyramid/__init__.py) | `gym.register` of the task id |
| [`datagen/state_machine/cup_pyramid.py`](../packages/simulator/src/simulator/datagen/state_machine/cup_pyramid.py) | The code policy `CupPyramidCodePolicy` |
| [`assets/objects/speed_cups/`](../packages/simulator/assets/objects/speed_cups/) | The six cups (`cup_<colour>.usda`) |
| [`scripts/assets/make_speed_cups.py`](../scripts/assets/make_speed_cups.py) | Generates the cups from scratch with `pxr` |
| [`specs/cup_pyramid/`](../specs/cup_pyramid/) | Specs for the three verification axes (values `TODO`, as shipped for the other tasks) |
| [`eval/cup_pyramid_eval.py`](../eval/cup_pyramid_eval.py) | Evaluation task: same scene and success check, name and colour phrases 50/50 |

The task is registered in `simulator/tasks/__init__.py`, and the code policy
in `TASK_REGISTRY` of `scripts/datagen/generate.py`. No Entry Level file,
the template, or `dependencies/IsaacLab/` is changed.

## 2. Task

### 2.1 Objects

The six cups (red, orange, yellow, green, blue, purple) are authored from
scratch by `make_speed_cups.py`; no Entry Level asset is reused.

- Tapered cup: height 9.5 cm, mouth Ø 7.5 cm, base Ø 5.6 cm, mass 60 g.
- Visual mesh: hollow cup with a 2 mm wall.
- Collider: the closed outer frustum as a convex hull. Stacked cups rest on
  each other and never nest, which is what a pyramid needs.
- The root prim is the centre of the mouth, so a cup at pyramid level `k`
  has its root at `0.875 + k · 0.095` m (counter top z = 0.875).

To regenerate the cups:

```bash
uv run --no-project --with usd-core python scripts/assets/make_speed_cups.py packages/simulator/assets/objects/speed_cups
```

This needs only the `usd-core` package (no Isaac Sim) and reproduces the
shipped `.usda` files byte for byte.

### 2.2 Reset

`reset_cups_scattered` puts the six cups mouth down on six of ten fixed
start spots, in a random order. Each cup gets ±1.5 cm of position noise.
The rotation is fixed (mouth down, no yaw); only the xy positions are
random. The spots are 12 cm apart, so cup centres stay at least 9 cm apart
after the noise (the mouth is 7.5 cm), and they stay clear of the pyramid
site:

- a back row along the backsplash;
- two spots on each side of the pyramid site.

The light (`rect_light`) is randomized as in Cup Stacking:

- intensity 4500–5500;
- colour temperature 5300–5900 K.

The task text names the cups by name ("red cup") with weight 0.99, or by
colour ("red object") with weight 0.01.

### 2.3 Success check

`pyramid_built` is true when the cups form a settled 3-2-1 pyramid and the
gripper has let go. Which colour sits where does not matter. The conditions
are:

- **Upright:** every cup is upright, tilt < 15°.
- **On a level:** every cup rests on a pyramid level, with its root within
  1.2 cm of `0.875 + k · 0.095`.
- **Bottom row:** three cups in a line, neighbours 7.2–9.5 cm apart.
- **Middle row:** two cups, each within 1.5 cm of the midpoint of a
  neighbouring bottom pair.
- **Top:** one cup within 1.5 cm of the midpoint of the two middle cups.
- **Settled and released:** every cup moves slower than 5 cm/s, and both
  fingers are open by at least 3 cm.

The pyramid is built at a fixed site: the bottom row runs along x around
(9.00, 6.40).

## 3. Code policy

`CupPyramidCodePolicy` subclasses the Cup Stacking state machine. It
inherits the same damped-least-squares IK, so the recorded actions are the
8-D joint-position + gripper actions of the rollout contract. It runs one
environment (`--num_envs 1`).

### 3.1 Primitives

| Primitive | What it does |
|---|---|
| `get_cup_poses()` | Cup positions (and tilt) from the simulator |
| `move_to(target, grip)` | Moves the hand in a straight line at a fixed speed until it converges |
| `hold(grip, steps)` | Keeps the hand still |
| `pick(cup)` | Hovers, descends, closes across the cup's closed top, lifts to the travel height |
| `place_at(cup, target)` | Carries the cup above the target, servos it into place, releases, backs off |

### 3.2 Program

1. **Bottom row:** the two end cups go to their nominal slots. The centre
   cup goes to the midpoint of where the two end cups actually landed.
2. **Middle row:** each cup goes to the measured midpoint of a neighbouring
   bottom pair, one level up.
3. **Top cup:** it goes to the measured midpoint of the two middle cups.
4. **Back off:** the hand moves away and waits until everything is still.

For every slot the policy takes the free cup nearest to the slot.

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
This keeps all episodes in one wrist mode. A small random yaw jitter per
episode adds variety.

An episode is aborted (and not saved) when:

- a placement misses by more than 1.2 cm;
- a cup that is not held tips over;
- the policy runs out of steps (7200).

## 4. Recording

In the simulator shell (`make launch-sim`):

```bash
python scripts/datagen/generate.py \
    --task HCIS-CupPyramid-SingleArm-v0 --num_envs 1 --step_hz 1000 \
    --num_demos 10 --seed 0 \
    --device cuda --enable_cameras --headless \
    --record --use_lerobot_recorder \
    --lerobot_dataset_repo_id ${HF_USER}/cup_pyramid_code10
```

| Argument | Why |
|---|---|
| `--num_envs 1` | Required by the code policy |
| `--step_hz 1000` | Removes the real-time limit, so recording runs as fast as the simulator can step |
| `--resume` | Continues an interrupted dataset: existing episodes count toward `--num_demos` |

To run the policy without recording, leave out the last two lines. Two
environment variables help with debugging:

- `CUP_PYRAMID_DEBUG=<dir>` prints the hand, finger and cup state at every
  grasp and release.
- `CUP_PYRAMID_DEBUG_IMAGES=1`, together with the first, also saves both
  camera images there.

## 5. Notes for training and verification

- An episode is about 4,500 frames (75 s at 60 Hz).
- **Front camera.** It is the Cup Stacking camera. It looks along the
  bottom row, so the bottom cups partly hide each other; the wrist camera
  shows each placement.
- **`object_pose` spec.** The start positions come from ten fixed spots.
  The spec's grid should be aligned with those spots, or not depend on the
  colour.
