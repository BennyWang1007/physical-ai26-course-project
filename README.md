# Robot Learning from Evaluation Feedback

This repository provides a simulation-based learning framework for robot manipulation, covering three pick-and-place tasks. It includes tools for recording demonstrations in Isaac Lab using a provided state machine or keyboard teleoperation, verifying collected datasets, training imitation-learning policies with LeRobot, and evaluating trained policies using a provided rollout script.

> **Platform:** Linux with an NVIDIA GPU. Simulation runs on the host in the
> simulator environment (`make install-sim`, `make launch-sim`), or optionally
> in a Docker container; training and data verification run in the general
> environment.

**Start here: [Getting Started](docs/getting_started.md).** It walks through
the whole pipeline (setup, recording, verification, training, evaluation, and
diagnosis) and links to the detailed guides below.

## Python environments

Two [uv](https://docs.astral.sh/uv/) environments are kept separate, because
Isaac Sim needs older packages (NumPy 1.26, PyTorch 2.7) than training does.

| | General environment | Simulator environment |
|---|---|---|
| Folder | `.venv` | `.venv-sim` (or the Isaac Lab container) |
| Created by | `make install-gen` | `make install-sim` |
| Activated by | `make launch-gen` (a new shell; `exit` leaves it), or `source .venv/bin/activate` | `make launch-sim` (a new shell; `exit` leaves it), or `source scripts/sim_env.sh` |
| Prompt starts with | `general` | `simulator` |
| Used for | `lerobot-train`, `lerobot-dataset-viz`, `scripts/store.py`, `hf`, `make test` | `scripts/datagen/generate.py`, `scripts/teleop.py`, `scripts/rollout.py`: everything that starts Isaac Sim |

`uv run` inside the simulator shell still uses the general environment, and
prints a harmless `VIRTUAL_ENV ... does not match` warning. Setup is described
in [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine).

## Pipeline

| Step | Runs in | Guide |
|---|---|---|
| 0. Set up the machine | General and simulator environment | [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine) |
| 1. Choose a task | – | [Getting Started §4](docs/getting_started.md#4-step-1-choose-a-task) |
| 2. Record demonstrations | Simulator environment | [Data Collection](docs/data_collection.md) |
| 3. Inspect and verify the dataset | General environment | [Dataset Visualizer](docs/lerobot_dataset_visualizer.md), [Data Verification](docs/data_verification.md) |
| 4. Train a policy | General environment | [LeRobot Training](docs/lerobot_training.md) |
| 5. Evaluate the policy | Simulator environment | [Rollout](docs/rollout.md) |
| 6. Diagnose and iterate | General environment | [Getting Started §9](docs/getting_started.md#9-step-6-diagnose-and-iterate) |

## Documentation

| Document | Content |
|---|---|
| [Getting Started](docs/getting_started.md) | End-to-end walkthrough, key terms, setup, repository layout |
| [Data Collection](docs/data_collection.md) | State machine, keyboard teleoperation, adjustable settings, recorder |
| [LeRobot Dataset Visualizer](docs/lerobot_dataset_visualizer.md) | Inspecting recorded episodes |
| [Data Verification](docs/data_verification.md) | The verification store and the three generalization axes: writing specs, verifying, comparing rollouts, querying with SPARQL |
| [Object Poses: Object Position](docs/object_pose.md) | Axis Object Poses: where the objects start |
| [Image Augmentations: Lighting](docs/image_augmentation.md) | Axis Image Augmentations: light intensity and color temperature |
| [Object Properties: Referencing Objects by Color](docs/object_property.md) | Axis Object Properties: how the task text names the objects |
| [LeRobot Training](docs/lerobot_training.md) | Training flags, multi-GPU, checkpoint layout |
| [Rollout](docs/rollout.md) | Rollout flags, eval files, policy input and output contract |
| [Adding a New Task](docs/adding_new_task.md) | Writing and registering a self-defined task |
| [Advanced Level: Cup Pyramid](docs/cup_pyramid.md) | The six-cup 3-2-1 and three-cup 2-1 pyramid tasks, their code policy, Uniform recording and eval files |

## Datasets

Recorded with the code policy on Isaac Sim 5.1. All are public LeRobot v3.0 datasets of the six-cup pyramid with the Uniform start distribution. Base 200 is Base 100 plus 100 episodes whose light comes from the seven cells of the 2500–8000 × 3000–6500 K light grid that Base 100 left empty (`HCIS-CupPyramid-LightGap-SingleArm-v0`). Base 200 Sequence is 200 new episodes in which the cups are always stacked in the same colour order (red, orange, yellow, green, blue, purple into slots 1–6), with the light uniform over the whole grid (`HCIS-CupPyramid-Sequence-SingleArm-v0`). LastCup 200 Sliced is a curriculum set: the last-cup segment (slots 1–5 already built, put the purple cup on top) cut out of every Base 200 Sequence episode. LastCup 200 is the same curriculum step recorded on its own (`HCIS-CupPyramid-LastCup-SingleArm-v0`): the arm starts at its home pose with slots 1–5 pre-built, which is how its eval starts. Seeds and recording details are in [docs/cup_pyramid.md](docs/cup_pyramid.md#41-recorded-uniform-datasets).

| Dataset | Episodes | Frames (60 fps) |
|---|---|---|
| [Pilot 10: `LouisChang/cup_pyramid_pilot10`](https://huggingface.co/datasets/LouisChang/cup_pyramid_pilot10) | 10 | 45,047 |
| [Base 100: `LouisChang/cup_pyramid_base100`](https://huggingface.co/datasets/LouisChang/cup_pyramid_base100) | 100 | 449,727 |
| [Base 200: `LouisChang/cup_pyramid_base200`](https://huggingface.co/datasets/LouisChang/cup_pyramid_base200) | 200 | 900,300 |
| [Base 200 Sequence: `LouisChang/cup_pyramid_base200_sequence`](https://huggingface.co/datasets/LouisChang/cup_pyramid_base200_sequence) | 200 | 895,461 |
| [LastCup 200 Sliced: `LouisChang/cup_pyramid_lastcup200_sliced`](https://huggingface.co/datasets/LouisChang/cup_pyramid_lastcup200_sliced) | 200 | 182,760 |
| [LastCup 200: `LouisChang/cup_pyramid_lastcup200`](https://huggingface.co/datasets/LouisChang/cup_pyramid_lastcup200) | 200 | 180,325 |

## License

MIT — see [LICENSE](LICENSE).
