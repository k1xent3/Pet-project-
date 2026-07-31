# SteinerRL Pipeline

Research prototype for solving a grid-based Steiner Tree problem with reinforcement learning. The project converts a terrain mask into a weighted graph, exposes a Gym-like environment, trains a GCN policy with a compact PPO loop, and compares the learned policy against a greedy A* baseline.

## What It Does

The pipeline works with 2D masks where each cell has a terrain class and traversal cost. A root node and terminal nodes are mapped onto the grid, then the agent incrementally connects terminals to the active tree. Each action chooses the next terminal to connect; the environment adds the cheapest available A* path and returns a reward based on the added tree cost.

Main components:

- mask and payload loading for CSV, NPY, and JSON-based map data;
- weighted grid graph construction with forbidden-cell filtering;
- A* path search and greedy baseline validation;
- `SteinerEnv`, a lightweight Gym-like environment for terminal connection episodes;
- graph observations with node features, action masks, and terminal metadata;
- a simple GCN terminal-selection policy implemented in PyTorch;
- PPO-style training, optional supervised pretraining from A* traces, and curriculum support;
- CLI scripts for setup checks, training, evaluation, and baseline comparison.

## Repository Structure

```text
data/       Demo masks, decoded payload cache, class/cost metadata
env/        SteinerEnv and environment state
gnn/        SimpleGCN model
graph/      Mask-to-graph conversion and A* utilities
rl/         GCN policy and PPO training loop
scripts/    CLI entry points for checks, train, eval, validate
tests/      Unit and smoke tests
utils/      Config, data loading, logging, validation helpers
runs/       Example training outputs and checkpoints
```

## Requirements

- Python 3.11+ recommended
- NumPy
- PyYAML
- PyTorch
- tqdm

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

Check that the config and input data can be loaded:

```bash
python scripts/check_setup.py --config config.yaml
```

Train a policy:

```bash
python scripts/train.py --config config.yaml --out-dir runs/demo
```

Evaluate a checkpoint:

```bash
python scripts/eval.py --config config.yaml --checkpoint runs/demo/policy.pt --episodes 5
```

Compare the policy with the greedy A* baseline:

```bash
python scripts/validate.py --config config.yaml --checkpoint runs/demo/policy.pt --episodes 3
```

Run tests:

```bash
python -m unittest discover -s tests
```

## Configuration

The default settings live in `config.yaml`.

Important sections:

- `data.mask_path`: input mask or payload file.
- `data.decoded_mask_path`: optional cached decoded mask.
- `data.classes_path`: terrain class metadata for CSV/NPY masks.
- `data.crop_to_terminals`: crop the map around root and terminals before training.
- `env.root`: root coordinate in `[x, y]` format.
- `env.terminals`: terminal coordinates in `[x, y]` format.
- `env.connectivity`: grid connectivity, usually `4` or `8`.
- `train.*`: PPO hyperparameters, reward shaping, pretraining, and curriculum settings.
- `eval.*`: evaluation terminal limits and baseline settings.

For JSON payloads, root and terminal coordinates are loaded from the payload and mapped from world coordinates to grid coordinates. For CSV/NPY masks, the coordinates from `config.yaml` are used directly.

## Training Outputs

Training writes artifacts to the selected output directory:

- `policy.pt`: PyTorch checkpoint with policy weights and training config snapshot;
- `metrics.json`: episode returns, costs, PPO losses, entropy, KL, and training metadata;
- `diagnostics.json`: per-episode terminal choices, rewards, cost deltas, and end reasons;
- `eval.json` / `eval_baseline.json`: evaluation and baseline comparison results.

The repository currently includes demo output under `runs/demo`.

## Model and Environment Notes

`GraphObs` contains a deduplicated set of root, connected nodes, and terminals. Node features include normalized coordinates, terrain cost, graph-distance hints, root/connection flags, and terminal status flags. Action masking prevents already connected terminals from being selected.

The policy is intentionally small: a two-layer GCN encodes the observation graph, a terminal head scores available terminal nodes, and a value head predicts the rollout value from the root embedding.

## Status

This is an experimental RL pipeline, not a production optimizer. It is useful for prototyping graph-observation design, reward shaping, curriculum training, and baseline comparisons for terrain-aware Steiner Tree routing.
