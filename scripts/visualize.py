import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from env.steiner_env import SteinerEnv
from graph.a_star import a_star_on_mask
from rl.ppo import GCNTerminalPolicy
from utils.classes import class_ids, parse_class_table
from utils.data import load_classes, load_mask_csv

Coord = Tuple[int, int]


@dataclass
class EpisodeResult:
    root: Coord
    terminals: List[Coord]
    costs_by_method: Dict[str, float]


def parse_root(value: Optional[str]) -> Optional[Coord]:
    if value is None:
        return None
    parts = value.split(",")
    if len(parts) != 2:
        raise ValueError("Root must be in format x,y")
    return int(parts[0]), int(parts[1])


def walkable_coords(mask: np.ndarray, classes: Dict) -> List[Coord]:
    class_costs, forbidden = parse_class_table(classes)
    h, w = mask.shape
    coords: List[Coord] = []
    for y in range(h):
        for x in range(w):
            cid = int(mask[y, x])
            if cid in class_costs and cid not in forbidden:
                coords.append((x, y))
    return coords


def choose_root(mask: np.ndarray, classes: Dict, rng: random.Random) -> Coord:
    coords = walkable_coords(mask, classes)
    h, w = mask.shape
    center = (w // 2, h // 2)
    if center in coords:
        return center
    return rng.choice(coords)


def sample_terminals(
    mask: np.ndarray,
    classes: Dict,
    rng: random.Random,
    root: Coord,
    count: int,
) -> List[Coord]:
    coords = [c for c in walkable_coords(mask, classes) if c != root]
    if len(coords) < count:
        raise ValueError("Not enough walkable cells to sample terminals")
    return rng.sample(coords, count)


def build_env(
    mask: np.ndarray,
    classes: Dict,
    root: Coord,
    terminals: Sequence[Coord],
    connectivity: int,
) -> SteinerEnv:
    return SteinerEnv(mask, classes, root=root, terminals=terminals, connectivity=connectivity)


def added_cost_for_path(env: SteinerEnv, path: Sequence[Coord]) -> float:
    added = 0.0
    for a, b in zip(path[:-1], path[1:]):
        u = env._coord_to_node[a][0]
        v = env._coord_to_node[b][0]
        edge = (min(u, v), max(u, v))
        if edge in env.state.active_edges:
            continue
        added += env._edge_cost(a, b)
    return added


def best_path_to_terminal(env: SteinerEnv, target: Coord) -> Tuple[Optional[List[Coord]], Optional[float]]:
    connected = list(env._connected_coords())
    best_path: Optional[List[Coord]] = None
    best_added: Optional[float] = None
    for start in connected:
        path, _ = a_star_on_mask(
            env.mask,
            env.classes,
            start,
            target,
            connectivity=env.connectivity,
        )
        if path is None:
            continue
        added = added_cost_for_path(env, path)
        if best_added is None or added < best_added:
            best_added = added
            best_path = path
    return best_path, best_added


def run_greedy_closest(env: SteinerEnv) -> float:
    remaining = set(range(len(env.terminals)))
    while remaining:
        best_idx = None
        best_added = None
        for idx in remaining:
            target = env.terminals[idx]
            _, added = best_path_to_terminal(env, target)
            if added is None:
                continue
            if best_added is None or added < best_added:
                best_added = added
                best_idx = idx
        if best_idx is None:
            break
        _, _, done, _ = env.step(best_idx)
        remaining.remove(best_idx)
        if done:
            break
    return env.state.cost


def run_order(env: SteinerEnv, order: Sequence[int]) -> float:
    for idx in order:
        env.step(idx)
        if env._is_done():
            break
    return env.state.cost


def run_policy(env: SteinerEnv, policy: GCNTerminalPolicy) -> float:
    max_steps = max(1, len(env.terminals) + 2)
    for _ in range(max_steps):
        logits = policy(env.root, env.terminals, env.mask, env.classes)
        logits_adj = logits.clone()
        for idx, term in enumerate(env.terminals):
            if term in env.state.connected_terminals:
                logits_adj[idx] = -1e9
        action = int(torch.argmax(logits_adj).item())
        _, _, done, _ = env.step(action)
        if done:
            break
    return env.state.cost


def build_cmap(classes: Dict) -> Tuple[ListedColormap, Dict[int, int]]:
    ids = list(class_ids(classes))
    class_costs, forbidden = parse_class_table(classes)
    palette = []
    for cid in ids:
        if cid in forbidden:
            palette.append("#2f2f2f")
        else:
            cost = class_costs.get(cid, 1.0)
            if cost <= 1.0:
                palette.append("#f1e2c6")
            elif cost <= 2.0:
                palette.append("#88c070")
            else:
                palette.append("#b07f5f")
    cmap = ListedColormap(palette)
    id_to_idx = {cid: idx for idx, cid in enumerate(ids)}
    return cmap, id_to_idx


def render_overlay(
    mask: np.ndarray,
    classes: Dict,
    root: Coord,
    terminals: Sequence[Coord],
    active_edges: Iterable[Tuple[int, int]],
    graph_nodes: Sequence[Dict],
    out_path: Path,
) -> None:
    cmap, id_to_idx = build_cmap(classes)
    h, w = mask.shape
    remap = np.zeros_like(mask, dtype=np.int32)
    for y in range(h):
        for x in range(w):
            remap[y, x] = id_to_idx[int(mask[y, x])]

    plt.figure(figsize=(6, 6))
    plt.imshow(remap, cmap=cmap, origin="upper")

    id_to_coord = {n["id"]: (n["x"], n["y"]) for n in graph_nodes}
    for u, v in active_edges:
        x1, y1 = id_to_coord[u]
        x2, y2 = id_to_coord[v]
        plt.plot([x1, x2], [y1, y2], color="#e63946", linewidth=2)

    plt.scatter([root[0]], [root[1]], c="#1d3557", marker="*", s=140, label="root")
    tx = [t[0] for t in terminals]
    ty = [t[1] for t in terminals]
    plt.scatter(tx, ty, c="#457b9d", marker="o", s=60, label="terminals")
    plt.legend(loc="upper right")
    plt.title("Steiner Tree Overlay")
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_costs(
    costs_by_method: Dict[str, List[float]],
    out_path: Path,
) -> None:
    plt.figure(figsize=(7, 4))
    for name, costs in costs_by_method.items():
        plt.plot(range(1, len(costs) + 1), costs, marker="o", label=name)
    plt.xlabel("Episode")
    plt.ylabel("Total cost (lower is better)")
    plt.title("Cost by Episode")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_bars(
    costs_by_method: Dict[str, List[float]],
    out_path: Path,
) -> None:
    names = list(costs_by_method.keys())
    means = [float(np.mean(costs_by_method[n])) for n in names]
    plt.figure(figsize=(6, 4))
    bars = plt.bar(names, means, color="#457b9d")
    plt.ylabel("Mean cost (lower is better)")
    plt.title("Method Comparison")
    plt.xticks(rotation=20, ha="right")
    for bar, mean in zip(bars, means):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{mean:.2f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Steiner RL results.")
    parser.add_argument("--mask", type=Path, default=Path("data/demo_mask.csv"))
    parser.add_argument("--classes", type=Path, default=Path("data/classes.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/vis"))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--terminals", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--connectivity", type=int, default=4)
    parser.add_argument("--root", type=str, default=None, help="Root coord as x,y")
    parser.add_argument("--checkpoint", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    mask = load_mask_csv(args.mask)
    classes = load_classes(args.classes)

    root = parse_root(args.root)
    if root is None:
        root = choose_root(mask, classes, rng)

    policy: Optional[GCNTerminalPolicy] = None
    method_label = "greedy_closest"
    if args.checkpoint and args.checkpoint.exists():
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        hidden_dim = int(ckpt.get("train_cfg", {}).get("hidden_dim", 16))
        policy = GCNTerminalPolicy(hidden_dim=hidden_dim)
        policy.load_state_dict(ckpt["state_dict"])
        policy.eval()
        method_label = "policy_greedy"

    methods = [
        method_label,
        "random_order",
        "sequential_order",
        "farthest_order",
    ]

    costs_by_method: Dict[str, List[float]] = {m: [] for m in methods}
    episodes: List[EpisodeResult] = []

    overlay_env: Optional[SteinerEnv] = None
    overlay_terminals: List[Coord] = []

    for ep in range(args.episodes):
        terminals = sample_terminals(mask, classes, rng, root, args.terminals)

        if ep == 0:
            overlay_terminals = list(terminals)

        costs: Dict[str, float] = {}

        env = build_env(mask, classes, root, terminals, args.connectivity)
        if policy is not None:
            cost = run_policy(env, policy)
        else:
            cost = run_greedy_closest(env)
        costs[method_label] = float(cost)
        if ep == 0:
            overlay_env = env

        order = list(range(len(terminals)))
        rng.shuffle(order)
        env = build_env(mask, classes, root, terminals, args.connectivity)
        costs["random_order"] = float(run_order(env, order))

        env = build_env(mask, classes, root, terminals, args.connectivity)
        costs["sequential_order"] = float(run_order(env, list(range(len(terminals)))))

        farthest = sorted(
            range(len(terminals)),
            key=lambda i: abs(terminals[i][0] - root[0]) + abs(terminals[i][1] - root[1]),
            reverse=True,
        )
        env = build_env(mask, classes, root, terminals, args.connectivity)
        costs["farthest_order"] = float(run_order(env, farthest))

        for name in methods:
            costs_by_method[name].append(costs[name])
        episodes.append(EpisodeResult(root=root, terminals=list(terminals), costs_by_method=costs))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = args.out_dir / "overlay.png"
    cost_plot = args.out_dir / "costs_by_episode.png"
    bar_plot = args.out_dir / "method_comparison.png"
    summary_path = args.out_dir / "summary.json"

    if overlay_env is not None:
        render_overlay(
            mask,
            classes,
            root,
            overlay_terminals,
            overlay_env.state.active_edges,
            overlay_env.graph.nodes,
            overlay_path,
        )

    plot_costs(costs_by_method, cost_plot)
    plot_bars(costs_by_method, bar_plot)

    summary = {
        "mask": str(args.mask),
        "classes": str(args.classes),
        "root": list(root),
        "episodes": [
            {
                "terminals": [list(t) for t in ep.terminals],
                "costs": ep.costs_by_method,
            }
            for ep in episodes
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Overlay: {overlay_path}")
    print(f"Costs by episode: {cost_plot}")
    print(f"Comparison bars: {bar_plot}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
