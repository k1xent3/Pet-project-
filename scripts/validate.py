import argparse
import json
import sys
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.steiner_env import SteinerEnv
from rl.ppo import GCNTerminalPolicy
from utils.config import load_config
from utils.data import cost_distribution, crop_mask_to_coords, load_mask, load_payload_points, validate_points
from utils.logger import log_line
from utils.validation import greedy_a_star_episode, greedy_policy_episode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate policy vs A* baseline.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/demo/policy.pt"), help="Policy checkpoint.")
    parser.add_argument("--episodes", type=int, default=3, help="Number of policy episodes.")
    parser.add_argument(
        "--baseline-max-starts",
        type=int,
        default=None,
        help="Limit number of start nodes per terminal for baseline (None = no limit).",
    )
    parser.add_argument(
        "--baseline-max-terms",
        type=int,
        default=None,
        help="Limit number of terminals considered per step for baseline (None = no limit).",
    )
    return parser.parse_args()


def build_env(cfg: dict) -> SteinerEnv:
    data_cfg = cfg.get("data", {})
    mask_path = data_cfg.get("mask_path")
    mask, classes = load_mask(
        mask_path,
        classes_path=data_cfg.get("classes_path"),
        decoded_mask_path=data_cfg.get("decoded_mask_path"),
    )
    env_cfg = cfg.get("env", {})
    root = tuple(env_cfg.get("root", (0, 0)))
    terminals = [tuple(t) for t in env_cfg.get("terminals", [])]
    connectivity = int(env_cfg.get("connectivity", 4))
    if Path(mask_path).suffix.lower() == ".json":
        root, terminals = load_payload_points(mask_path, mask.shape)
        validate_points(mask, classes, root, terminals)
        dist = cost_distribution(mask, classes)
        print(f"Payload cost distribution (counts): {dist}")
    if data_cfg.get("crop_to_terminals", False):
        padding = int(data_cfg.get("crop_padding", 0))
        mask, root, terminals = crop_mask_to_coords(mask, root, terminals, padding=padding)
    return SteinerEnv(mask, classes, root=root, terminals=terminals, connectivity=connectivity)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    env = build_env(cfg)
    log_line(f"validate start: config={args.config} checkpoint={args.checkpoint} episodes={args.episodes}")
    eval_cfg = cfg.get("eval", {})
    max_terminals = eval_cfg.get("max_terminals")
    baseline_max_starts = eval_cfg.get("baseline_max_starts")
    baseline_max_terms = eval_cfg.get("baseline_max_terms")
    seed = int(cfg.get("seed") or 0)
    seed_offset = int(eval_cfg.get("seed_offset", 0))
    all_terminals = list(env.terminals)
    total_terminals = len(all_terminals)

    def select_terminals(max_count: int | None, episode_idx: int) -> list[tuple[int, int]]:
        if max_count is None or max_count >= total_terminals:
            return list(all_terminals)
        rng = random.Random(seed + episode_idx)
        indices = list(range(total_terminals))
        rng.shuffle(indices)
        chosen = sorted(indices[:max_count])
        return [all_terminals[i] for i in chosen]

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    hidden_dim = int(ckpt.get("train_cfg", {}).get("hidden_dim", 16))
    policy = GCNTerminalPolicy(hidden_dim=hidden_dim)
    policy.load_state_dict(ckpt["state_dict"])

    policy_results: List[Dict[str, Any]] = []
    baseline_results: List[Dict[str, Any]] = []
    if max_terminals is not None:
        max_terminals = int(max_terminals)
        print(f"Validate: limiting terminals to {max_terminals}/{total_terminals}")

    for idx in range(args.episodes):
        if max_terminals is not None and 0 < max_terminals < total_terminals:
            env.set_terminals(select_terminals(max_terminals, seed_offset + idx))
        policy_results.append(greedy_policy_episode(env, policy))
        max_starts = args.baseline_max_starts
        if max_starts is None and baseline_max_starts is not None:
            max_starts = int(baseline_max_starts)
        max_terms = args.baseline_max_terms
        if max_terms is None and baseline_max_terms is not None:
            max_terms = int(baseline_max_terms)
        baseline_results.append(
            greedy_a_star_episode(
                env,
                max_starts_per_term=max_starts,
                max_terminals=max_terms,
            )
        )

    policy_costs = [float(r["cost"]) for r in policy_results]
    baseline_costs = [float(r["cost"]) for r in baseline_results]

    stats = {
        "episodes": args.episodes,
        "policy_mean_cost": float(np.mean(policy_costs)) if policy_costs else None,
        "policy_min_cost": float(np.min(policy_costs)) if policy_costs else None,
        "policy_max_cost": float(np.max(policy_costs)) if policy_costs else None,
        "baseline_mean_cost": float(np.mean(baseline_costs)) if baseline_costs else None,
        "baseline_min_cost": float(np.min(baseline_costs)) if baseline_costs else None,
        "baseline_max_cost": float(np.max(baseline_costs)) if baseline_costs else None,
        "baseline_costs": baseline_costs,
        "baseline_done": [bool(r["done"]) for r in baseline_results],
        "baseline_info": [r["info"] for r in baseline_results],
        "policy_results": policy_results,
        "baseline_results": baseline_results,
        "seed": cfg.get("seed"),
    }

    out_path = Path(args.checkpoint).with_name("eval_baseline.json")
    out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Baseline stats saved to: {out_path}")
    print(stats)
    log_line(
        "validate end: out_path=%s policy_mean_cost=%s baseline_mean_cost=%s"
        % (out_path, stats["policy_mean_cost"], stats["baseline_mean_cost"])
    )


if __name__ == "__main__":
    main()
