import argparse
import json
import sys
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import time
from tqdm.auto import tqdm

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
    parser = argparse.ArgumentParser(description="Eval policy on Steiner env (toy).")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/demo/policy.pt"), help="Policy checkpoint.")
    parser.add_argument("--episodes", type=int, default=5, help="Number of eval episodes.")
    parser.add_argument("--no-baseline", action="store_true", help="Skip greedy A* baseline for faster eval.")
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
    log_line(f"eval start: config={args.config} checkpoint={args.checkpoint} episodes={args.episodes}")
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

    episode_results: List[Dict[str, Any]] = []
    baseline_results: List[Dict[str, Any]] = []
    eval_bar = tqdm(range(args.episodes), desc="Eval", unit="episode")
    if max_terminals is not None:
        max_terminals = int(max_terminals)
        print(f"Eval: limiting terminals to {max_terminals}/{total_terminals}")

    for idx in eval_bar:
        ep_start = time.time()
        if max_terminals is not None and 0 < max_terminals < total_terminals:
            env.set_terminals(select_terminals(max_terminals, seed_offset + idx))
        policy_result = greedy_policy_episode(env, policy)
        episode_results.append(policy_result)
        baseline_result = None
        if not args.no_baseline:
            print("Baseline (greedy A*): starting episode...")
            max_starts = args.baseline_max_starts
            if max_starts is None and baseline_max_starts is not None:
                max_starts = int(baseline_max_starts)
            max_terms = args.baseline_max_terms
            if max_terms is None and baseline_max_terms is not None:
                max_terms = int(baseline_max_terms)
            baseline_result = greedy_a_star_episode(
                env,
                verbose=True,
                log_every_start=200,
                max_starts_per_term=max_starts,
                max_terminals=max_terms,
            )
            baseline_results.append(baseline_result)
        ep_elapsed = time.time() - ep_start
        eval_bar.set_postfix(
            {
                "policy_cost": f"{float(policy_result['cost']):.2f}",
                "baseline_cost": f"{float(baseline_result['cost']):.2f}" if baseline_result else "n/a",
                "elapsed_s": f"{ep_elapsed:.1f}",
            }
        )
        baseline_cost_str = f"{float(baseline_result['cost']):.2f}" if baseline_result else "n/a"
        print(
            "Eval episode %s/%s: policy_cost=%.2f baseline_cost=%s elapsed=%.1fs"
            % (
                idx + 1,
                args.episodes,
                float(policy_result["cost"]),
                baseline_cost_str,
                ep_elapsed,
            )
        )

    rewards = [float(r["reward"]) for r in episode_results]
    costs = [float(r["cost"]) for r in episode_results]
    paths = [r["path"] for r in episode_results]
    baseline_costs = [float(r["cost"]) for r in baseline_results]
    baseline_done = [bool(r["done"]) for r in baseline_results]

    mean_cost = float(np.mean(costs)) if costs else None
    mean_cost_baseline = float(np.mean(baseline_costs)) if baseline_costs else None
    policy_done = all(bool(r["done"]) for r in episode_results)
    baseline_done_all = all(baseline_done) if baseline_done else False
    passes = (
        mean_cost is not None
        and mean_cost_baseline is not None
        and mean_cost <= mean_cost_baseline
        and policy_done
        and baseline_done_all
    )

    stats = {
        "episodes": args.episodes,
        "mean_reward": float(np.mean(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "mean_cost": float(np.mean(costs)),
        "min_cost": float(np.min(costs)),
        "max_cost": float(np.max(costs)),
        "baseline_mean_cost": mean_cost_baseline,
        "baseline_min_cost": float(np.min(baseline_costs)) if baseline_costs else None,
        "baseline_max_cost": float(np.max(baseline_costs)) if baseline_costs else None,
        "episode_costs": costs,
        "baseline_costs": baseline_costs,
        "done_rate": float(np.mean([float(r["done"]) for r in episode_results])),
        "baseline_done_rate": float(np.mean([float(r["done"]) for r in baseline_results])) if baseline_results else None,
        "episode_paths": paths,
        "baseline_results": baseline_results,
        "episode_results": episode_results,
        "seed": cfg.get("seed"),
        "passes_baseline": bool(passes),
    }
    stats_path = Path(args.checkpoint).with_name("eval.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Eval stats saved to: {stats_path}")
    log_line(
        "eval end: stats_path=%s mean_cost=%s baseline_mean_cost=%s passes_baseline=%s"
        % (stats_path, stats["mean_cost"], stats["baseline_mean_cost"], stats["passes_baseline"])
    )
    print(
        {
            "episodes": stats["episodes"],
            "mean_cost": stats["mean_cost"],
            "baseline_mean_cost": stats["baseline_mean_cost"],
            "done_rate": stats["done_rate"],
            "baseline_done_rate": stats["baseline_done_rate"],
            "passes_baseline": stats["passes_baseline"],
        }
    )


if __name__ == "__main__":
    main()
