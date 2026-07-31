import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import time
from tqdm.auto import tqdm
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.steiner_env import SteinerEnv
from rl.ppo import GCNTerminalPolicy, TrainResult, train_simple_ppo
from utils.config import load_config
from utils.data import cost_distribution, crop_mask_to_coords, load_mask, load_payload_points, validate_points
from utils.logger import log_line
from utils.validation import greedy_a_star_episode, greedy_a_star_trace, greedy_policy_episode


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO policy on Steiner env (toy).")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to YAML config.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/demo"),
        help="Directory to store checkpoints/metrics.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to a checkpoint to resume from.",
    )
    return parser.parse_args()


def build_env(cfg: dict) -> SteinerEnv:
    data_cfg = cfg.get("data", {})
    mask_path = data_cfg.get("mask_path")
    classes_path = data_cfg.get("classes_path")
    decoded_mask_path = data_cfg.get("decoded_mask_path")
    mask, classes = load_mask(mask_path, classes_path=classes_path, decoded_mask_path=decoded_mask_path)

    env_cfg = cfg.get("env", {})
    root = tuple(env_cfg.get("root", (0, 0)))
    terminals = [tuple(t) for t in env_cfg.get("terminals", [])]
    connectivity = int(env_cfg.get("connectivity", 4))

    if Path(mask_path).suffix.lower() == ".json":
        root, terminals = load_payload_points(mask_path, mask.shape)
        validate_points(mask, classes, root, terminals)
        dist = cost_distribution(mask, classes)
        print(f"Payload cost distribution (counts): {dist}")
        print(f"Payload terminals: {len(terminals)} root: {root}")

    if data_cfg.get("crop_to_terminals", False):
        padding = int(data_cfg.get("crop_padding", 0))
        mask, root, terminals = crop_mask_to_coords(mask, root, terminals, padding=padding)
        print(f"Cropped mask to terminals with padding={padding}; new root={root}; terminals={len(terminals)}")

    return SteinerEnv(mask, classes, root=root, terminals=terminals, connectivity=connectivity)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed"))

    log_line(f"train start: config={args.config} out_dir={args.out_dir}")
    print("Building environment...")
    env = build_env(cfg)
    print("Environment ready.")
    train_cfg = cfg.get("train", {})
    episodes = int(train_cfg.get("episodes", 50))
    lr = float(train_cfg.get("lr", 1e-2))
    hidden_dim = int(train_cfg.get("hidden_dim", 16))
    gamma = float(train_cfg.get("gamma", 0.99))
    steps_per_update = int(train_cfg.get("steps_per_update", 64))
    batch_size = int(train_cfg.get("batch_size", 32))
    clip_coef = float(train_cfg.get("clip_coef", 0.2))
    entropy_coef = float(train_cfg.get("entropy_coef", 0.01))
    value_coef = float(train_cfg.get("value_coef", 0.5))
    gae_lambda = float(train_cfg.get("gae_lambda", 0.95))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 0.5))
    update_epochs = int(train_cfg.get("update_epochs", 4))
    reward_cfg = train_cfg.get("reward_shaping", {})
    step_penalty = float(reward_cfg.get("step_penalty", 0.0))
    completion_bonus = float(reward_cfg.get("completion_bonus", 0.0))
    unreachable_penalty = float(reward_cfg.get("unreachable_penalty", 0.0))
    diagnostics_reward = {"step_penalty": step_penalty, "completion_bonus": completion_bonus}
    pretrain_episodes = int(train_cfg.get("pretrain_episodes", 0))
    pretrain_epochs = int(train_cfg.get("pretrain_epochs", 0))
    pretrain_lr = float(train_cfg.get("pretrain_lr", 1e-3))
    pretrain_max_steps = train_cfg.get("pretrain_max_steps")
    pretrain_train_gcn = bool(train_cfg.get("pretrain_train_gcn", False))
    pretrain_max_seconds = train_cfg.get("pretrain_max_seconds")
    pretrain_max_episode_seconds = train_cfg.get("pretrain_max_episode_seconds")
    curriculum_cfg = train_cfg.get("curriculum")
    seed = int(cfg.get("seed") or 0)
    all_terminals = list(env.terminals)
    total_terminals = len(all_terminals)

    def select_terminals(max_count: int | None, episode_idx: int) -> tuple[list[tuple[int, int]], list[int] | None]:
        if max_count is None or max_count >= total_terminals:
            return list(all_terminals), list(range(total_terminals))
        rng = random.Random(seed + int(episode_idx))
        indices = list(range(total_terminals))
        rng.shuffle(indices)
        chosen = sorted(indices[:max_count])
        terminals = [all_terminals[i] for i in chosen]
        return terminals, chosen

    def run_curriculum_eval(max_count: int, eval_episodes: int, eval_offset: int) -> dict:
        policy_costs: list[float] = []
        baseline_costs: list[float] = []
        done_flags: list[bool] = []
        for i in range(eval_episodes):
            terminals, _ = select_terminals(max_count, eval_offset + i)
            env.set_terminals(terminals)
            policy_res = greedy_policy_episode(env, policy)
            baseline_res = greedy_a_star_episode(env)
            policy_costs.append(float(policy_res["cost"]))
            baseline_costs.append(float(baseline_res["cost"]))
            done_flags.append(bool(policy_res["done"]) and bool(baseline_res["done"]))

        mean_cost = float(np.mean(policy_costs)) if policy_costs else None
        mean_baseline = float(np.mean(baseline_costs)) if baseline_costs else None
        done_rate = float(np.mean([1.0 if d else 0.0 for d in done_flags])) if done_flags else 0.0
        passes = (
            mean_cost is not None
            and mean_baseline is not None
            and mean_cost <= mean_baseline
            and done_rate == 1.0
        )
        return {
            "mean_cost": mean_cost,
            "mean_baseline_cost": mean_baseline,
            "done_rate": done_rate,
            "passes_baseline": bool(passes),
        }

    policy = GCNTerminalPolicy(hidden_dim=hidden_dim)
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu")
        policy.load_state_dict(ckpt["state_dict"])
        print(f"Resumed policy from: {args.resume}")

    pretrain_stats = {
        "samples": 0,
        "epochs": pretrain_epochs,
        "loss_mean": None,
        "max_steps": pretrain_max_steps,
        "train_gcn": pretrain_train_gcn,
        "max_seconds": pretrain_max_seconds,
        "max_episode_seconds": pretrain_max_episode_seconds,
    }

    def run_pretrain(max_count: int | None, seed_offset: int) -> None:
        nonlocal pretrain_stats
        if pretrain_episodes <= 0 or pretrain_epochs <= 0:
            return
        total_start = time.time()
        print(f"Pretrain: building dataset for {pretrain_episodes} episodes...")
        dataset: list[tuple[dict, int]] = []
        dataset_bar = tqdm(range(pretrain_episodes), desc="Pretrain dataset", unit="episode")
        for i in dataset_bar:
            if pretrain_max_seconds is not None and (time.time() - total_start) >= float(pretrain_max_seconds):
                print("Pretrain dataset: time limit reached, stopping early.")
                break
            ep_start = time.time()
            terminals, _ = select_terminals(max_count, seed_offset + i)
            env.set_terminals(terminals)
            dataset.extend(greedy_a_star_trace(env, max_steps=pretrain_max_steps))
            ep_elapsed = time.time() - ep_start
            dataset_bar.set_postfix({"samples": len(dataset), "elapsed_s": f"{ep_elapsed:.1f}"})
            if pretrain_max_episode_seconds is not None and ep_elapsed >= float(pretrain_max_episode_seconds):
                print("Pretrain dataset: per-episode time limit reached, stopping early.")
                break

        if not dataset:
            print("Pretrain skipped: dataset is empty (no reachable trajectories).")
            return

        for p in policy.gcn.parameters():
            p.requires_grad = pretrain_train_gcn
        for p in policy.value_head.parameters():
            p.requires_grad = False
        for p in policy.terminal_head.parameters():
            p.requires_grad = True

        params = list(policy.terminal_head.parameters())
        if pretrain_train_gcn:
            params += list(policy.gcn.parameters())
        optimizer = torch.optim.Adam(params, lr=pretrain_lr)
        losses: list[float] = []
        for epoch_idx in range(pretrain_epochs):
            epoch_bar = tqdm(dataset, desc=f"Pretrain epoch {epoch_idx + 1}/{pretrain_epochs}", unit="step")
            for graph_obs, terminal_idx in epoch_bar:
                term_logits, _ = policy(graph_obs)
                term_mask = torch.tensor(graph_obs["terminal_mask"], dtype=torch.bool)
                term_logits = term_logits.clone()
                term_logits[~term_mask] = -1e9
                term_indices = torch.tensor(graph_obs["terminal_indices"], dtype=torch.long)
                target_nodes = (term_indices == int(terminal_idx)).nonzero(as_tuple=False)
                if target_nodes.numel() == 0:
                    continue
                target_node = target_nodes[0, 0]
                loss = F.cross_entropy(term_logits.unsqueeze(0), target_node.unsqueeze(0))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
                if losses:
                    epoch_bar.set_postfix({"loss": f"{losses[-1]:.4f}"})
            print(f"Pretrain epoch {epoch_idx + 1}/{pretrain_epochs} done; samples={len(dataset)}")

        for p in policy.gcn.parameters():
            p.requires_grad = True
        for p in policy.value_head.parameters():
            p.requires_grad = True

        pretrain_stats = {
            "samples": len(dataset),
            "epochs": pretrain_epochs,
            "loss_mean": float(np.mean(losses)) if losses else None,
        }
        log_line(
            "pretrain: samples=%s epochs=%s loss_mean=%s"
            % (pretrain_stats["samples"], pretrain_stats["epochs"], pretrain_stats["loss_mean"])
        )
        print(f"Pretrain done: samples={pretrain_stats['samples']} loss_mean={pretrain_stats['loss_mean']}")

    def write_artifacts(
        out_dir: Path,
        policy_state: GCNTerminalPolicy,
        train_cfg_snapshot: dict,
        train_result: TrainResult,
        total_episodes: int,
        pretrain_info: dict,
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / "policy.pt"
        torch.save({"state_dict": policy_state.state_dict(), "train_cfg": train_cfg_snapshot}, ckpt_path)

        metrics = {
            "episode_returns": train_result.episode_returns,
            "episode_costs": train_result.episode_costs,
            "episode_paths": train_result.episode_paths,
            "final_return": train_result.episode_returns[-1] if train_result.episode_returns else None,
            "final_cost": train_result.episode_costs[-1] if train_result.episode_costs else None,
            "final_path": train_result.episode_paths[-1] if train_result.episode_paths else None,
            "policy_loss": train_result.policy_losses,
            "value_loss": train_result.value_losses,
            "entropy": train_result.entropies,
            "approx_kl": train_result.approx_kls,
            "episodes": total_episodes,
            "steps_per_update": steps_per_update,
            "batch_size": batch_size,
            "clip_coef": clip_coef,
            "entropy_coef": entropy_coef,
            "value_coef": value_coef,
            "gae_lambda": gae_lambda,
            "max_grad_norm": max_grad_norm,
            "update_epochs": update_epochs,
            "lr": lr,
            "gamma": gamma,
            "hidden_dim": hidden_dim,
            "seed": cfg.get("seed"),
            "reward_shaping": {
                "step_penalty": step_penalty,
                "completion_bonus": completion_bonus,
                "unreachable_penalty": unreachable_penalty,
            },
            "pretrain": pretrain_info,
        }
        metrics_path = out_dir / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        diagnostics = {
            "explanations": {
                "episode_terminals": "Terminal coordinates used for this episode (subset if curriculum is enabled).",
                "episode_terminal_ids": "Indices of the selected terminals in the original env.terminals list.",
                "terminal_indices": "Indices of terminals chosen at each step (index into env.terminals).",
                "terminal_coords": "Grid coordinates of terminals chosen at each step.",
                "step_rewards": "Reward received after each action (includes shaping if enabled).",
                "step_reward_components": "Reward components per step: base_reward, step_penalty, completion_bonus, unreachable_penalty.",
                "step_cost_deltas": "Increase in total tree cost after each action.",
                "total_reward": "Sum of step_rewards for the episode.",
                "total_cost": "Final tree cost after the episode ends.",
                "steps": "Number of actions taken in the episode.",
                "done": "Whether all terminals were connected before the episode ended.",
                "end_reason": "Why the episode ended: completed, unreachable, no_available_terminals, rollout_truncated.",
            },
            "episodes": train_result.diagnostics,
        }
        diagnostics_path = out_dir / "diagnostics.json"
        diagnostics_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

        print(f"Saved checkpoint to: {ckpt_path}")
        print(f"Saved metrics to: {metrics_path}")
        print(f"Saved diagnostics to: {diagnostics_path}")
        log_line(f"train snapshot: checkpoint={ckpt_path} metrics={metrics_path} diagnostics={diagnostics_path}")

    if curriculum_cfg:
        start_terminals = int(curriculum_cfg.get("start_terminals", 5))
        step_terminals = int(curriculum_cfg.get("step_terminals", 5))
        block_episodes = int(curriculum_cfg.get("block_episodes", episodes))
        eval_episodes = int(curriculum_cfg.get("eval_episodes", 5))
        eval_offset = int(curriculum_cfg.get("eval_offset", 100000))
        max_target = int(curriculum_cfg.get("max_terminals", total_terminals))
        current_max = min(start_terminals, max_target, total_terminals)

        curriculum_state = {"max_terminals": current_max, "seed_offset": 0}

        def terminal_sampler(ep_idx: int) -> tuple[list[tuple[int, int]], list[int] | None]:
            return select_terminals(curriculum_state["max_terminals"], ep_idx + curriculum_state["seed_offset"])

        run_pretrain(current_max, eval_offset + 500000)

        all_episode_returns: list[float] = []
        all_episode_costs: list[float] = []
        all_episode_paths: list[list[tuple[tuple[int, int], tuple[int, int]]]] = []
        all_diagnostics: list[dict] = []
        all_policy_losses: list[float] = []
        all_value_losses: list[float] = []
        all_entropies: list[float] = []
        all_approx_kls: list[float] = []
        total_updates = 0

        while True:
            curriculum_state["max_terminals"] = current_max
            log_line(f"curriculum level start: max_terminals={current_max} block_episodes={block_episodes}")
            print(f"Curriculum: training with max_terminals={current_max} for {block_episodes} updates...")
            result = train_simple_ppo(
                env,
                policy,
                episodes=block_episodes,
                lr=lr,
                gamma=gamma,
                steps_per_update=steps_per_update,
                batch_size=batch_size,
                clip_coef=clip_coef,
                entropy_coef=entropy_coef,
                value_coef=value_coef,
                gae_lambda=gae_lambda,
                max_grad_norm=max_grad_norm,
                update_epochs=update_epochs,
                step_penalty=step_penalty,
                completion_bonus=completion_bonus,
                unreachable_penalty=unreachable_penalty,
                terminal_sampler=terminal_sampler,
            )
            total_updates += block_episodes
            all_episode_returns.extend(result.episode_returns)
            all_episode_costs.extend(result.episode_costs)
            all_episode_paths.extend(result.episode_paths)
            all_diagnostics.extend(result.diagnostics)
            all_policy_losses.extend(result.policy_losses)
            all_value_losses.extend(result.value_losses)
            all_entropies.extend(result.entropies)
            all_approx_kls.extend(result.approx_kls)
            curriculum_state["seed_offset"] += 100000
            write_artifacts(
                args.out_dir,
                policy,
                train_cfg,
                TrainResult(
                    episode_returns=all_episode_returns,
                    episode_costs=all_episode_costs,
                    episode_paths=all_episode_paths,
                    diagnostics=all_diagnostics,
                    policy_losses=all_policy_losses,
                    value_losses=all_value_losses,
                    entropies=all_entropies,
                    approx_kls=all_approx_kls,
                    policy=policy,
                ),
                total_updates,
                pretrain_stats,
            )

            if current_max >= max_target or current_max >= total_terminals:
                break

            eval_stats = run_curriculum_eval(current_max, eval_episodes, eval_offset)
            log_line(
                "curriculum eval: max_terminals=%s mean_cost=%s baseline=%s done_rate=%s passes=%s"
                % (
                    current_max,
                    eval_stats["mean_cost"],
                    eval_stats["mean_baseline_cost"],
                    eval_stats["done_rate"],
                    eval_stats["passes_baseline"],
                )
            )
            print(
                "Curriculum eval: max_terminals=%s mean_cost=%s baseline=%s done_rate=%s passes=%s"
                % (
                    current_max,
                    eval_stats["mean_cost"],
                    eval_stats["mean_baseline_cost"],
                    eval_stats["done_rate"],
                    eval_stats["passes_baseline"],
                )
            )
            if not eval_stats["passes_baseline"]:
                break
            current_max = min(current_max + step_terminals, max_target, total_terminals)

        result = TrainResult(
            episode_returns=all_episode_returns,
            episode_costs=all_episode_costs,
            episode_paths=all_episode_paths,
            diagnostics=all_diagnostics,
            policy_losses=all_policy_losses,
            value_losses=all_value_losses,
            entropies=all_entropies,
            approx_kls=all_approx_kls,
            policy=policy,
        )
        episodes = total_updates
    else:
        max_terminals = train_cfg.get("max_terminals")
        terminal_sampler = None
        if max_terminals is not None:
            max_terminals = int(max_terminals)
            if 0 < max_terminals < total_terminals:
                def terminal_sampler(ep_idx: int) -> tuple[list[tuple[int, int]], list[int] | None]:
                    return select_terminals(max_terminals, ep_idx)

        run_pretrain(max_terminals, 200000)

        result = train_simple_ppo(
            env,
            policy,
            episodes=episodes,
            lr=lr,
            gamma=gamma,
            steps_per_update=steps_per_update,
            batch_size=batch_size,
            clip_coef=clip_coef,
            entropy_coef=entropy_coef,
            value_coef=value_coef,
            gae_lambda=gae_lambda,
            max_grad_norm=max_grad_norm,
            update_epochs=update_epochs,
            step_penalty=step_penalty,
            completion_bonus=completion_bonus,
            unreachable_penalty=unreachable_penalty,
            terminal_sampler=terminal_sampler,
        )

    write_artifacts(args.out_dir, policy, train_cfg, result, episodes, pretrain_stats)
    log_line(
        f"train end: checkpoint={args.out_dir / 'policy.pt'} metrics={args.out_dir / 'metrics.json'} diagnostics={args.out_dir / 'diagnostics.json'}"
    )


if __name__ == "__main__":
    main()
