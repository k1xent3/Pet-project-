from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from tqdm.auto import tqdm

from gnn.simple_gcn import SimpleGCN

Coord = Tuple[int, int]


def _class_cost(classes, cls_id: int) -> float:
    entry = classes.get(cls_id)
    if entry is None and not isinstance(cls_id, str):
        entry = classes.get(str(cls_id))
    if entry is None:
        raise KeyError(f"Class id {cls_id} missing in classes table")
    return float(entry.get("cost") if isinstance(entry, dict) else entry)


@dataclass
class TrainResult:
    episode_returns: List[float]
    episode_costs: List[float]
    episode_paths: List[List[Tuple[Coord, Coord]]]
    diagnostics: List[dict]
    policy_losses: List[float]
    value_losses: List[float]
    entropies: List[float]
    approx_kls: List[float]
    policy: "GCNTerminalPolicy"


class GCNTerminalPolicy(nn.Module):
    """GCN policy over graph observation with terminal/value heads."""

    def __init__(self, hidden_dim: int = 16) -> None:
        super().__init__()
        self.gcn = SimpleGCN(in_dim=9, hidden_dim=hidden_dim, out_dim=hidden_dim)
        self.terminal_head = nn.Linear(hidden_dim, 1)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, graph_obs: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(graph_obs["node_features"], dtype=torch.float32)
        edge_index = torch.tensor(graph_obs["edge_index"], dtype=torch.long)
        h = self.gcn(x, edge_index)
        term_logits = self.terminal_head(h).squeeze(-1)
        root_idx = int(graph_obs.get("root_index", 0))
        value = self.value_head(h[root_idx]).squeeze(-1)
        return term_logits, value


def _mask_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logits_adj = logits.clone()
    logits_adj[~mask] = -1e9
    return logits_adj


def _connected_action_mask(env) -> torch.Tensor:
    available = torch.ones(len(env.terminals), dtype=torch.bool)
    for idx, term in enumerate(env.terminals):
        if term in env.state.connected_terminals:
            available[idx] = False
    return available


def train_simple_ppo(
    env,
    policy: GCNTerminalPolicy,
    episodes: int = 50,
    gamma: float = 0.99,
    lr: float = 1e-2,
    steps_per_update: int = 64,
    batch_size: int = 32,
    clip_coef: float = 0.2,
    entropy_coef: float = 0.01,
    value_coef: float = 0.5,
    gae_lambda: float = 0.95,
    max_grad_norm: float = 0.5,
    update_epochs: int = 4,
    step_penalty: float = 0.0,
    completion_bonus: float = 0.0,
    unreachable_penalty: float = 0.0,
    terminal_sampler: Callable[[int], tuple[list[Coord], list[int] | None]] | None = None,
) -> TrainResult:
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    episode_returns: List[float] = []
    episode_costs: List[float] = []
    episode_paths: List[List[Tuple[Coord, Coord]]] = []
    diagnostics: List[dict] = []
    policy_losses: List[float] = []
    value_losses: List[float] = []
    entropies: List[float] = []
    approx_kls: List[float] = []

    episode_counter = 0
    pbar = tqdm(range(episodes), desc="Training", unit="update")
    for _ in pbar:
        episode_terminal_ids: list[int] | None = None

        def set_episode_terminals() -> None:
            nonlocal episode_terminal_ids
            if terminal_sampler is not None:
                episode_terminals, episode_terminal_ids = terminal_sampler(episode_counter)
                env.set_terminals(episode_terminals)

        set_episode_terminals()
        obs = env.reset()
        del obs

        term_actions: List[int] = []
        logprobs: List[float] = []
        values: List[float] = []
        rewards: List[float] = []
        dones: List[float] = []
        graph_obs_list: List[dict] = []
        term_masks_list: List[torch.Tensor] = []

        episode_diag = {
            "episode_terminals": list(env.terminals),
            "episode_terminal_ids": list(episode_terminal_ids) if episode_terminal_ids is not None else None,
            "terminal_indices": [],
            "terminal_coords": [],
            "step_rewards": [],
            "step_cost_deltas": [],
            "step_reward_components": [],
            "end_reason": None,
        }
        episode_return = 0.0
        last_episode_return: float | None = None
        last_episode_cost: float | None = None
        completed_in_update = 0

        for _ in range(steps_per_update):
            graph_obs = env.graph_obs()
            term_logits, value = policy(graph_obs)
            term_mask = torch.tensor(graph_obs["terminal_mask"], dtype=torch.bool)
            term_index_map = torch.tensor(graph_obs["terminal_indices"], dtype=torch.long)

            if not bool(term_mask.any()):
                done = True
                rewards.append(0.0)
                dones.append(1.0)
                values.append(float(value.item()))
                logprobs.append(0.0)
                term_actions.append(0)
                graph_obs_list.append(graph_obs)
                term_masks_list.append(term_mask)
                episode_returns.append(episode_return)
                episode_costs.append(float(env.state.cost))
                last_episode_return = float(episode_return)
                last_episode_cost = float(env.state.cost)
                completed_in_update += 1
                episode_diag["end_reason"] = "no_available_terminals"
                diagnostics.append(
                    {
                        **episode_diag,
                        "total_reward": float(episode_return),
                        "total_cost": float(env.state.cost),
                        "steps": len(episode_diag["step_rewards"]),
                        "done": True,
                    }
                )
                edges_coords: List[Tuple[Coord, Coord]] = []
                for u, v in sorted(env.state.active_edges):
                    u_coord = (env.graph.nodes[u]["x"], env.graph.nodes[u]["y"])
                    v_coord = (env.graph.nodes[v]["x"], env.graph.nodes[v]["y"])
                    edges_coords.append((u_coord, v_coord))
                episode_paths.append(edges_coords)
                episode_return = 0.0
                episode_counter += 1
                set_episode_terminals()
                episode_diag = {
                    "episode_terminals": list(env.terminals),
                    "episode_terminal_ids": list(episode_terminal_ids) if episode_terminal_ids is not None else None,
                    "terminal_indices": [],
                    "terminal_coords": [],
                    "step_rewards": [],
                    "step_cost_deltas": [],
                    "step_reward_components": [],
                    "end_reason": None,
                }
                env.reset()
                continue

            term_logits_adj = _mask_logits(term_logits, term_mask)
            term_dist = Categorical(logits=term_logits_adj)
            term_action = term_dist.sample()
            logprob = term_dist.log_prob(term_action)

            term_idx = int(term_index_map[term_action].item())
            if term_idx < 0:
                raise ValueError("Sampled invalid terminal index from masks")

            prev_cost = float(env.state.cost)
            _, reward, done, info = env.step(term_idx)
            cost_delta = float(env.state.cost) - prev_cost
            reward_components = {
                "base_reward": float(reward),
                "step_penalty": float(step_penalty) if step_penalty != 0.0 else 0.0,
                "completion_bonus": float(completion_bonus) if done and completion_bonus != 0.0 else 0.0,
                "unreachable_penalty": float(unreachable_penalty)
                if info.get("reason") == "unreachable" and unreachable_penalty != 0.0
                else 0.0,
            }
            if step_penalty != 0.0:
                reward += step_penalty
            if done and completion_bonus != 0.0:
                reward += completion_bonus
            if info.get("reason") == "unreachable" and unreachable_penalty != 0.0:
                reward += unreachable_penalty

            term_actions.append(int(term_action.item()))
            logprobs.append(float(logprob.item()))
            values.append(float(value.item()))
            rewards.append(float(reward))
            dones.append(1.0 if done else 0.0)
            graph_obs_list.append(graph_obs)
            term_masks_list.append(term_mask)

            episode_diag["terminal_indices"].append(int(term_idx))
            episode_diag["terminal_coords"].append(tuple(env.terminals[term_idx]))
            episode_diag["step_rewards"].append(float(reward))
            episode_diag["step_cost_deltas"].append(float(cost_delta))
            episode_diag["step_reward_components"].append(reward_components)
            episode_return += reward

            if done:
                episode_returns.append(episode_return)
                episode_costs.append(float(env.state.cost))
                last_episode_return = float(episode_return)
                last_episode_cost = float(env.state.cost)
                completed_in_update += 1
                episode_diag["end_reason"] = info.get("reason") or "completed"
                diagnostics.append(
                    {
                        **episode_diag,
                        "total_reward": float(episode_return),
                        "total_cost": float(env.state.cost),
                        "steps": len(episode_diag["step_rewards"]),
                        "done": True,
                    }
                )
                edges_coords = []
                for u, v in sorted(env.state.active_edges):
                    u_coord = (env.graph.nodes[u]["x"], env.graph.nodes[u]["y"])
                    v_coord = (env.graph.nodes[v]["x"], env.graph.nodes[v]["y"])
                    edges_coords.append((u_coord, v_coord))
                episode_paths.append(edges_coords)
                episode_return = 0.0
                episode_counter += 1
                set_episode_terminals()
                episode_diag = {
                    "episode_terminals": list(env.terminals),
                    "episode_terminal_ids": list(episode_terminal_ids) if episode_terminal_ids is not None else None,
                    "terminal_indices": [],
                    "terminal_coords": [],
                    "step_rewards": [],
                    "step_cost_deltas": [],
                    "step_reward_components": [],
                    "end_reason": None,
                }
                env.reset()

        if episode_return != 0.0:
            episode_returns.append(episode_return)
            episode_costs.append(float(env.state.cost))
            last_episode_return = float(episode_return)
            last_episode_cost = float(env.state.cost)
            episode_diag["end_reason"] = "rollout_truncated"
            diagnostics.append(
                {
                    **episode_diag,
                    "total_reward": float(episode_return),
                    "total_cost": float(env.state.cost),
                    "steps": len(episode_diag["step_rewards"]),
                    "done": False,
                }
            )
            edges_coords = []
            for u, v in sorted(env.state.active_edges):
                u_coord = (env.graph.nodes[u]["x"], env.graph.nodes[u]["y"])
                v_coord = (env.graph.nodes[v]["x"], env.graph.nodes[v]["y"])
                edges_coords.append((u_coord, v_coord))
            episode_paths.append(edges_coords)

        pbar.set_postfix(
            {
                "eps": completed_in_update,
                "last_ret": f"{last_episode_return:.2f}" if last_episode_return is not None else "n/a",
                "last_cost": f"{last_episode_cost:.2f}" if last_episode_cost is not None else "n/a",
            }
        )

        rewards_t = torch.tensor(rewards, dtype=torch.float32)
        values_t = torch.tensor(values, dtype=torch.float32)
        dones_t = torch.tensor(dones, dtype=torch.float32)

        if dones and dones[-1] == 1.0:
            last_value = 0.0
        else:
            with torch.no_grad():
                last_obs = env.graph_obs()
                _, last_value_t = policy(last_obs)
                last_value = float(last_value_t.item())

        advantages = torch.zeros_like(rewards_t)
        last_gae = 0.0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_nonterminal = 1.0 - dones_t[t]
                next_value = last_value
            else:
                next_nonterminal = 1.0 - dones_t[t + 1]
                next_value = values_t[t + 1]
            delta = rewards_t[t] + gamma * next_value * next_nonterminal - values_t[t]
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            advantages[t] = last_gae

        returns = advantages + values_t
        adv_mean = advantages.mean()
        adv_std = advantages.std().clamp(min=1e-8)
        advantages = (advantages - adv_mean) / adv_std

        term_actions_t = torch.tensor(term_actions, dtype=torch.long)
        old_logprobs_t = torch.tensor(logprobs, dtype=torch.float32)

        policy_loss_accum = 0.0
        value_loss_accum = 0.0
        entropy_accum = 0.0
        kl_accum = 0.0
        batches = 0

        inds = np.arange(len(rewards))
        for _ in range(update_epochs):
            np.random.shuffle(inds)
            for start in range(0, len(inds), batch_size):
                mb_inds = inds[start : start + batch_size]
                if len(mb_inds) == 0:
                    continue

                new_logprobs_list = []
                entropy_list = []
                value_list = []

                for idx in mb_inds:
                    obs = graph_obs_list[idx]
                    term_logits, value = policy(obs)
                    term_mask = term_masks_list[idx]
                    term_logits = _mask_logits(term_logits, term_mask)
                    term_dist = Categorical(logits=term_logits)

                    term_action = term_actions_t[idx]
                    new_logprob = term_dist.log_prob(term_action)
                    entropy = term_dist.entropy()

                    new_logprobs_list.append(new_logprob)
                    entropy_list.append(entropy)
                    value_list.append(value)

                new_logprob = torch.stack(new_logprobs_list)
                entropy = torch.stack(entropy_list).mean()
                value_batch = torch.stack(value_list).squeeze(-1)

                ratio = (new_logprob - old_logprobs_t[mb_inds]).exp()
                adv_batch = advantages[mb_inds]
                surr1 = ratio * adv_batch
                surr2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * adv_batch
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = F.mse_loss(value_batch, returns[mb_inds])
                loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                optimizer.step()

                approx_kl = (old_logprobs_t[mb_inds] - new_logprob).mean().item()

                policy_loss_accum += float(policy_loss.item())
                value_loss_accum += float(value_loss.item())
                entropy_accum += float(entropy.item())
                kl_accum += float(approx_kl)
                batches += 1

        if batches > 0:
            policy_losses.append(policy_loss_accum / batches)
            value_losses.append(value_loss_accum / batches)
            entropies.append(entropy_accum / batches)
            approx_kls.append(kl_accum / batches)
        else:
            policy_losses.append(0.0)
            value_losses.append(0.0)
            entropies.append(0.0)
            approx_kls.append(0.0)

    return TrainResult(
        episode_returns=episode_returns,
        episode_costs=episode_costs,
        episode_paths=episode_paths,
        diagnostics=diagnostics,
        policy_losses=policy_losses,
        value_losses=value_losses,
        entropies=entropies,
        approx_kls=approx_kls,
        policy=policy,
    )
