from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch

from env.steiner_env import SteinerEnv
from graph import build_a_star_cache, shortest_path_to_any

Coord = Tuple[int, int]

def _edges_from_env(env: SteinerEnv) -> List[Tuple[Coord, Coord]]:
    edges_coords: List[Tuple[Coord, Coord]] = []
    for u, v in sorted(env.state.active_edges):
        u_coord = (env.graph.nodes[u]["x"], env.graph.nodes[u]["y"])
        v_coord = (env.graph.nodes[v]["x"], env.graph.nodes[v]["y"])
        edges_coords.append((u_coord, v_coord))
    return edges_coords

def _manhattan(a: Coord, b: Coord) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def _limit_terminals(terms: List[Coord], connected: List[Coord], max_terms: int | None) -> List[Coord]:
    if max_terms is None or max_terms <= 0 or len(terms) <= max_terms:
        return terms
    scored = []
    for term in terms:
        dist = min(_manhattan(term, c) for c in connected)
        scored.append((dist, term))
    scored.sort(key=lambda x: (x[0], x[1][1], x[1][0]))
    return [t for _, t in scored[:max_terms]]

def _limit_starts(connected: List[Coord], term: Coord, max_starts: int | None) -> List[Coord]:
    if max_starts is None or max_starts <= 0 or len(connected) <= max_starts:
        return connected
    root = connected[0] if connected else None
    scored = [( _manhattan(c, term), c) for c in connected]
    scored.sort(key=lambda x: (x[0], x[1][1], x[1][0]))
    limited = [c for _, c in scored[:max_starts]]
    if root is not None and root not in limited:
        limited[-1] = root
    return limited

def greedy_policy_episode(env: SteinerEnv, policy, max_steps: int | None = None) -> Dict[str, Any]:
    env.reset()
    total_reward = 0.0
    max_steps = max_steps or max(1, len(env.terminals) * 3)
    done = False
    last_info: Dict[str, Any] = {}
    for _ in range(max_steps):
        graph_obs = env.graph_obs()
        term_logits, _ = policy(graph_obs)
        term_mask = torch.tensor(graph_obs["terminal_mask"], dtype=torch.bool)
        logits_adj = term_logits.clone()
        logits_adj[~term_mask] = -1e9
        if torch.all(logits_adj == -1e9):
            done = len(env.state.connected_terminals) == len(env.terminals)
            break
        term_action = int(torch.argmax(logits_adj).item())
        term_idx = int(graph_obs["terminal_indices"][term_action])
        if term_idx < 0:
            raise ValueError("Invalid terminal index from graph_obs")
        _, reward, done, info = env.step(term_idx)
        total_reward += reward
        last_info = info
        if done:
            break

    return {
        "reward": total_reward,
        "cost": float(env.state.cost),
        "done": bool(done),
        "info": last_info,
        "path": _edges_from_env(env),
    }

def greedy_a_star_baseline(
    mask,
    classes,
    root: Coord,
    terminals: List[Coord],
    connectivity: int = 4,
    max_steps: int | None = None,
) -> Dict[str, Any]:
    env = SteinerEnv(mask, classes, root=root, terminals=terminals, connectivity=connectivity)
    return greedy_a_star_episode(env, max_steps=max_steps)

def greedy_a_star_episode(
    env: SteinerEnv,
    max_steps: int | None = None,
    verbose: bool = False,
    log_every_start: int | None = None,
    max_starts_per_term: int | None = None,
    max_terminals: int | None = None,
) -> Dict[str, Any]:
    env.reset()
    total_reward = 0.0
    max_steps = max_steps or max(1, len(env.terminals) * 3)
    done = False
    last_info: Dict[str, Any] = {}
    cost_cache: Dict[Tuple[Coord, Coord], float] = {}
    a_star_cache = getattr(env, "_astar_cache", None)
    if a_star_cache is None:
        a_star_cache = build_a_star_cache(env.mask, env.classes)
    for step_idx in range(max_steps):
        if verbose:
            remaining = len(env.terminals) - len(env.state.connected_terminals)
            print(f"Baseline step {step_idx + 1}/{max_steps}: remaining_terminals={remaining}")
        if len(env.state.connected_terminals) == len(env.terminals):
            done = True
            break
        best_idx = None
        best_start_coord: Coord | None = None
        best_cost = float("inf")
        connected = env._connected_coords_list()
        remaining_terms = [t for t in env.terminals if t not in env.state.connected_terminals]
        remaining_terms = _limit_terminals(remaining_terms, connected, max_terminals)
        total_terms = len(remaining_terms)
        for term_pos, term in enumerate(remaining_terms, start=1):
            if verbose:
                print(f"  terminal {term_pos}/{total_terms}")
            idx = env.terminals.index(term)
            if term in env.state.connected_terminals:
                continue
            limited_starts = _limit_starts(connected, term, max_starts_per_term)
            for start_idx, start_coord in enumerate(limited_starts, start=1):
                if verbose and log_every_start and start_idx % log_every_start == 0:
                    print(f"    start {start_idx}/{len(limited_starts)}")
                cache_key = (start_coord, term)
                cost = cost_cache.get(cache_key)
                if cost is None:
                    _, cost = shortest_path_to_any(
                        env.mask,
                        env.classes,
                        [start_coord],
                        term,
                        connectivity=env.connectivity,
                        cache=a_star_cache,
                    )
                    if cost is not None:
                        cost_cache[cache_key] = cost
                if cost is None:
                    continue
                if cost < best_cost:
                    best_cost = cost
                    best_idx = idx
                    best_start_coord = start_coord
        if best_idx is None or best_start_coord is None:
            last_info = {"reason": "unreachable"}
            done = True
            break
        connected_now = env._connected_coords_list()
        try:
            start_idx = connected_now.index(best_start_coord)
        except ValueError:
            start_idx = 0
        _, reward, done, info = env.step(best_idx, start_idx)
        total_reward += reward
        last_info = info
        if done:
            break

    return {
        "reward": total_reward,
        "cost": float(env.state.cost),
        "done": bool(done),
        "info": last_info,
        "path": _edges_from_env(env),
    }


def greedy_a_star_trace(
    env: SteinerEnv,
    max_steps: int | None = None,
    max_starts_per_term: int | None = None,
    max_terminals: int | None = None,
) -> List[Tuple[Dict[str, Any], int]]:
    """
    Return a list of (graph_obs, terminal_idx) chosen by the greedy A* policy.
    Useful for imitation learning warm-start.
    """
    env.reset()
    max_steps = max_steps or max(1, len(env.terminals) * 3)
    trace: List[Tuple[Dict[str, Any], int]] = []
    a_star_cache = getattr(env, "_astar_cache", None)
    if a_star_cache is None:
        a_star_cache = build_a_star_cache(env.mask, env.classes)
    for _ in range(max_steps):
        if len(env.state.connected_terminals) == len(env.terminals):
            break
        best_idx = None
        best_start_idx = None
        best_cost = float("inf")
        connected = env._connected_coords_list()
        remaining_terms = [t for t in env.terminals if t not in env.state.connected_terminals]
        remaining_terms = _limit_terminals(remaining_terms, connected, max_terminals)
        for term in remaining_terms:
            idx = env.terminals.index(term)
            if term in env.state.connected_terminals:
                continue
            limited_starts = _limit_starts(connected, term, max_starts_per_term)
            for start_idx, start_coord in enumerate(limited_starts):
                _, cost = shortest_path_to_any(
                    env.mask,
                    env.classes,
                    [start_coord],
                    term,
                    connectivity=env.connectivity,
                    cache=a_star_cache,
                )
                if cost is None:
                    continue
                if cost < best_cost:
                    best_cost = cost
                    best_idx = idx
                    best_start_idx = start_idx - 1
        if best_idx is None or best_start_idx is None:
            break
        trace.append((env.graph_obs(), int(best_idx)))
        _, _, done, _ = env.step(best_idx, best_start_idx)
        if done:
            break
    return trace
