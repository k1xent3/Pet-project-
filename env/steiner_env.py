from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from graph import build_a_star_cache, mask_to_graph, shortest_path_to_any

Coord = Tuple[int, int]  # (x, y)
Edge = Tuple[int, int]


@dataclass
class SteinerEnvState:
    """Минимальное состояние среды."""

    active_edges: Set[Edge] = field(default_factory=set)
    connected_terminals: Set[Coord] = field(default_factory=set)
    remaining_terminals: List[Coord] = field(default_factory=list)
    cost: float = 0.0


class SteinerEnv:
    """
    Упрощённая Gym-like среда для поэтапного подключения терминалов к корню.

    - Шаг = проложить путь A* от любого уже подключённого узла (корень) к целевому
      терминалу, добавить новые рёбра в активное дерево.
    - Награда = -ΔDP, где DP ≈ суммарная стоимость активных рёбер (KISS).
    """

    def __init__(
        self,
        mask: np.ndarray,
        classes: Dict[int, Dict[str, Any]],
        root: Coord,
        terminals: Sequence[Coord],
        connectivity: int = 4,
    ) -> None:
        self.mask = np.asarray(mask)
        self.classes = classes
        self.root = root
        self.terminals = list(terminals)
        self.connectivity = connectivity

        self.graph = mask_to_graph(
            self.mask,
            self.classes,
            connectivity=connectivity,
            root=self.root,
            terminals=self.terminals,
        )
        self._astar_cache = build_a_star_cache(self.mask, self.classes)
        self.walkable_mask = self.graph.walkable_mask
        # Быстрый lookup: (x, y) -> (node_id, terrain_cost)
        self._coord_to_node: Dict[Coord, Tuple[int, float]] = {}
        for node in self.graph.nodes:
            coord = (node["x"], node["y"])
            self._coord_to_node[coord] = (node["id"], float(node["terrain_cost"]))

        self._validate_positions()
        self._root_distances = self._grid_distances([self.root])
        self.state = SteinerEnvState()
        self.reset()

    def _validate_positions(self) -> None:
        h, w = self.mask.shape

        def ensure_walkable(c: Coord, name: str) -> None:
            x, y = c
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError(f"{name} {c} is outside mask bounds {w}x{h}")
            if not self.walkable_mask[y, x]:
                raise ValueError(f"{name} {c} lies on a forbidden or unknown cell")

        ensure_walkable(self.root, "root")
        for t in self.terminals:
            ensure_walkable(t, "terminal")

    def set_terminals(self, terminals: Sequence[Coord]) -> None:
        h, w = self.mask.shape

        def ensure_walkable(c: Coord) -> None:
            x, y = c
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError(f"terminal {c} is outside mask bounds {w}x{h}")
            if not self.walkable_mask[y, x]:
                raise ValueError(f"terminal {c} lies on a forbidden or unknown cell")

        new_terminals = [tuple(t) for t in terminals]
        for t in new_terminals:
            ensure_walkable(t)
        self.terminals = new_terminals

    def reset(self) -> Dict[str, object]:
        """Сброс состояния."""
        self.state = SteinerEnvState(
            active_edges=set(),
            connected_terminals=set(),
            remaining_terminals=list(self.terminals),
            cost=0.0,
        )
        return self._obs()

    def _edge_cost(self, u: Coord, v: Coord) -> float:
        cu = self._coord_to_node[u][1]
        cv = self._coord_to_node[v][1]
        return (cu + cv) / 2.0

    def _add_path(self, path: List[Coord]) -> float:
        """
        Добавить путь в активное дерево.
        Возвращает добавленную стоимость (учитывает только новые рёбра).
        """
        added_cost = 0.0
        for a, b in zip(path[:-1], path[1:]):
            u = self._coord_to_node[a][0]
            v = self._coord_to_node[b][0]
            edge = (min(u, v), max(u, v))
            if edge in self.state.active_edges:
                continue
            self.state.active_edges.add(edge)
            added_cost += self._edge_cost(a, b)
        return added_cost

    def _connected_coords(self) -> Iterable[Coord]:
        """Координаты узлов, уже входящих в дерево (корень + концы активных рёбер)."""
        if not self.state.active_edges:
            yield self.root
            return
        seen: Set[int] = set()
        for u, v in self.state.active_edges:
            if u not in seen:
                yield self.graph.nodes[u]["x"], self.graph.nodes[u]["y"]
                seen.add(u)
            if v not in seen:
                yield self.graph.nodes[v]["x"], self.graph.nodes[v]["y"]
                seen.add(v)
        yield self.root

    def _connected_coords_list(self) -> List[Coord]:
        coords = list(self._connected_coords())
        if not coords:
            return [self.root]
        root = self.root
        rest = sorted({c for c in coords if c != root}, key=lambda c: (c[1], c[0]))
        return [root] + rest

    def _terrain_cost(self, coord: Coord) -> float:
        x, y = coord
        cls_id = int(self.mask[y, x])
        entry = self.classes.get(cls_id)
        if entry is None and not isinstance(cls_id, str):
            entry = self.classes.get(str(cls_id))
        if entry is None:
            raise KeyError(f"Class id {cls_id} missing in classes table")
        return float(entry.get("cost") if isinstance(entry, dict) else entry)

    def _grid_distances(self, starts: Iterable[Coord]) -> np.ndarray:
        h, w = self.mask.shape
        dist = np.full((h, w), np.inf, dtype=np.float32)
        q: deque[Coord] = deque()
        for x, y in starts:
            if 0 <= x < w and 0 <= y < h and self.walkable_mask[y, x]:
                dist[y, x] = 0.0
                q.append((x, y))

        if self.connectivity == 8:
            offsets = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        else:
            offsets = [(1, 0), (-1, 0), (0, 1), (0, -1)]

        while q:
            x, y = q.popleft()
            base = dist[y, x]
            for dx, dy in offsets:
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= w or ny < 0 or ny >= h:
                    continue
                if not self.walkable_mask[ny, nx]:
                    continue
                if dist[ny, nx] > base + 1.0:
                    dist[ny, nx] = base + 1.0
                    q.append((nx, ny))
        return dist

    def graph_obs(self) -> Dict[str, object]:
        """
        Build a graph observation:
        - nodes: root + connected nodes + all terminals (deduped)
        - features: [x_norm, y_norm, terrain_cost, is_root, is_connected, is_term_connected, is_term_free]
        - edges: grid adjacency among included nodes
        - masks: terminal_mask, start_mask
        """
        h, w = self.mask.shape
        root = self.root
        connected_set = set(self._connected_coords())
        connected_set.add(root)
        terminal_set = set(self.terminals)
        term_connected = set(self.state.connected_terminals)

        node_coords: List[Coord] = []
        terminal_indices: List[int] = []
        start_indices: List[int] = []
        seen: Set[Coord] = set()

        def add_coord(c: Coord) -> None:
            if c in seen:
                return
            seen.add(c)
            node_coords.append(c)

        add_coord(root)
        for c in sorted(connected_set - {root}, key=lambda c: (c[1], c[0])):
            add_coord(c)
        for c in self.terminals:
            add_coord(c)

        features: List[List[float]] = []
        terminal_mask: List[bool] = []
        start_mask: List[bool] = []

        coord_to_terminal_idx = {t: i for i, t in enumerate(self.terminals)}
        connected_list = self._connected_coords_list()
        coord_to_start_idx = {c: i for i, c in enumerate(connected_list)}

        term_distances = self._grid_distances(self.terminals) if self.terminals else np.full(self.mask.shape, np.inf)
        max_norm = float(max(h, w) - 1) if max(h, w) > 1 else 1.0
        for (x, y) in node_coords:
            x_norm = x / (w - 1) if w > 1 else 0.0
            y_norm = y / (h - 1) if h > 1 else 0.0
            terrain_cost = self._terrain_cost((x, y))
            dist_root = float(self._root_distances[y, x])
            dist_term = float(term_distances[y, x])
            if not np.isfinite(dist_root):
                dist_root = max_norm
            if not np.isfinite(dist_term):
                dist_term = max_norm
            dist_root_norm = min(dist_root, max_norm) / max_norm
            dist_term_norm = min(dist_term, max_norm) / max_norm
            is_root = 1.0 if (x, y) == root else 0.0
            is_connected = 1.0 if (x, y) in connected_set else 0.0
            is_term_connected = 1.0 if (x, y) in term_connected else 0.0
            is_term_free = 1.0 if (x, y) in terminal_set and (x, y) not in term_connected else 0.0
            features.append(
                [
                    float(x_norm),
                    float(y_norm),
                    float(terrain_cost),
                    float(dist_root_norm),
                    float(dist_term_norm),
                    is_root,
                    is_connected,
                    is_term_connected,
                    is_term_free,
                ]
            )
            terminal_mask.append(is_term_free > 0.0)
            start_mask.append(is_connected > 0.0)
            terminal_indices.append(coord_to_terminal_idx.get((x, y), -1))
            start_indices.append(coord_to_start_idx.get((x, y), -1))

        coord_to_node_idx = {c: i for i, c in enumerate(node_coords)}
        edges: List[Tuple[int, int]] = []
        if self.connectivity == 8:
            offsets = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        else:
            offsets = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        for (x, y), src_idx in coord_to_node_idx.items():
            for dx, dy in offsets:
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= w or ny < 0 or ny >= h:
                    continue
                dst_idx = coord_to_node_idx.get((nx, ny))
                if dst_idx is None:
                    continue
                edges.append((src_idx, dst_idx))

        edge_index = np.array(edges, dtype=np.int64).T if edges else np.zeros((2, 0), dtype=np.int64)

        return {
            "node_coords": node_coords,
            "node_features": np.asarray(features, dtype=np.float32),
            "edge_index": edge_index,
            "terminal_mask": np.asarray(terminal_mask, dtype=bool),
            "start_mask": np.asarray(start_mask, dtype=bool),
            "terminal_indices": np.asarray(terminal_indices, dtype=np.int32),
            "start_indices": np.asarray(start_indices, dtype=np.int32),
            "root_index": 0,
        }

    def step(self, action_terminal_idx: int, start_node_idx: int | None = None) -> Tuple[Dict[str, object], float, bool, Dict[str, object]]:
        """
        Подключить терминал по индексу в списке terminals.
        Возвращает (obs, reward, done, info).
        """
        if action_terminal_idx < 0 or action_terminal_idx >= len(self.terminals):
            raise IndexError("Некорректный индекс терминала")
        connected = self._connected_coords_list()
        if start_node_idx is not None and (start_node_idx < 0 or start_node_idx >= len(connected)):
            raise IndexError("Invalid start index in tree")

        target = self.terminals[action_terminal_idx]
        starts = connected if start_node_idx is None else [connected[start_node_idx]]
        for coord, name in ((starts[0], "start"), (target, "target")):
            x, y = coord
            if not self.walkable_mask[y, x]:
                raise ValueError(f"{name} {coord} lies on a forbidden or unknown cell")
        if target in self.state.connected_terminals:
            # Ничего не меняем, лёгкий штраф.
            return self._obs(), -0.1, self._is_done(), {"reason": "already_connected"}

        # Проложить путь от выбранного стартового узла.
        best_path, best_cost = shortest_path_to_any(
            self.mask,
            self.classes,
            starts,
            target,
            connectivity=self.connectivity,
            cache=self._astar_cache,
        )
        if best_path is None or best_cost is None:
            info = {"reason": "unreachable"}
            return self._obs(), -1.0, True, info

        prev_cost = self.state.cost
        delta = self._add_path(best_path)
        self.state.cost += delta
        self.state.connected_terminals.add(target)
        if target in self.state.remaining_terminals:
            self.state.remaining_terminals.remove(target)

        reward = -(self.state.cost - prev_cost)
        done = self._is_done()
        return self._obs(), reward, done, {}

    def _is_done(self) -> bool:
        return len(self.state.connected_terminals) == len(self.terminals)

    def _obs(self) -> Dict[str, object]:
        return {
            "active_edges": list(self.state.active_edges),
            "cost": self.state.cost,
            "connected_terminals": list(self.state.connected_terminals),
            "remaining_terminals": list(self.state.remaining_terminals),
            "graph_obs": self.graph_obs(),
        }
