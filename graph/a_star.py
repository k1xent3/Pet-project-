from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .common import parse_class_table


@dataclass(frozen=True)
class AStarCache:
    grid: np.ndarray
    class_costs: Dict[int, float]
    forbidden: set[int]
    walkable_mask: np.ndarray
    min_cost: float


def build_a_star_cache(mask: np.ndarray, classes: Dict[int, Dict[str, Any]]) -> AStarCache:
    grid = np.asarray(mask, dtype=np.int32)
    if grid.ndim != 2:
        raise ValueError(f"Mask must be 2D, got shape {grid.shape}")
    class_costs, forbidden = parse_class_table(classes)
    min_cost = min(class_costs.values())
    walkable_mask = _build_walkable_mask(grid, class_costs, forbidden)
    return AStarCache(
        grid=grid,
        class_costs=class_costs,
        forbidden=forbidden,
        walkable_mask=walkable_mask,
        min_cost=min_cost,
    )


Coord = Tuple[int, int]  # (x, y)


def _neighbors(x: int, y: int, w: int, h: int, connectivity: int) -> Iterable[Coord]:
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if connectivity == 8:
        dirs += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for dx, dy in dirs:
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h:
            yield nx, ny


def _heuristic(a: Coord, b: Coord, min_cost: float) -> float:
    # Manhattan distance scaled by cheapest terrain; admissible for 4/8 grid moves.
    return (abs(a[0] - b[0]) + abs(a[1] - b[1])) * min_cost


def _build_walkable_mask(grid: np.ndarray, class_costs: Dict[int, float], forbidden: set[int]) -> np.ndarray:
    unknown_mask = ~np.isin(grid, list(class_costs.keys()))
    if unknown_mask.any():
        unknown_values = np.unique(grid[unknown_mask])
        raise ValueError(f"Mask contains class ids missing in classes table: {unknown_values.tolist()}")
    forbidden_mask = np.isin(grid, list(forbidden)) if forbidden else np.zeros_like(grid, dtype=bool)
    return ~forbidden_mask


def _ensure_walkable(coord: Coord, w: int, h: int, walkable_mask: np.ndarray, label: str) -> None:
    x, y = coord
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError(f"{label} {coord} is outside mask bounds {w}x{h}")
    if not walkable_mask[y, x]:
        raise ValueError(f"{label} {coord} is not walkable (forbidden or unknown class)")


def a_star_on_mask(
    mask: np.ndarray,
    classes: Dict[int, Dict[str, Any]],
    start: Coord,
    goal: Coord,
    connectivity: int = 4,
    cache: Optional[AStarCache] = None,
) -> Tuple[Optional[List[Coord]], Optional[float]]:
    """
    A* поиск пути по маске классов.

    Возвращает (path, total_cost), где path включает start и goal.
    Если путь недоступен, возвращает (None, None).
    Стоимость перехода между клетками = среднее terrain_cost клеток.
    """
    if cache is None:
        cache = build_a_star_cache(mask, classes)
    grid = cache.grid
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 или 8")

    h, w = grid.shape
    sx, sy = start
    gx, gy = goal
    if not (0 <= sx < w and 0 <= sy < h and 0 <= gx < w and 0 <= gy < h):
        raise ValueError("Start/goal вне границ маски")

    class_costs = cache.class_costs
    min_cost = cache.min_cost
    walkable_mask = cache.walkable_mask

    _ensure_walkable(start, w, h, walkable_mask, "start")
    _ensure_walkable(goal, w, h, walkable_mask, "goal")

    open_heap: List[Tuple[float, Coord]] = []
    heapq.heappush(open_heap, (0.0, start))
    g_cost = {start: 0.0}
    came_from: Dict[Coord, Coord] = {}

    while open_heap:
        _, current = heapq.heappop(open_heap)
        if current == goal:
            # Восстановить путь
            path: List[Coord] = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path, g_cost[goal]

        cx, cy = current
        for nx, ny in _neighbors(cx, cy, w, h, connectivity):
            if not walkable_mask[ny, nx]:
                continue
            cid_u = int(grid[cy, cx])
            cid_v = int(grid[ny, nx])
            edge_cost = (class_costs[cid_u] + class_costs[cid_v]) / 2.0
            tentative_g = g_cost[current] + edge_cost
            if tentative_g < g_cost.get((nx, ny), float("inf")):
                came_from[(nx, ny)] = current
                g_cost[(nx, ny)] = tentative_g
                f_score = tentative_g + _heuristic((nx, ny), goal, min_cost)
                heapq.heappush(open_heap, (f_score, (nx, ny)))

    return None, None


def shortest_path_to_any(
    mask: np.ndarray,
    classes: Dict[int, Dict[str, Any]],
    starts: Iterable[Coord],
    goal: Coord,
    connectivity: int = 4,
    cache: Optional[AStarCache] = None,
) -> Tuple[Optional[List[Coord]], Optional[float]]:
    """
    Multi-source A* search: find the cheapest path from any start in `starts` to `goal`.
    Returns (path, total_cost) or (None, None) if unreachable.
    """
    if cache is None:
        cache = build_a_star_cache(mask, classes)
    grid = cache.grid
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8")

    h, w = grid.shape
    gx, gy = goal
    if not (0 <= gx < w and 0 <= gy < h):
        raise ValueError("Goal coordinate is outside the mask")

    class_costs = cache.class_costs
    min_cost = cache.min_cost
    walkable_mask = cache.walkable_mask

    _ensure_walkable(goal, w, h, walkable_mask, "goal")

    valid_starts: list[Coord] = []
    for start in starts:
        sx, sy = start
        _ensure_walkable((sx, sy), w, h, walkable_mask, "start")
        valid_starts.append((sx, sy))
    if not valid_starts:
        raise ValueError("No valid start positions provided")

    open_heap: list[tuple[float, float, Coord]] = []
    g_cost: Dict[Coord, float] = {}
    came_from: Dict[Coord, Coord] = {}

    for s in valid_starts:
        g_cost[s] = 0.0
        f_score = _heuristic(s, goal, min_cost)
        heapq.heappush(open_heap, (f_score, 0.0, s))

    while open_heap:
        _, current_g, current = heapq.heappop(open_heap)
        if current_g > g_cost.get(current, float("inf")):
            continue
        if current == goal:
            path: list[Coord] = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path, g_cost[goal]

        cx, cy = current
        for nx, ny in _neighbors(cx, cy, w, h, connectivity):
            if not walkable_mask[ny, nx]:
                continue
            cid_u = int(grid[cy, cx])
            cid_v = int(grid[ny, nx])
            edge_cost = (class_costs[cid_u] + class_costs[cid_v]) / 2.0
            tentative_g = current_g + edge_cost
            if tentative_g < g_cost.get((nx, ny), float("inf")):
                g_cost[(nx, ny)] = tentative_g
                came_from[(nx, ny)] = current
                f_score = tentative_g + _heuristic((nx, ny), goal, min_cost)
                heapq.heappush(open_heap, (f_score, tentative_g, (nx, ny)))

    return None, None
