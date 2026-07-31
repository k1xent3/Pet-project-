from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import parse_class_table

Coord = Tuple[int, int]


@dataclass
class GraphData:
    """Container for a simple grid graph built from a mask."""

    nodes: List[Dict[str, Any]]
    edges: List[Tuple[int, int]]
    edge_costs: np.ndarray
    index_grid: np.ndarray

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    @property
    def walkable_mask(self) -> np.ndarray:
        """Boolean mask of walkable cells (True where a node exists)."""
        return self.index_grid >= 0


def mask_to_graph(
    mask: np.ndarray,
    classes: Dict[int, Dict[str, Any]],
    connectivity: int = 4,
    root: Optional[Coord] = None,
    terminals: Optional[Sequence[Coord]] = None,
) -> GraphData:
    """
    Convert a 2D mask of class ids into a grid graph.

    - Filters out cells that belong to forbidden classes.
    - Creates nodes for remaining cells with simple feature dicts.
    - Connects neighbors with cost = mean terrain cost of the endpoints.
    """
    mask_arr = np.asarray(mask)
    if mask_arr.ndim != 2:
        raise ValueError(f"Mask must be 2D, got shape {mask_arr.shape}")
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be either 4 or 8")
    height, width = mask_arr.shape

    class_costs, forbidden_ids = parse_class_table(classes)
    terminals_set = set(terminals or [])

    def _ensure_walkable(coord: Coord, name: str) -> None:
        x, y = coord
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"{name} {coord} is outside mask bounds {width}x{height}")
        cid = int(mask_arr[y, x])
        if cid not in class_costs:
            raise ValueError(f"{name} {coord} uses unknown class id {cid}")
        if cid in forbidden_ids:
            raise ValueError(f"{name} {coord} lies on a forbidden cell")

    if root is not None:
        _ensure_walkable(root, "root")
    for t in terminals_set:
        _ensure_walkable(t, "terminal")

    nodes: List[Dict[str, Any]] = []
    index_grid = -np.ones_like(mask_arr, dtype=np.int32)

    # Build nodes and keep a grid mapping from (y, x) -> node id.
    for y in range(height):
        for x in range(width):
            class_id = int(mask_arr[y, x])
            if class_id not in class_costs:
                raise KeyError(f"Class id {class_id} missing from classes table")
            if class_id in forbidden_ids:
                continue
            coord = (x, y)
            node_id = len(nodes)
            index_grid[y, x] = node_id
            nodes.append(
                {
                    "id": node_id,
                    "x": x,
                    "y": y,
                    "class_id": class_id,
                    "terrain_cost": class_costs[class_id],
                    # Placeholders for future RL features
                    "is_terminal": coord in terminals_set,
                    "is_root": root == coord if root is not None else False,
                    "degree": 0,
                    "flow": 0.0,
                    "L_plus": 0.0,
                    "L_minus": 0.0,
                    "dist_to_root": None,
                    "dist_to_terminals": None,
                }
            )

    # Choose neighbor offsets once to avoid duplicates.
    offsets = [(1, 0), (0, 1)]
    if connectivity == 8:
        offsets.extend([(1, 1), (-1, 1)])

    edges: List[Tuple[int, int]] = []
    edge_costs: List[float] = []

    for y in range(height):
        for x in range(width):
            u = index_grid[y, x]
            if u < 0:
                continue
            for dx, dy in offsets:
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= width or ny < 0 or ny >= height:
                    continue
                v = index_grid[ny, nx]
                if v < 0:
                    continue
                edges.append((u, v))
                cost = (nodes[u]["terrain_cost"] + nodes[v]["terrain_cost"]) / 2.0
                edge_costs.append(cost)
                nodes[u]["degree"] += 1
                nodes[v]["degree"] += 1

    return GraphData(
        nodes=nodes,
        edges=edges,
        edge_costs=np.asarray(edge_costs, dtype=np.float32),
        index_grid=index_grid,
    )
