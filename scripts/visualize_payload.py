import argparse
import base64
import io
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graph.a_star import a_star_on_mask
from utils.classes import get_class_cost, parse_class_table
from utils.data import load_classes

Coord = Tuple[int, int]


def decode_payload_mask(payload_path: Path) -> Tuple[np.ndarray, Dict[int, int], List[Tuple[str, Dict]], str, List[float]]:
    data = json.loads(payload_path.read_text(encoding="utf-8"))
    b64 = data["dmap"]["image"]
    padding = (4 - len(b64) % 4) % 4
    b64 += "=" * padding
    image = Image.open(io.BytesIO(base64.b64decode(b64)))
    mask = np.array(image)
    coefs = data["dmap"]["coefs"]
    class_map = {int(k): int(v) for k, v in coefs.items()}
    terminal_nodes = data.get("terminal_nodes", [])
    sink_id = data.get("sink")
    extent = data["dmap"]["extent"]
    return mask, class_map, terminal_nodes, sink_id, extent


def coord_to_pixel(x: float, y: float, extent: Sequence[float], shape: Tuple[int, int]) -> Coord:
    minx, miny, maxx, maxy = extent
    h, w = shape
    if maxx == minx or maxy == miny:
        raise ValueError("Invalid extent")
    px = int(round((x - minx) / (maxx - minx) * (w - 1)))
    py = int(round((maxy - y) / (maxy - miny) * (h - 1)))
    return px, py


def downsample(mask: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return mask
    return mask[::factor, ::factor]


def scale_coord(coord: Coord, factor: int) -> Coord:
    if factor <= 1:
        return coord
    return coord[0] // factor, coord[1] // factor


def edge_cost(mask: np.ndarray, classes: Dict, a: Coord, b: Coord) -> float:
    ca = int(mask[a[1], a[0]])
    cb = int(mask[b[1], b[0]])
    return (get_class_cost(classes, ca) + get_class_cost(classes, cb)) / 2.0


def add_path(
    mask: np.ndarray,
    classes: Dict,
    path: Sequence[Coord],
    edges: set,
    nodes: set,
) -> float:
    added = 0.0
    for a, b in zip(path[:-1], path[1:]):
        edge = (a, b) if a <= b else (b, a)
        if edge in edges:
            continue
        edges.add(edge)
        nodes.add(a)
        nodes.add(b)
        added += edge_cost(mask, classes, a, b)
    return added


def connected_nodes(edges: set, root: Coord) -> List[Coord]:
    if not edges:
        return [root]
    nodes = {root}
    for a, b in edges:
        nodes.add(a)
        nodes.add(b)
    return list(nodes)


def added_cost_for_path(mask: np.ndarray, classes: Dict, path: Sequence[Coord], edges: set) -> float:
    added = 0.0
    for a, b in zip(path[:-1], path[1:]):
        edge = (a, b) if a <= b else (b, a)
        if edge in edges:
            continue
        added += edge_cost(mask, classes, a, b)
    return added


def best_path_to_terminal(
    mask: np.ndarray,
    classes: Dict,
    root: Coord,
    edges: set,
    target: Coord,
    connectivity: int,
) -> Tuple[Optional[List[Coord]], Optional[float]]:
    best_path: Optional[List[Coord]] = None
    best_added: Optional[float] = None
    for start in connected_nodes(edges, root):
        path, _ = a_star_on_mask(mask, classes, start, target, connectivity=connectivity)
        if path is None:
            continue
        added = added_cost_for_path(mask, classes, path, edges)
        if best_added is None or added < best_added:
            best_added = added
            best_path = path
    return best_path, best_added


def greedy_tree(
    mask: np.ndarray,
    classes: Dict,
    root: Coord,
    terminals: Sequence[Coord],
    connectivity: int,
) -> Tuple[set, List[float]]:
    edges: set = set()
    cumulative_costs: List[float] = []
    total_cost = 0.0
    remaining = set(terminals)
    while remaining:
        best_t = None
        best_path = None
        best_added = None
        for t in remaining:
            path, added = best_path_to_terminal(mask, classes, root, edges, t, connectivity)
            if path is None or added is None:
                continue
            if best_added is None or added < best_added:
                best_added = added
                best_path = path
                best_t = t
        if best_t is None or best_path is None:
            break
        total_cost += add_path(mask, classes, best_path, edges, set())
        cumulative_costs.append(total_cost)
        remaining.remove(best_t)
    return edges, cumulative_costs


def plot_overlay(
    mask: np.ndarray,
    classes: Dict,
    root: Coord,
    terminals: Sequence[Coord],
    edges: Iterable[Tuple[Coord, Coord]],
    out_path: Path,
) -> None:
    class_costs, forbidden = parse_class_table(classes)
    ids = sorted(class_costs.keys())
    id_to_idx = {cid: i for i, cid in enumerate(ids)}
    remap = np.zeros_like(mask, dtype=np.int32)
    h, w = mask.shape
    for y in range(h):
        for x in range(w):
            remap[y, x] = id_to_idx[int(mask[y, x])]

    colors = []
    for cid in ids:
        if cid in forbidden:
            colors.append("#2f2f2f")
        else:
            cost = class_costs[cid]
            if cost <= 0.5:
                colors.append("#f1e2c6")
            elif cost <= 1.5:
                colors.append("#88c070")
            else:
                colors.append("#b07f5f")

    plt.figure(figsize=(10, 5))
    plt.imshow(remap, cmap=matplotlib.colors.ListedColormap(colors), origin="upper")
    for a, b in edges:
        plt.plot([a[0], b[0]], [a[1], b[1]], color="#e63946", linewidth=0.8)
    plt.scatter([root[0]], [root[1]], c="#1d3557", marker="*", s=120, label="root")
    tx = [t[0] for t in terminals]
    ty = [t[1] for t in terminals]
    plt.scatter(tx, ty, c="#457b9d", marker="o", s=40, label="terminals")
    plt.legend(loc="upper right")
    plt.title("Payload Steiner Overlay (Greedy Tree)")
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_cumulative(costs: List[float], out_path: Path) -> None:
    if not costs:
        return
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(costs) + 1), costs, marker="o", color="#457b9d")
    plt.xlabel("Terminal index")
    plt.ylabel("Cumulative cost")
    plt.title("Cumulative Cost as Terminals Added")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate results on payload.json map.")
    parser.add_argument("--payload", type=Path, default=Path("data/payload.json"))
    parser.add_argument("--classes", type=Path, default=Path("data/classes.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/payload_vis"))
    parser.add_argument("--connectivity", type=int, default=4)
    parser.add_argument("--downsample", type=int, default=4, help="Downsample factor for speed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mask_raw, class_map, terminal_nodes, sink_id, extent = decode_payload_mask(args.payload)
    classes = load_classes(args.classes)

    # Map raw pixel values -> class ids
    lut = np.full(256, -1, dtype=np.int32)
    for k, v in class_map.items():
        if 0 <= k < 256:
            lut[k] = int(v)
    mask_cls = lut[mask_raw]
    if np.any(mask_cls < 0):
        raise ValueError("Mask contains values not present in payload coefs mapping")

    root_xy: Optional[Tuple[float, float]] = None
    terminals_xy: List[Tuple[float, float]] = []
    for node_id, info in terminal_nodes:
        x = float(info["x"])
        y = float(info["y"])
        if node_id == sink_id:
            root_xy = (x, y)
        else:
            terminals_xy.append((x, y))
    if root_xy is None:
        raise ValueError("Sink node not found in terminal_nodes")

    root_px = coord_to_pixel(root_xy[0], root_xy[1], extent, mask_cls.shape)
    terminals_px = [coord_to_pixel(x, y, extent, mask_cls.shape) for x, y in terminals_xy]

    factor = max(1, int(args.downsample))
    if factor > 1:
        mask_cls = downsample(mask_cls, factor)
        root_px = scale_coord(root_px, factor)
        terminals_px = [scale_coord(t, factor) for t in terminals_px]

    # Filter terminals inside bounds and unique
    h, w = mask_cls.shape
    terminals_px = [
        (x, y) for (x, y) in terminals_px if 0 <= x < w and 0 <= y < h and (x, y) != root_px
    ]
    terminals_px = list(dict.fromkeys(terminals_px))

    edges, cumulative_costs = greedy_tree(
        mask_cls, classes, root_px, terminals_px, connectivity=args.connectivity
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = args.out_dir / "payload_overlay.png"
    cost_path = args.out_dir / "payload_cumulative_cost.png"
    summary_path = args.out_dir / "payload_summary.json"

    plot_overlay(mask_cls, classes, root_px, terminals_px, edges, overlay_path)
    plot_cumulative(cumulative_costs, cost_path)

    summary = {
        "payload": str(args.payload),
        "downsample": factor,
        "root_px": list(root_px),
        "terminals_px": [list(t) for t in terminals_px],
        "total_cost": float(cumulative_costs[-1]) if cumulative_costs else 0.0,
        "terminal_count": len(terminals_px),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Overlay: {overlay_path}")
    print(f"Cumulative cost: {cost_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
