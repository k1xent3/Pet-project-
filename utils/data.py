from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
import yaml

from .data_reader import ConfigReader

Coord = Tuple[int, int]


def load_classes(path: str | Path) -> Dict[int, Dict[str, Any]]:
    """Load class metadata (cost, forbidden, optional name) from YAML."""
    cfg_path = Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    table = data.get("classes", data)

    classes: Dict[int, Dict[str, Any]] = {}
    for raw_cid, raw_info in table.items():
        cid = int(raw_cid)
        if isinstance(raw_info, Mapping):
            cost = raw_info.get("cost")
            if cost is None:
                raise ValueError(f"Missing cost for class id {cid}")
            entry: Dict[str, Any] = {
                "cost": float(cost),
                "forbidden": bool(raw_info.get("forbidden", False)),
            }
            if "name" in raw_info:
                entry["name"] = raw_info["name"]
            classes[cid] = entry
        else:
            classes[cid] = {"cost": float(raw_info), "forbidden": False}
    return classes


def _decode_mask_from_payload(raw_mask: np.ndarray, coefs: Mapping[int, int]) -> np.ndarray:
    mask_arr = np.asarray(raw_mask)
    if mask_arr.ndim != 2:
        raise ValueError(f"Decoded mask must be 2D, got shape {mask_arr.shape}")
    decoded = np.full(mask_arr.shape, fill_value=-1, dtype=np.int32)
    for pixel_value, class_id in coefs.items():
        decoded[mask_arr == pixel_value] = int(class_id)

    if (decoded < 0).any():
        unknown_values = np.unique(mask_arr[decoded < 0])
        raise ValueError(f"Mask contains pixels without class mapping: {unknown_values}")
    return decoded


def load_mask(
    mask_path: str | Path,
    classes_path: str | Path | None = None,
    decoded_mask_path: str | Path | None = None,
    save_decoded: bool = True,
) -> Tuple[np.ndarray, Dict[int, Dict[str, Any]]]:
    """
    Load mask and class metadata.

    - If `mask_path` points to JSON payload, decode base64 image and treat
      `coefs` as per-pixel costs (classes derived from pixel values).
    - If `mask_path` is a CSV/TXT file, load it as int grid (classes from YAML).
    - If `mask_path` or `decoded_mask_path` is an .npy file, load via numpy.
    """
    mask_path = Path(mask_path)
    suffix = mask_path.suffix.lower()

    decoded_path = Path(decoded_mask_path) if decoded_mask_path else None
    if decoded_path is None and suffix == ".json":
        decoded_path = mask_path.parent / "decoded_mask.npy"

    mask: np.ndarray
    if suffix == ".json":
        reader = ConfigReader(str(mask_path))
        coefs = {int(k): float(v) for k, v in reader.coefs_mask.items()}
        classes = {cid: {"cost": float(cost), "forbidden": False} for cid, cost in coefs.items()}

        mask = None
        if decoded_path and decoded_path.exists():
            cached = np.load(decoded_path)
            unique_vals = set(np.unique(cached).tolist())
            if unique_vals.issubset(set(coefs.keys())) and cached.shape == reader.img_array.shape:
                mask = cached
        if mask is None:
            mask = np.asarray(reader.img_array, dtype=np.int32)
            unique_vals = set(np.unique(mask).tolist())
            missing = [v for v in unique_vals if v not in coefs]
            if missing:
                raise ValueError(f"Mask contains pixels without cost mapping: {missing}")
            if save_decoded and decoded_path is not None:
                decoded_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(decoded_path, mask)
        return mask, classes

    classes_path = Path(classes_path) if classes_path else mask_path.parent / "classes.yaml"
    classes = load_classes(classes_path)

    if decoded_path and decoded_path.exists():
        mask = np.load(decoded_path)
    elif suffix in {".npy"}:
        mask = np.load(mask_path)
    elif suffix in {".csv", ".txt"}:
        mask = np.loadtxt(mask_path, delimiter=",", dtype=np.int32)
    else:
        raise ValueError(f"Unsupported mask format: {mask_path}")

    return mask, classes


def load_mask_csv(path: str | Path) -> np.ndarray:
    """Backward-compatible helper to load already-decoded mask grids."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        return np.load(p)
    return np.loadtxt(p, delimiter=",", dtype=np.int32)


def crop_mask_to_coords(
    mask: np.ndarray,
    root: Coord,
    terminals: Sequence[Coord],
    padding: int = 0,
) -> Tuple[np.ndarray, Coord, list[Coord]]:
    """
    Crop mask to the bounding box of root + terminals with optional padding.

    Returns cropped mask and shifted coordinates (root, terminals) so they align
    with the new top-left (0, 0).
    """
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Mask must be 2D, got shape {arr.shape}")

    coords: list[Coord] = [root] + list(terminals)
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]

    x0 = max(0, min(xs) - padding)
    y0 = max(0, min(ys) - padding)
    x1 = min(arr.shape[1], max(xs) + padding + 1)
    y1 = min(arr.shape[0], max(ys) + padding + 1)

    cropped = arr[y0:y1, x0:x1]
    shift_x, shift_y = x0, y0

    new_root = (root[0] - shift_x, root[1] - shift_y)
    new_terms = [(x - shift_x, y - shift_y) for x, y in terminals]
    return cropped, new_root, new_terms


def _world_to_grid(
    x: float,
    y: float,
    extent: Sequence[float],
    width: int,
    height: int,
) -> Coord:
    if len(extent) != 4:
        raise ValueError(f"Extent must have 4 values, got {extent}")
    min_x, min_y, max_x, max_y = map(float, extent)
    if max_x == min_x or max_y == min_y:
        raise ValueError(f"Invalid extent: {extent}")

    col = round((x - min_x) / (max_x - min_x) * (width - 1))
    row = round((max_y - y) / (max_y - min_y) * (height - 1))
    col = int(np.clip(col, 0, width - 1))
    row = int(np.clip(row, 0, height - 1))
    return col, row


def load_payload_points(payload_path: str | Path, mask_shape: Tuple[int, int]) -> Tuple[Coord, list[Coord]]:
    """
    Load root/terminal coordinates from payload.json and map world coords to grid coords.
    """
    payload_path = Path(payload_path)
    data = yaml.safe_load(payload_path.read_text(encoding="utf-8")) or {}
    dmap = data.get("dmap", {})
    extent = dmap.get("extent")
    if extent is None:
        raise ValueError("payload.json missing dmap.extent")
    terminals_raw = data.get("terminal_nodes", [])
    sink_id = data.get("sink")
    if sink_id is None:
        raise ValueError("payload.json missing sink id")

    height, width = mask_shape
    root: Coord | None = None
    terminals: list[Coord] = []
    for entry in terminals_raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            continue
        node_id, info = entry
        if not isinstance(info, dict):
            continue
        x = float(info.get("x", 0.0))
        y = float(info.get("y", 0.0))
        coord = _world_to_grid(x, y, extent, width, height)
        if node_id == sink_id:
            root = coord
        else:
            terminals.append(coord)

    if root is None:
        raise ValueError("payload.json sink id not found in terminal_nodes")

    # Deduplicate and remove root from terminals if needed.
    terminals = [t for t in terminals if t != root]
    unique_terms: list[Coord] = []
    seen = set()
    for t in terminals:
        if t in seen:
            continue
        seen.add(t)
        unique_terms.append(t)
    return root, unique_terms


def validate_points(mask: np.ndarray, classes: Dict[int, Dict[str, Any]], root: Coord, terminals: Sequence[Coord]) -> None:
    height, width = mask.shape

    def ensure_in_bounds(coord: Coord, name: str) -> None:
        x, y = coord
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"{name} {coord} is outside mask bounds {width}x{height}")

    def ensure_cost_known(coord: Coord, name: str) -> None:
        x, y = coord
        cid = int(mask[y, x])
        if cid not in classes:
            raise ValueError(f"{name} {coord} uses unknown class/cost id {cid}")

    ensure_in_bounds(root, "root")
    ensure_cost_known(root, "root")
    for t in terminals:
        ensure_in_bounds(t, "terminal")
        ensure_cost_known(t, "terminal")


def cost_distribution(mask: np.ndarray, classes: Dict[int, Dict[str, Any]]) -> Dict[int, int]:
    counts: Dict[int, int] = {}
    vals, freq = np.unique(mask, return_counts=True)
    for v, c in zip(vals.tolist(), freq.tolist()):
        if v not in classes:
            continue
        counts[int(v)] = int(c)
    return counts
