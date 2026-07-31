from __future__ import annotations

from typing import Any, Dict, Iterable, Set, Tuple


def _iter_items(classes: Any):
    if classes is None:
        return []
    if hasattr(classes, "items"):
        return list(classes.items())
    if isinstance(classes, (list, tuple)):
        return list(enumerate(classes))
    return []


def parse_class_table(classes: Dict[Any, Any]) -> Tuple[Dict[int, float], Set[int]]:
    """
    Normalize class table to {class_id: cost} and a set of forbidden class ids.
    Supports two formats:
    - {id: cost}
    - {id: {"cost": float, "forbidden": bool}}
    """
    class_costs: Dict[int, float] = {}
    forbidden: Set[int] = set()
    for cid, info in _iter_items(classes):
        cid_int = int(cid)
        if isinstance(info, dict):
            cost = float(info.get("cost", info.get("terrain_cost", 0.0)))
            if bool(info.get("forbidden", False)):
                forbidden.add(cid_int)
        else:
            cost = float(info)
        class_costs[cid_int] = cost
    return class_costs, forbidden


def get_class_cost(classes: Dict[Any, Any], cls_id: int | str) -> float:
    """
    Return terrain cost for a class id from either a float table or dict table.
    Accepts int or str ids and tries both.
    """
    info = None
    if hasattr(classes, "get"):
        info = classes.get(cls_id)
        if info is None and isinstance(cls_id, int):
            info = classes.get(str(cls_id))
        if info is None and isinstance(cls_id, str):
            try:
                info = classes.get(int(cls_id))
            except ValueError:
                info = None
    elif isinstance(classes, (list, tuple)):
        idx = int(cls_id)
        if 0 <= idx < len(classes):
            info = classes[idx]
    if info is None:
        raise KeyError(f"Class id {cls_id} missing from classes table")
    if isinstance(info, dict):
        return float(info.get("cost", info.get("terrain_cost", 0.0)))
    return float(info)


def class_ids(classes: Dict[Any, Any]) -> Iterable[int]:
    ids = []
    for cid, _ in _iter_items(classes):
        ids.append(int(cid))
    return sorted(set(ids))
