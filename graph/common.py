from typing import Any, Dict, Mapping, Set, Tuple


def parse_class_table(classes: Mapping[int, Any]) -> Tuple[Dict[int, float], Set[int]]:
    """
    Normalize class metadata to (class_costs, forbidden_ids).

    Each class entry may be either a mapping with "cost" and optional "forbidden"
    or a bare numeric cost value.
    """
    if not classes:
        raise ValueError("Class table is empty; cannot build graph.")

    class_costs: Dict[int, float] = {}
    forbidden: Set[int] = set()

    for raw_cid, info in classes.items():
        cid = int(raw_cid)
        if isinstance(info, Mapping):
            if "cost" not in info:
                raise ValueError(f"Missing 'cost' for class id {cid}")
            cost = float(info["cost"])
            is_forbidden = bool(info.get("forbidden", False))
        else:
            cost = float(info)
            is_forbidden = False

        class_costs[cid] = cost
        if is_forbidden:
            forbidden.add(cid)

    return class_costs, forbidden
