import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import load_config
from utils.data import load_mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test config and demo data.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to YAML config.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    mask, classes = load_mask(
        data_cfg.get("mask_path"),
        classes_path=data_cfg.get("classes_path"),
        decoded_mask_path=data_cfg.get("decoded_mask_path"),
    )

    print(f"Loaded config from: {args.config}")
    print(f"Mask shape: {mask.shape}")
    print(f"Mask unique values: {np.unique(mask)}")
    print(f"Classes loaded: {len(classes)} entries -> {classes}")
    print("Setup check: OK")


if __name__ == "__main__":
    main()
