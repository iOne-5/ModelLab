"""Data loading utilities for the Grundfos pump flow project."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

CASES = (1, 2)
SPLITS = ("train", "test")


def load(case: int, split: str) -> pd.DataFrame:
    """Load a raw dataset, e.g. load(1, "train") -> data/raw/case1/train1.csv."""
    if case not in CASES:
        raise ValueError(f"case must be one of {CASES}, got {case}")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")

    path = RAW_DIR / f"case{case}" / f"{split}{case}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. See data/README.md for where to place the files."
        )
    return pd.read_csv(path)


def load_all() -> dict[str, pd.DataFrame]:
    """Load all four datasets in the order train1, test1, train2, test2."""
    return {f"{split}{case}": load(case, split) for case in CASES for split in SPLITS}