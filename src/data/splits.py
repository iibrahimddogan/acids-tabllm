"""Deterministic stratified 80/20 hold-out split generation and loading."""

from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit


def create_and_save_splits(
    y: np.ndarray,
    dataset_name: str,
    out_dir: str | Path = "splits",
    seeds: Iterable[int] = (42, 43, 44, 45, 46),
    test_size: float = 0.2,
) -> list[Path]:
    """Create and persist disjoint stratified 80/20 splits for all seeds."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    n_samples = len(y)
    row_ids = np.arange(n_samples, dtype=np.int64)
    saved_paths: list[Path] = []

    for seed in seeds:
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=int(seed),
        )
        train_idx, test_idx = next(splitter.split(row_ids, y))
        train_idx = np.sort(train_idx.astype(np.int64))
        test_idx = np.sort(test_idx.astype(np.int64))

        if len(np.intersect1d(train_idx, test_idx)) != 0:
            raise RuntimeError("Train and test indices overlap!")
        if len(train_idx) + len(test_idx) != n_samples:
            raise RuntimeError("Split indices do not cover all samples!")

        target_file = out_path / f"{dataset_name}_seed{seed}.npz"
        np.savez(
            target_file,
            train_idx=train_idx,
            test_idx=test_idx,
            y=y.astype(np.int64),
            row_ids=row_ids,
        )
        saved_paths.append(target_file)

    return saved_paths


def load_split(split_path: str | Path) -> dict[str, np.ndarray]:
    """Load a saved .npz split file into a dictionary of NumPy arrays."""
    path = Path(split_path)
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    with np.load(path) as data:
        return {
            "train_idx": data["train_idx"].astype(np.int64),
            "test_idx": data["test_idx"].astype(np.int64),
            "y": data["y"].astype(np.int64),
            "row_ids": data["row_ids"].astype(np.int64),
        }
