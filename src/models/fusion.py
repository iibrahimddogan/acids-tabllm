"""Multi-branch embedding normalization and fusion (Part 2 — Kişi 2)."""

import numpy as np

_CHUNK_ROWS = 100_000
_MIN_STD = 1e-6


def _fit_standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column mean and std, accumulated in float64 chunks to bound memory."""
    mean = np.zeros(X.shape[1], dtype=np.float64)
    for start in range(0, len(X), _CHUNK_ROWS):
        mean += X[start : start + _CHUNK_ROWS].sum(axis=0, dtype=np.float64)
    mean /= len(X)

    var = np.zeros_like(mean)
    for start in range(0, len(X), _CHUNK_ROWS):
        diff = X[start : start + _CHUNK_ROWS] - mean
        var += np.einsum("ij,ij->j", diff, diff)
    std = np.sqrt(var / len(X))
    # A column that is constant on train carries no information; dividing by its
    # rounding noise would blow up any test row that differs slightly.
    std[std < _MIN_STD] = np.inf
    return mean, std


def fuse_embeddings(
    train_branches: list[np.ndarray],
    test_branches: list[np.ndarray],
    mode: str = "concat",
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize (fit on train only!) and fuse embeddings from 2 or 3 branches.

    Each branch is z-scored with its own train statistics and then divided by
    `sqrt(D_i)`. Without the second step a 768-d RoBERTa branch would supply 96%
    of every squared Euclidean distance next to a 32-d TCN branch, and UMAP would
    barely see the TCN; with it, every branch contributes equally.

    Args:
        train_branches: List of `(N_train, D_i)` float32 arrays.
        test_branches: List of `(N_test, D_i)` float32 arrays.
        mode: `"concat"`. `"attention"` (optional in the assignment) is not implemented.

    Returns:
        `(X_train_fused, X_test_fused)` as float32 arrays of width `sum(D_i)`.
    """
    if mode != "concat":
        raise NotImplementedError(f"Fusion mode '{mode}' is not implemented; use 'concat'.")
    if not train_branches or len(train_branches) != len(test_branches):
        raise ValueError("Need the same non-zero number of train and test branches.")
    for name, branches in (("train", train_branches), ("test", test_branches)):
        if len({len(b) for b in branches}) != 1:
            raise ValueError(f"Row counts differ between {name} branches.")

    total_dim = sum(b.shape[1] for b in train_branches)
    fused = [
        np.empty((len(branches[0]), total_dim), dtype=np.float32)
        for branches in (train_branches, test_branches)
    ]

    col = 0
    for X_train, X_test in zip(train_branches, test_branches):
        dim = X_train.shape[1]
        if X_test.shape[1] != dim:
            raise ValueError(f"Branch width mismatch: train {dim}, test {X_test.shape[1]}")
        mean, std = _fit_standardizer(X_train)
        scale = std * np.sqrt(dim)
        for X, out in zip((X_train, X_test), fused):
            for start in range(0, len(X), _CHUNK_ROWS):
                stop = start + _CHUNK_ROWS
                out[start:stop, col : col + dim] = (X[start:stop] - mean) / scale
        col += dim

    return fused[0], fused[1]
