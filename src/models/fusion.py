"""Multi-branch embedding normalization and fusion (Part 2 — Kişi 2)."""

import numpy as np

_CHUNK_ROWS = 100_000
_MIN_STD = 1e-6


def _fit_standardizer(X: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column mean and std over `rows`, accumulated in float64 chunks to bound memory."""
    chunks = [rows[start : start + _CHUNK_ROWS] for start in range(0, len(rows), _CHUNK_ROWS)]
    mean = np.zeros(X.shape[1], dtype=np.float64)
    for chunk in chunks:
        mean += X[chunk].sum(axis=0, dtype=np.float64)
    mean /= len(rows)

    var = np.zeros_like(mean)
    for chunk in chunks:
        diff = X[chunk] - mean
        var += np.einsum("ij,ij->j", diff, diff)
    std = np.sqrt(var / len(rows))
    # A column that is constant on train carries no information; dividing by its
    # rounding noise would blow up any test row that differs slightly.
    std[std < _MIN_STD] = np.inf
    return mean, std


class BranchFuser:
    """Train-only normalization and concatenation of branch embeddings.

    `branches` are full `(N, D_i)` matrices, possibly memory-mapped; only the requested
    rows are read. Each branch is z-scored with its own train statistics and divided by
    `sqrt(D_i)`. Without the second step a 768-d RoBERTa branch would supply 96% of every
    squared Euclidean distance next to a 32-d TCN branch, and UMAP would barely see the
    TCN; with it, every branch contributes equally.
    """

    def fit(self, branches: list[np.ndarray], train_idx: np.ndarray) -> "BranchFuser":
        """Compute per-branch statistics from the `train_idx` rows only."""
        self._stats = []
        for X in branches:
            mean, std = _fit_standardizer(X, train_idx)
            self._stats.append((mean, std * np.sqrt(X.shape[1])))
        return self

    def transform(self, branches: list[np.ndarray], rows: np.ndarray) -> np.ndarray:
        """Return the fused float32 matrix of `rows`, of width `sum(D_i)`."""
        out = np.empty((len(rows), sum(X.shape[1] for X in branches)), dtype=np.float32)
        col = 0
        for X, (mean, scale) in zip(branches, self._stats, strict=True):
            if X.shape[1] != len(mean):
                raise ValueError(f"Branch width mismatch: fitted {len(mean)}, got {X.shape[1]}")
            for start in range(0, len(rows), _CHUNK_ROWS):
                stop = start + _CHUNK_ROWS
                out[start:stop, col : col + len(mean)] = (X[rows[start:stop]] - mean) / scale
            col += len(mean)
        return out


def fuse_embeddings(
    train_branches: list[np.ndarray],
    test_branches: list[np.ndarray],
    mode: str = "concat",
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize (fit on train only!) and fuse embeddings from 2 or 3 branches.

    In-memory convenience wrapper around `BranchFuser`.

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

    n_train, n_test = len(train_branches[0]), len(test_branches[0])
    fuser = BranchFuser().fit(train_branches, np.arange(n_train))
    return (
        fuser.transform(train_branches, np.arange(n_train)),
        fuser.transform(test_branches, np.arange(n_test)),
    )
