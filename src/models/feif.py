"""Fine-Grained Extended Isolation Forest per Algorithm 3 (Part 2 — Kişi 2)."""

import numpy as np
from numba import njit, prange

_N_SUB = 3  # sub-hyperplanes per fine-grained split; odd, so the vote cannot tie
_MAX_TRIES = 10  # redraws of a hyperplane that leaves one side empty
_LEAF = -1


@njit(cache=True)
def _avg_path(n):
    """c(n): mean path length of an unsuccessful search in a BST of n points."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1.0) + 0.5772156649015329) - 2.0 * (n - 1.0) / n


@njit(cache=True)
def _draw_plane(X, idx, w):
    """Fill `w` with a random unit normal; return w.p for p uniform in the box of X[idx]."""
    dim = X.shape[1]
    norm = 0.0
    for j in range(dim):
        w[j] = np.random.normal()
        norm += w[j] * w[j]
    norm = np.sqrt(norm)
    offset = 0.0
    for j in range(dim):
        w[j] /= norm
        lo = hi = X[idx[0], j]
        for i in idx:
            v = X[i, j]
            if v < lo:
                lo = v
            elif v > hi:
                hi = v
        offset += w[j] * np.random.uniform(lo, hi)
    return offset


@njit(cache=True)
def _goes_right(x, node, W, B, fine, eps):
    """Side of `x` at `node`: main hyperplane, or a sub-hyperplane vote near it."""
    v = -B[node, 0]
    for j in range(x.shape[0]):
        v += W[node, 0, j] * x[j]
    if not fine[node] or abs(v) >= eps:
        return v > 0.0
    votes = 0
    for k in range(1, _N_SUB + 1):
        s = -B[node, k]
        for j in range(x.shape[0]):
            s += W[node, k, j] * x[j]
        if s > 0.0:
            votes += 1
    return 2 * votes > _N_SUB


@njit(cache=True)
def _build_tree(X, idx, seed, max_depth, eps, W, B, fine, left, path):
    """Grow one tree in place. Children of a node are `left[node]` and `left[node] + 1`."""
    np.random.seed(seed)
    n_nodes = 1
    stack = [(0, 0, len(idx), 0)]
    while stack:
        node, start, stop, depth = stack.pop()
        rows = idx[start:stop]
        split = 0
        if depth < max_depth and len(rows) > 1:
            for _ in range(_MAX_TRIES):
                B[node, 0] = _draw_plane(X, rows, W[node, 0])
                fine[node] = False
                near = np.empty(len(rows), dtype=np.int64)
                n_near = 0
                for i in rows:
                    v = -B[node, 0]
                    for j in range(X.shape[1]):
                        v += W[node, 0, j] * X[i, j]
                    if abs(v) < eps:
                        near[n_near] = i
                        n_near += 1
                if n_near > 1:
                    for k in range(1, _N_SUB + 1):
                        B[node, k] = _draw_plane(X, near[:n_near], W[node, k])
                    fine[node] = True
                # In-place partition: left rows first.
                split = 0
                for a in range(len(rows)):
                    if not _goes_right(X[rows[a]], node, W, B, fine, eps):
                        rows[a], rows[split] = rows[split], rows[a]
                        split += 1
                if 0 < split < len(rows):
                    break
                split = 0
        if split == 0:
            left[node] = _LEAF
            path[node] = depth + _avg_path(len(rows))
            continue
        left[node] = n_nodes
        stack.append((n_nodes, start, start + split, depth + 1))
        stack.append((n_nodes + 1, start + split, stop, depth + 1))
        n_nodes += 2


@njit(parallel=True, cache=True)
def _build_forest(X, samples, seeds, max_depth, eps, W, B, fine, left, path):
    for t in prange(len(seeds)):
        idx = samples[t].copy() if samples.shape[1] else np.arange(len(X))
        _build_tree(X, idx, seeds[t], max_depth, eps, W[t], B[t], fine[t], left[t], path[t])


@njit(parallel=True, cache=True)
def _mean_path(X, eps, W, B, fine, left, path):
    out = np.empty(len(X), dtype=np.float64)
    for i in prange(len(X)):
        total = 0.0
        for t in range(len(left)):
            node = 0
            while left[t, node] != _LEAF:
                node = left[t, node] + int(_goes_right(X[i], node, W[t], B[t], fine[t], eps))
            total += path[t, node]
        out[i] = total / len(left)
    return out


class FineGrainedExtendedIsolationForest:
    """FEIF anomaly detector (Frimpong et al. 2025, Algorithm 3).

    Referans parametreler:
    - `n_estimators = 100` ağaç, `max_depth = 10`, `splitting_threshold = 0.05`
    - Eğik hiperdüzlem bölünmesi (`w`, `p`) + sınır yakınında çoklu alt-hiperdüzlem
    - İstatistiksel eşik: `theta = mu_C + threshold_std_k * sigma_C` (varsayılan 2.0)
    - `fit(X_train)` yalnızca eğitim verisini görür.

    Where Algorithm 3 is underspecified:
    - Points with `|w.(x-p)| < epsilon` take the majority side of 3 sub-hyperplanes
      drawn inside that band.
    - A leaf holding n points has path length `depth + c(n)`, as in IF/EIF.
    - Every tree uses all training rows, as written; `max_samples` subsamples instead.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 10,
        splitting_threshold: float = 0.05,
        threshold_std_k: float = 2.0,
        seed: int = 42,
        max_samples: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.splitting_threshold = splitting_threshold
        self.threshold_std_k = threshold_std_k
        self.seed = seed
        self.max_samples = max_samples
        self._trees: tuple[np.ndarray, ...] | None = None

    def fit(self, X_train: np.ndarray) -> "FineGrainedExtendedIsolationForest":
        """Build isolation trees and compute dynamic threshold `theta` on `X_train`."""
        X = self._check(X_train)
        if len(X) < 2:
            raise ValueError("FEIF needs at least 2 training rows.")
        rng = np.random.default_rng(self.seed)
        n_trees, dim = self.n_estimators, X.shape[1]
        seeds = rng.integers(0, 2**31 - 1, size=n_trees)
        if self.max_samples is None or self.max_samples >= len(X):
            self._sample_size = len(X)
            samples = np.empty((n_trees, 0), dtype=np.int64)
        else:
            self._sample_size = self.max_samples
            samples = np.stack(
                [rng.choice(len(X), self.max_samples, replace=False) for _ in range(n_trees)]
            )

        max_nodes = min(2 ** (self.max_depth + 1), 2 * self._sample_size)
        W = np.zeros((n_trees, max_nodes, _N_SUB + 1, dim), dtype=np.float64)
        B = np.zeros((n_trees, max_nodes, _N_SUB + 1), dtype=np.float64)
        fine = np.zeros((n_trees, max_nodes), dtype=np.bool_)
        left = np.full((n_trees, max_nodes), _LEAF, dtype=np.int64)
        path = np.zeros((n_trees, max_nodes), dtype=np.float64)
        eps = float(self.splitting_threshold)
        _build_forest(X, samples, seeds, self.max_depth, eps, W, B, fine, left, path)
        self._trees = (W, B, fine, left, path)

        train_scores = self.anomaly_score(X)
        self.theta_ = float(
            train_scores.mean(dtype=np.float64)
            + self.threshold_std_k * train_scores.std(dtype=np.float64)
        )
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return continuous anomaly scores C(x) with shape (N,) float32."""
        if self._trees is None:
            raise RuntimeError("Call fit() before anomaly_score().")
        depth = _mean_path(self._check(X), float(self.splitting_threshold), *self._trees)
        return np.exp2(-depth / _avg_path(self._sample_size)).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary predictions (0=normal, 1=attack) with shape (N,) int64."""
        return (self.anomaly_score(X) >= self.theta_).astype(np.int64)

    @staticmethod
    def _check(X: np.ndarray) -> np.ndarray:
        X = np.ascontiguousarray(X, dtype=np.float32)
        if X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError("Expected a finite 2D array.")
        return X
