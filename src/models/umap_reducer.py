"""Leak-free UMAP dimensionality reducer (Part 2 — Kişi 2)."""

import contextlib
import functools
import inspect
from unittest import mock

import numpy as np
import scipy.sparse.linalg
import umap

_EIGSH_USERS = ("scipy.sparse.linalg.eigsh", "sklearn.manifold._spectral_embedding.eigsh")


@contextlib.contextmanager
def _seeded_eigsh(seed: int):
    """Seed the eigensolver restarts of UMAP's spectral initialization.

    Recent SciPy versions draw ARPACK restart vectors from a fresh unseeded generator
    unless `rng` is passed, and neither umap-learn nor scikit-learn passes it. The
    embedding then differs between identical runs whenever the neighbor graph has
    several connected components, even with `random_state` set.
    """
    eigsh = scipy.sparse.linalg.eigsh
    if "rng" not in inspect.signature(eigsh).parameters:
        yield
        return
    seeded = functools.partial(eigsh, rng=np.random.default_rng(seed))
    with contextlib.ExitStack() as stack:
        for target in _EIGSH_USERS:
            stack.enter_context(mock.patch(target, seeded))
        yield


class LeakFreeUMAP:
    """UMAP wrapper that fits strictly on training embeddings and transforms test.

    `max_fit_samples` caps the rows used to learn the manifold (a seeded, label-free
    random subset of train); the remaining train rows are projected like test rows.
    `None` fits on all of train.
    """

    def __init__(
        self,
        n_components: int = 32,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        metric: str = "euclidean",
        random_state: int = 42,
        max_fit_samples: int | None = None,
    ) -> None:
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.metric = metric
        self.random_state = random_state
        self.max_fit_samples = max_fit_samples
        self._model: umap.UMAP | None = None

    def fit_rows(self, n_train: int) -> np.ndarray:
        """Sorted positions of the train rows that `fit` learns from."""
        if self.max_fit_samples is None or n_train <= self.max_fit_samples:
            return np.arange(n_train)
        rng = np.random.default_rng(self.random_state)
        return np.sort(rng.choice(n_train, self.max_fit_samples, replace=False))

    def fit(self, X_train: np.ndarray) -> "LeakFreeUMAP":
        """Fit UMAP strictly on `X_train` (never pass test data here)."""
        rows = self.fit_rows(len(X_train))
        if len(rows) < len(X_train):
            X_train = X_train[rows]
        model = umap.UMAP(
            n_components=self.n_components,
            n_neighbors=self.n_neighbors,
            min_dist=self.min_dist,
            metric=self.metric,
            random_state=self.random_state,
            n_jobs=1,  # umap-learn is only reproducible single-threaded
        )
        with _seeded_eigsh(self.random_state):
            self._model = model.fit(X_train)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project `X` into (N, n_components) float32 space."""
        if self._model is None:
            raise RuntimeError("Call fit() before transform().")
        Z = np.asarray(self._model.transform(X), dtype=np.float32)
        if not np.isfinite(Z).all():
            raise RuntimeError("UMAP produced NaN or Inf values.")
        return Z
