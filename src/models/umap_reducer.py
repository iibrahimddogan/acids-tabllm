"""Leak-free UMAP dimensionality reducer (Part 2 — Kişi 2)."""

import numpy as np
import umap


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

    def fit(self, X_train: np.ndarray) -> "LeakFreeUMAP":
        """Fit UMAP strictly on `X_train` (never pass test data here)."""
        if self.max_fit_samples is not None and len(X_train) > self.max_fit_samples:
            rng = np.random.default_rng(self.random_state)
            keep = rng.choice(len(X_train), self.max_fit_samples, replace=False)
            X_train = X_train[np.sort(keep)]
        self._model = umap.UMAP(
            n_components=self.n_components,
            n_neighbors=self.n_neighbors,
            min_dist=self.min_dist,
            metric=self.metric,
            random_state=self.random_state,
            n_jobs=1,  # umap-learn is only reproducible single-threaded
        ).fit(X_train)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project `X` into (N, n_components) float32 space."""
        if self._model is None:
            raise RuntimeError("Call fit() before transform().")
        Z = np.asarray(self._model.transform(X), dtype=np.float32)
        if not np.isfinite(Z).all():
            raise RuntimeError("UMAP produced NaN or Inf values.")
        return Z
