"""Leak-free UMAP dimensionality reducer (Part 2 — Kişi 2)."""

import numpy as np


class LeakFreeUMAP:
    """UMAP wrapper that fits strictly on training embeddings and transforms test."""

    def __init__(
        self,
        n_components: int = 32,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        metric: str = "euclidean",
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.metric = metric
        self.random_state = random_state

    def fit(self, X_train: np.ndarray) -> "LeakFreeUMAP":
        """Fit UMAP strictly on `X_train` (never pass test data here)."""
        raise NotImplementedError(
            "Kişi 2 görevi: Yalnızca X_train üzerinde fit yapan LeakFreeUMAP.fit() yazın."
        )

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project `X` into (N, n_components) float32 space."""
        raise NotImplementedError(
            "Kişi 2 görevi: Fit edilmiş UMAP ile dönüştüren LeakFreeUMAP.transform() yazın."
        )
