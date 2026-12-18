"""Fine-Grained Extended Isolation Forest per Algorithm 3 (Part 2 — Kişi 2)."""

import numpy as np


class FineGrainedExtendedIsolationForest:
    """FEIF anomaly detector (Frimpong et al. 2025, Algorithm 3).

    Referans parametreler:
    - `n_estimators = 100` ağaç, `max_depth = 10`, `splitting_threshold = 0.05`
    - Eğik hiperdüzlem bölünmesi (`w`, `p`) + sınır yakınında çoklu alt-hiperdüzlem
    - İstatistiksel eşik: `theta = mu_C + threshold_std_k * sigma_C` (varsayılan 2.0)
    - `fit(X_train)` yalnızca eğitim verisini görür.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 10,
        splitting_threshold: float = 0.05,
        threshold_std_k: float = 2.0,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.splitting_threshold = splitting_threshold
        self.threshold_std_k = threshold_std_k
        self.seed = seed

    def fit(self, X_train: np.ndarray) -> "FineGrainedExtendedIsolationForest":
        """Build isolation trees and compute dynamic threshold `theta` on `X_train`."""
        raise NotImplementedError(
            "Kişi 2 görevi: Makaledeki Algorithm 3'e göre FEIF fit() metodunu yazın."
        )

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return continuous anomaly scores C(x) with shape (N,) float32."""
        raise NotImplementedError(
            "Kişi 2 görevi: Her örnek için anomali skoru döndüren anomaly_score() yazın."
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary predictions (0=normal, 1=attack) with shape (N,) int64."""
        raise NotImplementedError(
            "Kişi 2 görevi: theta eşiğine göre 0/1 tahmin döndüren predict() yazın."
        )
