"""TabLLM tabular serialization & hidden-layer embedding branch (Part 3 — Kişi 3).

Bu dosya Kişi 3'ün sorumluluğundadır.
Hedef:
1. Tablo satırlarını hedef etiket (`label`) olmadan doğal dil cümlesine çevirmek (`serialize_row`).
2. Önceden eğitilmiş dil modelinden sınıflandırma etiketi yerine ara katman embedding'i
   çıkarmak (`TabLLMFeatureExtractor.extract`) ve `(N, D)` float32 dizi döndürmek.
"""

import numpy as np

from src.data.datasets import DatasetBundle


def serialize_row(row_dict: dict[str, object], feature_cols: list[str]) -> str:
    """Convert a single non-label tabular row into a natural language prompt.

    Kişi 3 burada `feature_cols` içindeki sütun adlarını ve değerlerini okunaklı
    bir cümleye çevirmelidir (ör. "Speed is 12.4, protocol is tcp, ...").
    ÖNEMLİ: `label` / hedef etiket sütunu kesinlikle kullanılmamalıdır.
    """
    raise NotImplementedError(
        "Kişi 3 görevi: Tabular satırı (etiket olmadan) doğal dil cümlesine çeviren "
        "serialize_row() fonksiyonunu yazın."
    )


class TabLLMFeatureExtractor:
    """Extract intermediate hidden-state embeddings from a pretrained LLM (Part 3)."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        layer_index: int = -1,
        pooling: str = "mean",
        max_length: int = 256,
        batch_size: int = 64,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.layer_index = layer_index
        self.pooling = pooling
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device

    def extract(self, bundle: DatasetBundle, train_idx: np.ndarray) -> np.ndarray:
        """Return (N, D) float32 TabLLM embeddings aligned with `bundle.df` rows.

        Notlar:
        - `bundle.df` içinden yalnızca `bundle.numeric_cols + bundle.categorical_cols`
          (ve gerekiyorsa `bundle.textual_cols`) kullanın; `bundle.y` kesinlikle yasaktır.
        - Eğer model veya ölçekleme eğitim verisine ihtiyaç duyarsa sadece `train_idx` kullanın.
        - Çıktı `np.float32`, şekil `(len(bundle.df), D)`, sıfır `NaN`/`Inf` olmalıdır.
        """
        raise NotImplementedError(
            "Kişi 3 görevi: TabLLM ara katman embedding'lerini (N, D) float32 olarak "
            "üreten TabLLMFeatureExtractor.extract() metodunu yazın."
        )
