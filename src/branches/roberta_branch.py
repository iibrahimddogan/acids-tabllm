"""RoBERTa textual feature extraction branch (Part 1)."""

from typing import Sequence

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


class RoBERTaFeatureExtractor:
    """Extract fixed-size mean-pooled RoBERTa embeddings from text inputs.

    Loads the pretrained tokenizer and model lazily on first `extract()` call
    so importing this module stays lightweight and offline-safe.
    """

    def __init__(
        self,
        model_name: str = "roberta-base",
        max_length: int = 128,
        batch_size: int = 128,
        device: str | None = None,
        deduplicate: bool = True,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.deduplicate = deduplicate
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = None
        self._model = None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()

    @torch.no_grad()
    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        self._load_model()
        assert self._tokenizer is not None and self._model is not None

        hidden_size = int(self._model.config.hidden_size)
        out = np.empty((len(texts), hidden_size), dtype=np.float32)
        use_amp = self.device.startswith("cuda") and torch.cuda.is_available()

        for start in range(0, len(texts), self.batch_size):
            end = min(start + self.batch_size, len(texts))
            batch_texts = texts[start:end]
            encoded = self._tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=self.max_length,
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = self._model(**encoded)
                hidden = outputs.last_hidden_state  # (B, L, H)

            mask = encoded["attention_mask"].unsqueeze(-1).type_as(hidden)  # (B, L, 1)
            summed = (hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            out[start:end] = (summed / counts).float().cpu().numpy()

        return out

    def extract(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of texts into an (N, D) float32 embedding matrix."""
        if len(texts) == 0:
            raise ValueError("Cannot extract RoBERTa embeddings from an empty text list.")

        text_list = [str(t) for t in texts]
        if self.deduplicate:
            unique_texts = list(dict.fromkeys(text_list))
            # Only use deduplication lookup if it actually saves significant work/memory
            if len(unique_texts) < int(0.8 * len(text_list)):
                index_map = {txt: idx for idx, txt in enumerate(unique_texts)}
                inverse_idx = np.array([index_map[txt] for txt in text_list], dtype=np.int64)
                unique_emb = self._encode_texts(unique_texts)
                embeddings = unique_emb[inverse_idx]
            else:
                embeddings = self._encode_texts(text_list)
        else:
            embeddings = self._encode_texts(text_list)

        if not np.isfinite(embeddings).all():
            raise RuntimeError("RoBERTa embeddings contain NaN or Inf values.")
        return embeddings
