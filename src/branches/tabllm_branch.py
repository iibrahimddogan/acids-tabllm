"""TabLLM tabular serialization & hidden-layer embedding branch (Part 3 — Kişi 3).

Adapts the TabLLM natural-language tabular serialization paradigm (Hegselmann et al.,
AISTATS 2023) from few-shot tabular classification to leakage-free intermediate
representation extraction for multi-modal fusion inside A-CIDS:

1. `serialize_row()` converts each non-label tabular record into a deterministic
   natural-language sentence using the TabLLM Text Template
   ("The <feature> is <value>."), stripping missing/sentinel tokens (e.g., Zeek "-")
   so all active attributes stay within the transformer token budget (`max_length`).
2. `TabLLMFeatureExtractor.extract()` passes serialized rows through a frozen
   pretrained language model (default `distilbert-base-uncased` per
   `configs/default.yaml`), extracts hidden states from `layer_index` (default `-1`),
   applies masked pooling (`mean`, `cls`, or `max`), and returns an `(N, D)`
   `np.float32` embedding matrix aligned 1-to-1 with `bundle.df` and `splits/*.npz`.

Leakage guarantee:
- Target/label columns are strictly forbidden and asserted against before serialization.
- Because serialization is strictly row-local and the backbone is frozen (no dataset-wide
  fitting), the single output file `embeddings/{dataset}_tabllm.npy` is completely
  invariant and leak-free across all 5 stratified seeds (42..46).
- For large datasets (e.g., VeReMi_Extension with ~2.71M aligned rows, ~7.8 GB float32 output),
  `extract()` streams serialization batch-by-batch and supports direct `.npy` memmap
  writing with checkpoint/resume to prevent OOM and survive Colab session resets.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
from pathlib import Path
from typing import Any, Collection, Sequence

import numpy as np
from tqdm.auto import tqdm

from src.data.datasets import LEAKAGE_COLS, DatasetBundle

# Always forbidden regardless of dataset
FORBIDDEN_LEAKAGE_COLS: frozenset[str] = frozenset(
    {c.lower() for c in LEAKAGE_COLS}
    | {
        "attack_cat",
        "attack_category",
        "attacker_type",
        "y",
        "_y_tmp",
    }
)

# Dataset-specific extra label/leakage columns (matches configs/default.yaml)
DATASET_EXTRA_LEAKAGE_COLS: dict[str, frozenset[str]] = {
    "ton_iot": frozenset({"type"}),
    "veremi_extension": frozenset(),
}

# Sentinel / empty values omitted during serialization to avoid wasting token budget
_SENTINEL_STRINGS: frozenset[str] = frozenset(
    {"", "-", "missing", "none", "null", "nan", "n/a", "na", "<na>"}
)

# Human-readable labels for real ToN-IoT (43 features), VeReMi_Extension (F2MD/Mendeley),
# and synthetic smoke-test columns.
COLUMN_LABELS: dict[str, str] = {
    # --- ToN-IoT (train_test_network.csv) ---
    "ts": "timestamp",
    "src_ip": "source IP",
    "src_port": "source port",
    "dst_ip": "destination IP",
    "dst_port": "destination port",
    "proto": "protocol",
    "service": "service",
    "duration": "duration",
    "src_bytes": "source bytes",
    "dst_bytes": "destination bytes",
    "conn_state": "connection state",
    "missed_bytes": "missed bytes",
    "src_pkts": "source packets",
    "src_ip_bytes": "source IP bytes",
    "dst_pkts": "destination packets",
    "dst_ip_bytes": "destination IP bytes",
    "dns_query": "DNS query",
    "dns_qclass": "DNS query class",
    "dns_qtype": "DNS query type",
    "dns_rcode": "DNS response code",
    "dns_aa": "DNS authoritative answer",
    "dns_rd": "DNS recursion desired",
    "dns_ra": "DNS recursion available",
    "dns_rejected": "DNS rejected",
    "ssl_version": "SSL version",
    "ssl_cipher": "SSL cipher",
    "ssl_resumed": "SSL resumed",
    "ssl_established": "SSL established",
    "ssl_subject": "SSL subject",
    "ssl_issuer": "SSL issuer",
    "http_trans_depth": "HTTP transaction depth",
    "http_method": "HTTP method",
    "http_uri": "HTTP URI",
    "http_version": "HTTP version",
    "http_request_body_len": "HTTP request body length",
    "http_response_body_len": "HTTP response body length",
    "http_status_code": "HTTP status code",
    "http_user_agent": "HTTP user agent",
    "http_orig_mime_types": "HTTP request MIME type",
    "http_resp_mime_types": "HTTP response MIME type",
    "weird_name": "anomaly flag",
    "weird_addl": "anomaly detail",
    "weird_notice": "anomaly notice",
    "service_log": "service log",
    # --- VeReMi_Extension (mixalldata_clean.csv & synthetic) ---
    "type": "message type",
    "msg_type": "message type",
    "rcvtime": "receive time",
    "sendtime": "send time",
    "sender": "sender ID",
    "senderpseudo": "sender pseudonym",
    "messageid": "message ID",
    "rss": "signal strength",
    "pos_x": "position X",
    "pos_y": "position Y",
    "pos_z": "position Z",
    "pos_0": "position X",
    "pos_1": "position Y",
    "pos_2": "position Z",
    "pos_noise_x": "position noise X",
    "pos_noise_y": "position noise Y",
    "pos_noise_z": "position noise Z",
    "pos_noise_0": "position noise X",
    "pos_noise_1": "position noise Y",
    "pos_noise_2": "position noise Z",
    "spd_x": "speed X",
    "spd_y": "speed Y",
    "spd_z": "speed Z",
    "spd_0": "speed X",
    "spd_1": "speed Y",
    "spd_2": "speed Z",
    "spd_noise_x": "speed noise X",
    "spd_noise_y": "speed noise Y",
    "spd_noise_z": "speed noise Z",
    "spd_noise_0": "speed noise X",
    "spd_noise_1": "speed noise Y",
    "spd_noise_2": "speed noise Z",
    "acl_x": "acceleration X",
    "acl_y": "acceleration Y",
    "acl_z": "acceleration Z",
    "acl_0": "acceleration X",
    "acl_1": "acceleration Y",
    "acl_2": "acceleration Z",
    "acl_noise_x": "acceleration noise X",
    "acl_noise_y": "acceleration noise Y",
    "acl_noise_z": "acceleration noise Z",
    "acl_noise_0": "acceleration noise X",
    "acl_noise_1": "acceleration noise Y",
    "acl_noise_2": "acceleration noise Z",
    "hed_x": "heading X",
    "hed_y": "heading Y",
    "hed_z": "heading Z",
    "hed_0": "heading X",
    "hed_1": "heading Y",
    "hed_2": "heading Z",
    "hed_noise_x": "heading noise X",
    "hed_noise_y": "heading noise Y",
    "hed_noise_z": "heading noise Z",
    "hed_noise_0": "heading noise X",
    "hed_noise_1": "heading noise Y",
    "hed_noise_2": "heading noise Z",
}

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_WHITESPACE_RE = re.compile(r"\s+")


def _humanize_col_name(col: str) -> str:
    """Convert a raw column name into a concise human-readable English phrase."""
    key = col.strip().lower()
    if key in COLUMN_LABELS:
        return COLUMN_LABELS[key]
    spaced = _CAMEL_BOUNDARY_RE.sub(" ", col.strip()).replace("_", " ").replace("-", " ")
    return _WHITESPACE_RE.sub(" ", spaced).strip().lower()


def _validate_no_leakage(
    feature_cols: Sequence[str],
    extra_forbidden_cols: Collection[str] | None = None,
) -> None:
    """Raise ValueError if any target/leakage column is present in `feature_cols`."""
    forbidden = set(FORBIDDEN_LEAKAGE_COLS)
    if extra_forbidden_cols:
        forbidden.update(c.lower() for c in extra_forbidden_cols)

    violating = [c for c in feature_cols if c.lower() in forbidden]
    if violating:
        raise ValueError(
            f"Data leakage violation: forbidden target/label column(s) passed to "
            f"TabLLM serialization: {violating}"
        )


def _format_value(val: object, max_value_chars: int = 80) -> str | None:
    """Format a scalar cell cleanly, returning None for missing/sentinel values."""
    if val is None or type(val).__name__ == "NAType":
        return None

    # Check booleans before int (bool is a subclass of int in Python)
    if isinstance(val, (bool, np.bool_)):
        return "true" if bool(val) else "false"

    if isinstance(val, (int, np.integer)):
        return str(int(val))

    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            return None
        if abs(fval) < 1e-12:
            return "0"
        if fval.is_integer() and abs(fval) < 1e15:
            return str(int(fval))
        abs_v = abs(fval)
        if 1e-3 <= abs_v < 1e6:
            return f"{fval:.4f}".rstrip("0").rstrip(".")
        return f"{fval:.4g}"

    text = _WHITESPACE_RE.sub(" ", str(val)).strip()
    if text.lower() in _SENTINEL_STRINGS:
        return None
    if len(text) > max_value_chars:
        text = text[: max_value_chars - 3].rstrip() + "..."
    return text


def serialize_row(
    row_dict: dict[str, object],
    feature_cols: list[str],
    *,
    extra_forbidden_cols: Collection[str] | None = None,
    max_value_chars: int = 80,
) -> str:
    """Convert a single non-label tabular row into a natural language prompt.

    Implements the TabLLM Text Template ("The <column> is <value>.") over
    non-missing attributes in `feature_cols`.

    Raises:
        ValueError: If `feature_cols` contains any forbidden target/label column.
    """
    _validate_no_leakage(feature_cols, extra_forbidden_cols=extra_forbidden_cols)

    clauses: list[str] = []
    for col in feature_cols:
        if col not in row_dict:
            continue
        formatted = _format_value(row_dict[col], max_value_chars=max_value_chars)
        if formatted is None:
            continue
        label = _humanize_col_name(col)
        clauses.append(f"The {label} is {formatted}.")

    if not clauses:
        return "No active attributes."
    return " ".join(clauses)


def _serialize_tuple(
    values: tuple[object, ...],
    labels: tuple[str, ...],
    max_value_chars: int = 80,
) -> str:
    """Fast tuple serializer guaranteed identical to `serialize_row`."""
    clauses: list[str] = []
    for label, val in zip(labels, values):
        formatted = _format_value(val, max_value_chars=max_value_chars)
        if formatted is None:
            continue
        clauses.append(f"The {label} is {formatted}.")
    if not clauses:
        return "No active attributes."
    return " ".join(clauses)


class TabLLMFeatureExtractor:
    """Extract intermediate hidden-state embeddings from a pretrained LLM (Part 3).

    Loads the tokenizer and transformer model lazily on first `extract()` call so
    importing this module remains lightweight and offline-safe.
    """

    VALID_POOLING: frozenset[str] = frozenset({"mean", "cls", "max"})

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        layer_index: int = -1,
        pooling: str = "mean",
        max_length: int = 256,
        batch_size: int = 64,
        device: str | None = None,
        deduplicate: bool = True,
        show_progress: bool = True,
        max_value_chars: int = 80,
    ) -> None:
        if pooling not in self.VALID_POOLING:
            raise ValueError(
                f"Unsupported pooling='{pooling}'. Must be one of {sorted(self.VALID_POOLING)}."
            )
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.model_name = model_name
        self.layer_index = int(layer_index)
        self.pooling = pooling
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.device = device
        self.deduplicate = bool(deduplicate)
        self.show_progress = bool(show_progress)
        self.max_value_chars = int(max_value_chars)

        self._tokenizer: Any = None
        self._model: Any = None
        self._hidden_size: int | None = None

    def _resolve_device(self) -> str:
        if self.device is not None:
            return self.device
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def _load_model(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            if self._hidden_size is None:
                self._hidden_size = int(self._model.config.hidden_size)
            return

        from transformers import AutoModel, AutoTokenizer

        device = self._resolve_device()
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        # Ensure decoder-only models without a pad token still support batched padding
        if self._tokenizer.pad_token is None and getattr(self._tokenizer, "eos_token", None):
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModel.from_pretrained(self.model_name)
        self._model.to(device)
        self._model.eval()
        self._hidden_size = int(self._model.config.hidden_size)

    def _pool_hidden(self, hidden: Any, attention_mask: Any) -> Any:
        """Pool token hidden states `(B, L, H)` into `(B, H)` according to `self.pooling`."""
        if self.pooling == "cls":
            return hidden[:, 0, :]

        if self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).type_as(hidden)  # (B, L, 1)
            summed = (hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            return summed / counts

        if self.pooling == "max":
            mask = attention_mask.unsqueeze(-1).bool()
            neg_inf = hidden.new_full((), -1e9)
            masked = hidden.masked_fill(~mask, neg_inf)
            return masked.max(dim=1).values

        raise ValueError(f"Unsupported pooling: {self.pooling}")

    def _encode_batch(self, batch_texts: list[str]) -> np.ndarray:
        """Encode one batch of serialized strings into `(B, H)` float32 embeddings."""
        import torch

        self._load_model()
        assert self._tokenizer is not None and self._model is not None

        device = self._resolve_device()
        use_amp = device.startswith("cuda") and torch.cuda.is_available()
        pad_mult = 8 if use_amp else None

        encoded = self._tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=self.max_length,
            pad_to_multiple_of=pad_mult,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        amp_ctx = torch.amp.autocast("cuda") if use_amp else contextlib.nullcontext()
        with torch.inference_mode():
            with amp_ctx:
                outputs = self._model(**encoded, output_hidden_states=True)
                hidden_states = getattr(outputs, "hidden_states", None)
                if hidden_states is None:
                    raise RuntimeError(
                        f"Model '{self.model_name}' did not return `hidden_states`."
                    )
                try:
                    selected = hidden_states[self.layer_index]
                except IndexError as exc:
                    raise IndexError(
                        f"layer_index={self.layer_index} out of range for model "
                        f"'{self.model_name}' with {len(hidden_states)} hidden state tensors."
                    ) from exc

                pooled = self._pool_hidden(selected, encoded["attention_mask"])

        return pooled.float().cpu().numpy().astype(np.float32, copy=False)

    def _select_feature_cols(self, bundle: DatasetBundle) -> list[str]:
        """Determine ordered, strictly non-label feature columns from `bundle`."""
        allowed = (
            set(bundle.numeric_cols)
            | set(bundle.categorical_cols)
            | set(bundle.textual_cols)
        )
        extra_forbidden = set(DATASET_EXTRA_LEAKAGE_COLS.get(bundle.dataset_name, frozenset()))
        if bundle.label_col:
            extra_forbidden.add(bundle.label_col.lower())

        feature_cols = [c for c in bundle.df.columns if c in allowed]
        if not feature_cols:
            raise ValueError(
                f"DatasetBundle '{bundle.dataset_name}' has no usable non-label feature columns."
            )
        _validate_no_leakage(feature_cols, extra_forbidden_cols=extra_forbidden)
        return feature_cols

    def _checkpoint_meta_path(self, output_path: Path) -> Path:
        return output_path.with_suffix(output_path.suffix + ".ckpt.json")

    def _expected_ckpt_signature(self, n_rows: int, hidden_size: int) -> dict[str, Any]:
        return {
            "total_rows": int(n_rows),
            "hidden_size": int(hidden_size),
            "model_name": self.model_name,
            "layer_index": self.layer_index,
            "pooling": self.pooling,
            "max_length": self.max_length,
        }

    def _save_checkpoint(self, ckpt_path: Path, signature: dict[str, Any], completed: int) -> None:
        payload = dict(signature)
        payload["completed_rows"] = int(completed)
        tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(ckpt_path)

    def measure_token_stats(
        self,
        bundle: DatasetBundle,
        sample_size: int = 1000,
    ) -> dict[str, float]:
        """Compute empirical serialized token length statistics on up to `sample_size` rows."""
        self._load_model()
        assert self._tokenizer is not None

        feature_cols = self._select_feature_cols(bundle)
        labels = tuple(_humanize_col_name(c) for c in feature_cols)
        n_rows = len(bundle.df)
        n_sample = min(n_rows, max(1, sample_size))
        step = max(1, n_rows // n_sample)
        sub_df = bundle.df.iloc[::step].iloc[:n_sample][feature_cols]

        texts = [
            _serialize_tuple(row, labels, max_value_chars=self.max_value_chars)
            for row in sub_df.itertuples(index=False, name=None)
        ]
        encoded = self._tokenizer(texts, truncation=False, add_special_tokens=True)
        lengths = np.array([len(ids) for ids in encoded["input_ids"]], dtype=np.int64)
        truncated_pct = float((lengths > self.max_length).mean() * 100.0)
        return {
            "sample_size": float(len(lengths)),
            "min_tokens": float(lengths.min()),
            "median_tokens": float(np.median(lengths)),
            "p95_tokens": float(np.percentile(lengths, 95)),
            "max_tokens": float(lengths.max()),
            "truncated_pct": truncated_pct,
        }

    def _encode_with_optional_dedup(
        self,
        sub_df: Any,
        labels: tuple[str, ...],
        out: np.ndarray,
        ckpt_path: Path | None = None,
        ckpt_signature: dict[str, Any] | None = None,
        checkpoint_every: int = 50_000,
    ) -> None:
        """Encode medium-sized datasets with deduplication if repeated rows are common."""
        n_rows = len(sub_df)
        sample_n = min(n_rows, 5_000)
        sample_texts = [
            _serialize_tuple(row, labels, max_value_chars=self.max_value_chars)
            for row in sub_df.iloc[:sample_n].itertuples(index=False, name=None)
        ]
        unique_ratio = len(set(sample_texts)) / max(1, sample_n)

        if unique_ratio >= 0.80:
            self._encode_streaming(
                sub_df,
                labels,
                out,
                start_row=0,
                ckpt_path=ckpt_path,
                ckpt_signature=ckpt_signature,
                checkpoint_every=checkpoint_every,
            )
            return

        # Deduplicate full text list when substantial repetition is detected
        all_texts = [
            _serialize_tuple(row, labels, max_value_chars=self.max_value_chars)
            for row in sub_df.itertuples(index=False, name=None)
        ]
        unique_texts = list(dict.fromkeys(all_texts))
        if len(unique_texts) >= int(0.80 * n_rows):
            self._encode_streaming(
                sub_df,
                labels,
                out,
                start_row=0,
                ckpt_path=ckpt_path,
                ckpt_signature=ckpt_signature,
                checkpoint_every=checkpoint_every,
            )
            return

        index_map = {txt: idx for idx, txt in enumerate(unique_texts)}
        inverse_idx = np.fromiter(
            (index_map[txt] for txt in all_texts), dtype=np.int64, count=n_rows
        )

        hidden_size = out.shape[1]
        unique_emb = np.empty((len(unique_texts), hidden_size), dtype=np.float32)
        pbar = tqdm(
            total=len(unique_texts),
            desc=f"TabLLM ({self.model_name}, dedup)",
            disable=not self.show_progress,
            unit="uniq",
        )
        try:
            for start in range(0, len(unique_texts), self.batch_size):
                end = min(start + self.batch_size, len(unique_texts))
                unique_emb[start:end] = self._encode_batch(unique_texts[start:end])
                pbar.update(end - start)
        finally:
            pbar.close()

        # Fill output in chunks to avoid duplicating full array in RAM
        chunk_rows = 65_536
        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            out[start:end] = unique_emb[inverse_idx[start:end]]

    def _encode_streaming(
        self,
        sub_df: Any,
        labels: tuple[str, ...],
        out: np.ndarray,
        start_row: int = 0,
        ckpt_path: Path | None = None,
        ckpt_signature: dict[str, Any] | None = None,
        checkpoint_every: int = 50_000,
    ) -> None:
        """Stream serialization and encoding batch-by-batch with constant memory."""
        n_rows = len(sub_df)
        if start_row >= n_rows:
            return

        row_iter = sub_df.iloc[start_row:].itertuples(index=False, name=None)
        pbar = tqdm(
            total=n_rows,
            initial=start_row,
            desc=f"TabLLM ({self.model_name})",
            disable=not self.show_progress,
            unit="row",
        )

        cursor = start_row
        since_ckpt = 0
        batch_texts: list[str] = []

        try:
            for row in row_iter:
                batch_texts.append(
                    _serialize_tuple(row, labels, max_value_chars=self.max_value_chars)
                )
                if len(batch_texts) == self.batch_size:
                    emb = self._encode_batch(batch_texts)
                    end = cursor + len(batch_texts)
                    out[cursor:end] = emb
                    pbar.update(len(batch_texts))
                    since_ckpt += len(batch_texts)
                    cursor = end
                    batch_texts.clear()

                    if (
                        ckpt_path is not None
                        and ckpt_signature is not None
                        and checkpoint_every > 0
                        and since_ckpt >= checkpoint_every
                    ):
                        if hasattr(out, "flush"):
                            out.flush()
                        self._save_checkpoint(ckpt_path, ckpt_signature, cursor)
                        since_ckpt = 0

            if batch_texts:
                emb = self._encode_batch(batch_texts)
                end = cursor + len(batch_texts)
                out[cursor:end] = emb
                pbar.update(len(batch_texts))
                cursor = end
                batch_texts.clear()
        finally:
            pbar.close()

        if hasattr(out, "flush"):
            out.flush()
        if ckpt_path is not None and ckpt_signature is not None:
            self._save_checkpoint(ckpt_path, ckpt_signature, cursor)

    def _verify_finite(self, arr: np.ndarray, chunk_rows: int = 100_000) -> None:
        """Check finiteness in chunks so memmap arrays never get copied into RAM."""
        for start in range(0, len(arr), chunk_rows):
            end = min(start + chunk_rows, len(arr))
            if not np.isfinite(arr[start:end]).all():
                raise RuntimeError(
                    f"TabLLM embeddings contain NaN or Inf values in rows [{start}, {end})."
                )

    def extract(
        self,
        bundle: DatasetBundle,
        train_idx: np.ndarray | None = None,
        *,
        output_path: str | Path | None = None,
        checkpoint_every: int = 50_000,
        resume: bool = True,
    ) -> np.ndarray:
        """Return `(N, D)` float32 TabLLM embeddings aligned with `bundle.df` rows.

        Notes:
        - Uses only non-label columns from `bundle.df` (`numeric_cols`, `categorical_cols`,
          and `textual_cols`); `bundle.y` and label columns are strictly forbidden.
        - `train_idx` is accepted and validated for API compatibility, but the frozen LLM
          backbone performs zero dataset-level fitting so the resulting single file
          `embeddings/{dataset}_tabllm.npy` is strictly leak-free across all 5 seeds.
        - If `output_path` is provided, writes directly to a valid `.npy` memmap on disk
          with periodic checkpointing/resume so 3.19M-row datasets never OOM.
        """
        n_rows = len(bundle.df)
        if n_rows == 0:
            raise ValueError("Cannot extract TabLLM embeddings from an empty DatasetBundle.")

        if train_idx is not None:
            train_arr = np.asarray(train_idx)
            if train_arr.size > 0 and (
                int(train_arr.min()) < 0 or int(train_arr.max()) >= n_rows
            ):
                raise ValueError(
                    f"train_idx contains out-of-bounds indices for dataset of length {n_rows}."
                )

        feature_cols = self._select_feature_cols(bundle)
        labels = tuple(_humanize_col_name(c) for c in feature_cols)
        sub_df = bundle.df[feature_cols]

        self._load_model()
        assert self._hidden_size is not None
        hidden_size = self._hidden_size

        start_row = 0
        ckpt_path: Path | None = None
        ckpt_signature: dict[str, Any] | None = None

        if output_path is not None:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            ckpt_path = self._checkpoint_meta_path(out_file)
            ckpt_signature = self._expected_ckpt_signature(n_rows, hidden_size)

            can_resume = False
            if resume and out_file.exists() and ckpt_path.exists():
                try:
                    meta = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    if all(meta.get(k) == v for k, v in ckpt_signature.items()):
                        saved_done = int(meta.get("completed_rows", 0))
                        if 0 < saved_done <= n_rows:
                            can_resume = True
                            start_row = saved_done
                except (OSError, ValueError, KeyError):
                    can_resume = False

            if can_resume:
                out: np.ndarray = np.lib.format.open_memmap(out_file, mode="r+")
                if out.shape != (n_rows, hidden_size) or out.dtype != np.float32:
                    can_resume = False
                    start_row = 0
            if not can_resume:
                out = np.lib.format.open_memmap(
                    out_file,
                    mode="w+",
                    dtype=np.float32,
                    shape=(n_rows, hidden_size),
                )
        else:
            out = np.empty((n_rows, hidden_size), dtype=np.float32)

        # Use dedup only when starting fresh on medium datasets (<= 500k rows)
        if self.deduplicate and start_row == 0 and n_rows <= 500_000:
            self._encode_with_optional_dedup(
                sub_df,
                labels,
                out,
                ckpt_path=ckpt_path,
                ckpt_signature=ckpt_signature,
                checkpoint_every=checkpoint_every,
            )
            if hasattr(out, "flush"):
                out.flush()
        else:
            self._encode_streaming(
                sub_df=sub_df,
                labels=labels,
                out=out,
                start_row=start_row,
                ckpt_path=ckpt_path,
                ckpt_signature=ckpt_signature,
                checkpoint_every=checkpoint_every,
            )

        self._verify_finite(out)

        if ckpt_path is not None and ckpt_path.exists():
            ckpt_path.unlink(missing_ok=True)

        return out
