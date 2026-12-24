"""Unit and synthetic integration tests for Part 3 (TabLLM branch — Kişi 3).

Runs cleanly both in lightweight environments (without PyTorch installed) and in
full GPU/Colab environments (with PyTorch & Transformers installed).
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_tabllm_module() -> Any:
    """Import `src.branches.tabllm_branch` even if `torch` is not installed locally."""
    if importlib.util.find_spec("torch") is not None:
        from src.branches import tabllm_branch

        return tabllm_branch

    # Avoid executing src/branches/__init__.py (which imports torch via Part 1 branches)
    pkg_name = "src.branches"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(PROJECT_ROOT / "src" / "branches")]
        sys.modules[pkg_name] = pkg

    mod_name = "src.branches.tabllm_branch"
    if mod_name in sys.modules:
        return sys.modules[mod_name]

    spec = importlib.util.spec_from_file_location(
        mod_name, PROJECT_ROOT / "src" / "branches" / "tabllm_branch.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


tabllm_mod = _load_tabllm_module()
TabLLMFeatureExtractor = tabllm_mod.TabLLMFeatureExtractor
serialize_row = tabllm_mod.serialize_row
_serialize_tuple = tabllm_mod._serialize_tuple
_humanize_col_name = tabllm_mod._humanize_col_name
DATASET_EXTRA_LEAKAGE_COLS = tabllm_mod.DATASET_EXTRA_LEAKAGE_COLS

from src.config import load_config
from src.data.datasets import DatasetBundle, make_synthetic_bundle
from src.data.splits import create_and_save_splits, load_split


class _MockTabLLMExtractor(TabLLMFeatureExtractor):
    """Deterministic mock backbone that produces realistic `(B, D)` float32 embeddings.

    Exercises serialization, leakage checks, deduplication, streaming, memmap output,
    checkpoint/resume, and finiteness verification without downloading HF weights.
    """

    def __init__(self, hidden_size: int = 32, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._mock_hidden_size = hidden_size
        self.encode_calls: int = 0
        self.encoded_count: int = 0

    def _load_model(self) -> None:
        self._hidden_size = self._mock_hidden_size
        self._model = object()
        self._tokenizer = self._mock_tokenize

    @staticmethod
    def _mock_tokenize(texts: list[str], **_kwargs: Any) -> dict[str, list[list[int]]]:
        return {"input_ids": [[101] + list(range(len(t.split()))) + [102] for t in texts]}

    def _encode_batch(self, batch_texts: list[str]) -> np.ndarray:
        self.encode_calls += 1
        self.encoded_count += len(batch_texts)
        out = np.empty((len(batch_texts), self._mock_hidden_size), dtype=np.float32)
        for i, txt in enumerate(batch_texts):
            digest = hashlib.sha256(f"{self.layer_index}:{self.pooling}:{txt}".encode()).digest()
            seed = int.from_bytes(digest[:8], "little")
            rng = np.random.default_rng(seed)
            out[i] = rng.standard_normal(self._mock_hidden_size).astype(np.float32)
        return out


# ---------------------------------------------------------------------------
# 1. Serialization & Data Leakage Guards
# ---------------------------------------------------------------------------


def test_serialize_row_basic_formatting_and_sentinels() -> None:
    row = {
        "proto": "tcp",
        "service": "http",
        "duration": 1.25000,
        "src_bytes": 512.0,
        "dst_bytes": 0.0,
        "http_method": "-",
        "ssl_version": "missing",
        "weird_name": None,
        "pos_x": float("nan"),
        "dns_AA": True,
    }
    cols = list(row.keys())
    text = serialize_row(row, cols)

    assert "The protocol is tcp." in text
    assert "The service is http." in text
    assert "The duration is 1.25." in text
    assert "The source bytes is 512." in text
    assert "The destination bytes is 0." in text
    assert "The DNS authoritative answer is true." in text
    # Sentinels and NaNs must be omitted to protect token budget
    assert "HTTP method" not in text
    assert "SSL version" not in text
    assert "anomaly flag" not in text
    assert "position X" not in text


def test_serialize_row_truncates_overly_long_text_fields() -> None:
    long_ua = "Mozilla/5.0 " + ("X" * 200)
    text = serialize_row({"http_user_agent": long_ua}, ["http_user_agent"], max_value_chars=40)
    assert text.startswith("The HTTP user agent is Mozilla/5.0 ")
    assert text.endswith("....")
    assert len(text) < 80


def test_serialize_row_all_missing_fallback() -> None:
    text = serialize_row({"a": "-", "b": None, "c": float("nan")}, ["a", "b", "c"])
    assert text == "No active attributes."


@pytest.mark.parametrize(
    "bad_col",
    ["label", "LABEL", "class", "attack", "attack_type", "attackerType", "target", "is_attack"],
)
def test_serialize_row_rejects_leakage_columns(bad_col: str) -> None:
    with pytest.raises(ValueError, match="Data leakage violation"):
        serialize_row({"proto": "tcp", bad_col: 1}, ["proto", bad_col])


def test_serialize_row_respects_dataset_specific_type_column() -> None:
    # In ToN-IoT, 'type' is the multi-class attack label and must be blocked
    with pytest.raises(ValueError, match="Data leakage violation"):
        serialize_row(
            {"proto": "tcp", "type": "ddos"},
            ["proto", "type"],
            extra_forbidden_cols=DATASET_EXTRA_LEAKAGE_COLS["ton_iot"],
        )
    # In VeReMi_Extension, 'type' is the benign BSM message type (e.g., 3)
    veremi_txt = serialize_row(
        {"type": 3, "spd_0": 14.5},
        ["type", "spd_0"],
        extra_forbidden_cols=DATASET_EXTRA_LEAKAGE_COLS["veremi_extension"],
    )
    assert veremi_txt == "The message type is 3. The speed X is 14.5."


def test_fast_tuple_serializer_matches_serialize_row_exactly() -> None:
    for ds_name in ("veremi_extension", "ton_iot"):
        bundle = make_synthetic_bundle(ds_name, n_samples=50, seed=42)
        fcols = list(bundle.df.columns)
        labels = tuple(_humanize_col_name(c) for c in fcols)
        for idx, row_tuple in enumerate(bundle.df[fcols].itertuples(index=False, name=None)):
            row_dict = bundle.df.iloc[idx][fcols].to_dict()
            s_dict = serialize_row(row_dict, fcols)
            s_tuple = _serialize_tuple(row_tuple, labels)
            assert s_dict == s_tuple


# ---------------------------------------------------------------------------
# 2. Extractor Contract, Leakage Invariance, Dedup, Memmap & Checkpointing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ds_name", ["veremi_extension", "ton_iot"])
def test_synthetic_end_to_end_contract_and_seed_invariance(
    ds_name: str, tmp_path: Path
) -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    tcfg = cfg["branches"]["tabllm"]

    bundle = make_synthetic_bundle(ds_name, n_samples=200, seed=42)
    split_paths = create_and_save_splits(
        y=bundle.y,
        dataset_name=ds_name,
        out_dir=tmp_path / "splits",
        seeds=[42, 43],
    )
    split42 = load_split(split_paths[0])
    split43 = load_split(split_paths[1])

    out_path = tmp_path / "embeddings" / f"{ds_name}_tabllm.npy"
    ext = _MockTabLLMExtractor(
        hidden_size=24,
        model_name=tcfg["model_name"],
        layer_index=tcfg["layer_index"],
        pooling=tcfg["pooling"],
        max_length=tcfg["max_length"],
        batch_size=32,
        show_progress=False,
    )

    emb42 = ext.extract(bundle, split42["train_idx"], output_path=out_path)
    emb43 = ext.extract(bundle, split43["train_idx"])

    # INTERFACE.md contract assertions
    assert emb42.shape == (200, 24)
    assert emb42.dtype == np.float32
    assert np.isfinite(emb42).all()
    # Frozen LLM + row-local serialization => strictly identical across seeds (zero leakage!)
    np.testing.assert_array_equal(emb42, emb43)

    # Close memmap handle before verifying reloaded .npy on disk
    if hasattr(emb42, "_mmap") and emb42._mmap is not None:
        emb42._mmap.close()
    del emb42

    reloaded = np.load(out_path)
    assert reloaded.shape == (200, 24)
    assert reloaded.dtype == np.float32
    assert len(reloaded) == len(split42["row_ids"])
    np.testing.assert_array_equal(reloaded, emb43)
    # Checkpoint metadata must be cleaned up upon completion
    assert not out_path.with_suffix(".npy.ckpt.json").exists()


def test_deduplication_saves_compute_and_preserves_exact_rows() -> None:
    df = pd.DataFrame(
        {
            "proto": ["tcp", "udp", "tcp", "udp"] * 25,
            "service": ["http", "dns", "http", "dns"] * 25,
            "src_bytes": [100, 200, 100, 200] * 25,
        }
    )
    bundle = DatasetBundle(
        df=df,
        y=np.zeros(len(df), dtype=np.int64),
        entity_ids=np.array(["e0"] * len(df)),
        timestamps=np.arange(len(df), dtype=np.float64),
        numeric_cols=["src_bytes"],
        categorical_cols=["proto", "service"],
        textual_cols=[],
        label_col="label",
        dataset_name="ton_iot",
    )

    ext_dedup = _MockTabLLMExtractor(
        hidden_size=16, batch_size=16, deduplicate=True, show_progress=False
    )
    ext_stream = _MockTabLLMExtractor(
        hidden_size=16, batch_size=16, deduplicate=False, show_progress=False
    )

    emb_dedup = ext_dedup.extract(bundle)
    emb_stream = ext_stream.extract(bundle)

    assert ext_dedup.encoded_count == 2  # Only 2 unique rows encoded instead of 100
    assert ext_stream.encoded_count == 100
    np.testing.assert_array_equal(emb_dedup, emb_stream)


def test_memmap_checkpoint_and_resume(tmp_path: Path) -> None:
    bundle = make_synthetic_bundle("veremi_extension", n_samples=120, seed=7)
    out_path = tmp_path / "veremi_tabllm.npy"

    # Simulate an interrupted run that fails after encoding 64 rows
    class _InterruptingExtractor(_MockTabLLMExtractor):
        def _encode_batch(self, batch_texts: list[str]) -> np.ndarray:
            if self.encoded_count >= 64:
                raise KeyboardInterrupt("Simulated Colab disconnect")
            return super()._encode_batch(batch_texts)

    interrupted = _InterruptingExtractor(
        hidden_size=16, batch_size=32, deduplicate=False, show_progress=False
    )
    with pytest.raises(KeyboardInterrupt):
        interrupted.extract(bundle, output_path=out_path, checkpoint_every=32, resume=True)

    ckpt_file = out_path.with_suffix(".npy.ckpt.json")
    assert ckpt_file.exists()

    # Resume with healthy extractor — should only encode remaining 56 rows (120 - 64)
    resumed = _MockTabLLMExtractor(
        hidden_size=16, batch_size=32, deduplicate=False, show_progress=False
    )
    emb_resumed = resumed.extract(bundle, output_path=out_path, checkpoint_every=32, resume=True)
    assert resumed.encoded_count == 56
    assert not ckpt_file.exists()

    # Compare against clean single-pass reference
    ref = _MockTabLLMExtractor(
        hidden_size=16, batch_size=32, deduplicate=False, show_progress=False
    )
    emb_ref = ref.extract(bundle)
    np.testing.assert_array_equal(emb_resumed, emb_ref)

    if hasattr(emb_resumed, "_mmap") and emb_resumed._mmap is not None:
        emb_resumed._mmap.close()


def test_extractor_rejects_leaked_ton_iot_type_column() -> None:
    df = pd.DataFrame({"proto": ["tcp", "udp"], "type": ["normal", "ddos"]})
    bundle = DatasetBundle(
        df=df,
        y=np.array([0, 1], dtype=np.int64),
        entity_ids=np.array(["1.1.1.1", "1.1.1.2"]),
        timestamps=np.array([1.0, 2.0]),
        numeric_cols=[],
        categorical_cols=["proto", "type"],
        textual_cols=[],
        label_col="label",
        dataset_name="ton_iot",
    )
    ext = _MockTabLLMExtractor(hidden_size=8, show_progress=False)
    with pytest.raises(ValueError, match="Data leakage violation"):
        ext.extract(bundle)


def test_extractor_rejects_invalid_init_args_and_bounds() -> None:
    with pytest.raises(ValueError, match="Unsupported pooling"):
        TabLLMFeatureExtractor(pooling="sum")
    with pytest.raises(ValueError, match="max_length"):
        TabLLMFeatureExtractor(max_length=0)
    with pytest.raises(ValueError, match="batch_size"):
        TabLLMFeatureExtractor(batch_size=-1)

    bundle = make_synthetic_bundle("ton_iot", n_samples=20)
    ext = _MockTabLLMExtractor(hidden_size=8, show_progress=False)
    with pytest.raises(ValueError, match="out-of-bounds"):
        ext.extract(bundle, train_idx=np.array([0, 1, 999]))


def test_measure_token_stats_works() -> None:
    bundle = make_synthetic_bundle("ton_iot", n_samples=60, seed=42)
    ext = _MockTabLLMExtractor(hidden_size=8, max_length=256, show_progress=False)
    stats = ext.measure_token_stats(bundle, sample_size=30)
    assert stats["sample_size"] == 30.0
    assert stats["min_tokens"] > 0
    assert stats["max_tokens"] >= stats["median_tokens"] >= stats["min_tokens"]
    assert 0.0 <= stats["truncated_pct"] <= 100.0


def test_d8fc250_aligned_ratio_bundle_compatibility() -> None:
    """Verify TabLLM extraction aligns seamlessly with d8fc250's 76:24 subsampled bundle."""
    from src.data.datasets import _prepare_bundle

    rng = np.random.default_rng(42)
    n_normal, n_attack = 76, 120  # Inverted ratio like raw train_test_network.csv
    y_raw = np.array([0] * n_normal + [1] * n_attack)
    types_raw = np.array(
        ["normal"] * n_normal
        + list(rng.choice(["dos", "ddos", "scanning", "mitm"], size=n_attack))
    )
    raw_df = pd.DataFrame(
        {
            "src_ip": [f"10.0.0.{i % 10}" for i in range(n_normal + n_attack)],
            "ts": np.arange(n_normal + n_attack),
            "proto": rng.choice(["tcp", "udp"], size=n_normal + n_attack),
            "service": rng.choice(["http", "dns", "-"], size=n_normal + n_attack),
            "src_bytes": rng.integers(0, 2000, size=n_normal + n_attack),
            "label": y_raw,
            "type": types_raw,
        }
    )
    bundle = _prepare_bundle(
        raw_df=raw_df,
        dataset_name="ton_iot",
        label_col="label",
        entity_col="src_ip",
        timestamp_col="ts",
        extra_leakage_cols=["type"],
        target_attack_ratio=0.24,
        balance_seed=42,
        stratify_attack_col="type",
        roberta_text_cols=["proto", "service"],
    )
    assert len(bundle.df) == 100  # 76 normal + 24 attack
    assert "type" not in bundle.df.columns
    assert "label" not in bundle.df.columns
    assert bundle.roberta_text_cols == ["proto", "service"]

    ext = _MockTabLLMExtractor(hidden_size=16, batch_size=32, show_progress=False)
    emb = ext.extract(bundle)
    assert emb.shape == (100, 16)
    assert emb.dtype == np.float32
    assert np.isfinite(emb).all()

