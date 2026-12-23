"""Dataset loaders, leakage guards, and synthetic smoke-test generators."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LEAKAGE_COLS = {
    "label",
    "attack",
    "attackertype",
    "attack_type",
    "class",
    "target",
    "is_attack",
}


@dataclass
class DatasetBundle:
    """Container for a deterministically ordered, leakage-free dataset."""

    df: pd.DataFrame
    y: np.ndarray
    entity_ids: np.ndarray
    timestamps: np.ndarray
    numeric_cols: list[str]
    categorical_cols: list[str]
    textual_cols: list[str]
    label_col: str
    dataset_name: str
    roberta_text_cols: list[str] | None = None


def _read_tabular_files(raw_dir: Path, max_rows: int | None = None) -> pd.DataFrame:
    """Read CSV or Parquet files from a raw dataset directory."""
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {raw_dir}. "
            "See data/README.md or pass --synthetic for smoke-testing."
        )
    files = sorted(
        list(raw_dir.glob("*.csv"))
        + list(raw_dir.glob("*.parquet"))
        + list(raw_dir.glob("*.pq"))
    )
    if not files:
        raise FileNotFoundError(f"No CSV or Parquet files found in {raw_dir}")

    frames: list[pd.DataFrame] = []
    rows_read = 0
    for fpath in files:
        remaining = None if max_rows is None else max(0, max_rows - rows_read)
        if remaining == 0:
            break
        if fpath.suffix.lower() == ".csv":
            part = pd.read_csv(fpath, nrows=remaining, low_memory=False)
        else:
            part = pd.read_parquet(fpath)
            if remaining is not None:
                part = part.iloc[:remaining]
        frames.append(part)
        rows_read += len(part)

    return pd.concat(frames, ignore_index=True)


def _extract_binary_labels(df: pd.DataFrame, label_col: str) -> np.ndarray:
    """Convert raw label column into binary int64 array (0=normal, 1=attack)."""
    if label_col not in df.columns:
        # Fallback: case-insensitive match
        lower_map = {c.lower(): c for c in df.columns}
        if label_col.lower() in lower_map:
            label_col = lower_map[label_col.lower()]
        else:
            raise KeyError(f"Label column '{label_col}' not found in columns: {list(df.columns)}")

    series = df[label_col]
    if pd.api.types.is_numeric_dtype(series):
        return (series.fillna(0).to_numpy(dtype=np.float64) != 0).astype(np.int64)

    norm_str = series.astype(str).str.strip().str.lower()
    normal_tokens = {"0", "normal", "benign", "genuine", "false"}
    return (~norm_str.isin(normal_tokens)).astype(np.int64)


def _resolve_col(df: pd.DataFrame, preferred: str, fallbacks: list[str]) -> str | None:
    """Find a column name case-insensitively or from fallback candidates."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in [preferred, *fallbacks]:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _align_attack_ratio(
    df: pd.DataFrame,
    y: np.ndarray,
    target_attack_ratio: float | None,
    balance_seed: int = 42,
    stratify_col: str | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Deterministically downsample majority attacks to match the paper's attack ratio.

    Keeps all normal rows (`y == 0`) and samples attack rows (`y == 1`) proportionally
    across attack subtypes (if `stratify_col` exists) so unsupervised FEIF sees
    normal traffic as the majority class, matching Frimpong et al. (2025).
    """
    if target_attack_ratio is None:
        return df, y

    normal_idx = np.flatnonzero(y == 0)
    attack_idx = np.flatnonzero(y == 1)
    if len(normal_idx) == 0 or len(attack_idx) == 0:
        return df, y

    desired_attacks = int(round(len(normal_idx) * target_attack_ratio / (1.0 - target_attack_ratio)))
    if desired_attacks >= len(attack_idx):
        return df, y

    rng = np.random.default_rng(balance_seed)
    if stratify_col and stratify_col in df.columns:
        subtypes = df.iloc[attack_idx][stratify_col].astype(str).to_numpy()
        unique_types, counts = np.unique(subtypes, return_counts=True)
        chosen_parts: list[np.ndarray] = []
        allocated = 0
        for i, (stype, cnt) in enumerate(zip(unique_types, counts)):
            type_idx = attack_idx[subtypes == stype]
            if i == len(unique_types) - 1:
                k = max(1, min(len(type_idx), desired_attacks - allocated))
            else:
                k = max(1, min(len(type_idx), int(round(desired_attacks * (cnt / len(attack_idx))))))
            chosen_parts.append(rng.choice(type_idx, size=k, replace=False))
            allocated += k
        chosen_attacks = np.concatenate(chosen_parts)
    else:
        chosen_attacks = rng.choice(attack_idx, size=desired_attacks, replace=False)

    keep_idx = np.sort(np.concatenate([normal_idx, chosen_attacks]))
    return df.iloc[keep_idx].reset_index(drop=True), y[keep_idx]


def _prepare_bundle(
    raw_df: pd.DataFrame,
    dataset_name: str,
    label_col: str,
    entity_col: str,
    timestamp_col: str,
    explicit_text_cols: list[str] | None = None,
    extra_leakage_cols: list[str] | None = None,
    target_attack_ratio: float | None = None,
    balance_seed: int = 42,
    stratify_attack_col: str | None = None,
    roberta_text_cols: list[str] | None = None,
) -> DatasetBundle:
    """Clean, optionally align attack ratio, sort deterministically, and strip leakage cols."""
    df = raw_df.copy()
    y = _extract_binary_labels(df, label_col)

    strat_col = stratify_attack_col or (label_col if label_col in df.columns else None)
    df, y = _align_attack_ratio(
        df=df,
        y=y,
        target_attack_ratio=target_attack_ratio,
        balance_seed=balance_seed,
        stratify_col=strat_col,
    )
    df["_y_tmp"] = y

    ent_col = _resolve_col(df, entity_col, ["sender", "vehicle_id", "src_ip", "session_id"])
    ts_col = _resolve_col(df, timestamp_col, ["sendTime", "rcvTime", "ts", "timestamp", "time"])

    if ent_col is None:
        df["_entity_tmp"] = "entity_0"
        ent_col = "_entity_tmp"
    if ts_col is None:
        df["_ts_tmp"] = np.arange(len(df), dtype=np.int64)
        ts_col = "_ts_tmp"

    df = df.sort_values(by=[ent_col, ts_col], kind="mergesort").reset_index(drop=True)
    y_sorted = df.pop("_y_tmp").to_numpy(dtype=np.int64)
    entity_ids = df[ent_col].astype(str).to_numpy()
    timestamps = pd.to_numeric(df[ts_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    # Strip all target/leakage columns and temporary helper columns from features
    extra_leak_set = {c.lower() for c in (extra_leakage_cols or [])}
    drop_cols = [
        c for c in df.columns
        if c.lower() in LEAKAGE_COLS
        or c.lower() in extra_leak_set
        or c == label_col
        or c in {"_entity_tmp", "_ts_tmp"}
    ]
    feature_df = df.drop(columns=drop_cols, errors="ignore")

    # Within-entity forward-fill for missing values (<0.5% per paper), zero scaling here
    if feature_df.isna().any().any():
        feature_df = feature_df.groupby(entity_ids, sort=False).ffill()

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    textual_cols: list[str] = []
    explicit_text_set = set(explicit_text_cols or [])

    for col in feature_df.columns:
        if pd.api.types.is_numeric_dtype(feature_df[col]):
            if feature_df[col].isna().any():
                # Safe fallback: 0.0 (train-only mean/median scaling happens later in branches)
                feature_df[col] = feature_df[col].fillna(0.0)
            numeric_cols.append(col)
        else:
            feature_df[col] = feature_df[col].fillna("missing").astype(str)
            avg_len = feature_df[col].str.len().mean()
            if col in explicit_text_set or avg_len > 24:
                textual_cols.append(col)
            else:
                categorical_cols.append(col)

    valid_roberta_cols = (
        [c for c in roberta_text_cols if c in feature_df.columns]
        if roberta_text_cols
        else None
    )

    return DatasetBundle(
        df=feature_df,
        y=y_sorted,
        entity_ids=entity_ids,
        timestamps=timestamps,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        textual_cols=textual_cols,
        label_col=label_col,
        dataset_name=dataset_name,
        roberta_text_cols=valid_roberta_cols,
    )


def load_veremi_extension(
    raw_dir: str | Path,
    cfg: dict[str, Any],
    max_rows: int | None = None,
) -> DatasetBundle:
    """Load VeReMi_Extension dataset aligned to paper's 70:30 ratio without leakage."""
    ds_cfg = cfg["datasets"]["veremi_extension"]
    raw_df = _read_tabular_files(Path(raw_dir), max_rows=max_rows)
    return _prepare_bundle(
        raw_df=raw_df,
        dataset_name="veremi_extension",
        label_col=ds_cfg["label_col"],
        entity_col=ds_cfg["entity_col"],
        timestamp_col=ds_cfg["timestamp_col"],
        extra_leakage_cols=ds_cfg.get("extra_leakage_cols", []),
        target_attack_ratio=ds_cfg.get("target_attack_ratio"),
        balance_seed=int(ds_cfg.get("balance_seed", 42)),
        stratify_attack_col=ds_cfg["label_col"],
        roberta_text_cols=ds_cfg.get("roberta_text_cols"),
    )


def load_ton_iot(
    raw_dir: str | Path,
    cfg: dict[str, Any],
    max_rows: int | None = None,
) -> DatasetBundle:
    """Load ToN-IoT dataset aligned to paper's 76:24 ratio without leakage."""
    ds_cfg = cfg["datasets"]["ton_iot"]
    raw_df = _read_tabular_files(Path(raw_dir), max_rows=max_rows)
    return _prepare_bundle(
        raw_df=raw_df,
        dataset_name="ton_iot",
        label_col=ds_cfg["label_col"],
        entity_col=ds_cfg["entity_col"],
        timestamp_col=ds_cfg["timestamp_col"],
        explicit_text_cols=["http_uri", "http_user_agent", "dns_query", "service_log"],
        extra_leakage_cols=ds_cfg.get("extra_leakage_cols", ["type"]),
        target_attack_ratio=ds_cfg.get("target_attack_ratio"),
        balance_seed=int(ds_cfg.get("balance_seed", 42)),
        stratify_attack_col=ds_cfg.get("stratify_attack_col", "type"),
        roberta_text_cols=ds_cfg.get("roberta_text_cols"),
    )


def build_text_inputs(bundle: DatasetBundle) -> list[str]:
    """Build informative, non-label text strings for the RoBERTa branch.

    Uses `bundle.roberta_text_cols` when configured (e.g., protocol, service,
    connection state, DNS/SSL/HTTP/weird logs for ToN-IoT; message/sender metadata
    for VeReMi_Extension), skipping empty `'-'` placeholder values so RoBERTa
    receives rich semantic context instead of blank dashes. Never uses `y`.
    """
    if bundle.roberta_text_cols:
        cols = bundle.roberta_text_cols
    elif bundle.textual_cols:
        cols = bundle.textual_cols
    elif bundle.categorical_cols:
        cols = bundle.categorical_cols
    else:
        cols = bundle.numeric_cols[:4]

    skip_tokens = {"", "-", "missing", "nan", "none"}
    texts: list[str] = []
    sub_df = bundle.df[cols]
    for row in sub_df.itertuples(index=False, name=None):
        parts = []
        for col, val in zip(cols, row):
            sval = str(val).strip()
            if sval.lower() not in skip_tokens:
                parts.append(f"{col}: {sval}")
        texts.append(" | ".join(parts) if parts else "empty_event")
    return texts


def make_synthetic_bundle(
    dataset_name: str,
    n_samples: int = 1000,
    seed: int = 42,
) -> DatasetBundle:
    """Generate a synthetic DatasetBundle matching real schema for smoke-testing."""
    rng = np.random.default_rng(seed)
    if dataset_name == "veremi_extension":
        attack_ratio = 0.30
        n_entities = 20
        entities = np.array([f"veh_{i}" for i in rng.integers(0, n_entities, size=n_samples)])
        timestamps = np.sort(rng.uniform(25200.0, 32400.0, size=n_samples))
        y = (rng.random(n_samples) < attack_ratio).astype(np.int64)
        df = pd.DataFrame(
            {
                "sender": entities,
                "sendTime": timestamps,
                "pos_x": rng.normal(100.0, 15.0, n_samples) + y * 25.0,
                "pos_y": rng.normal(200.0, 15.0, n_samples) + y * 20.0,
                "spd_x": rng.normal(12.0, 3.0, n_samples) + y * 8.0,
                "spd_y": rng.normal(0.5, 1.0, n_samples),
                "rss": rng.normal(-65.0, 5.0, n_samples) - y * 10.0,
                "msg_type": rng.choice(["BSM", "CAM", "DENM"], size=n_samples),
                "label": y,
            }
        )
        return _prepare_bundle(df, "veremi_extension", "label", "sender", "sendTime")

    if dataset_name == "ton_iot":
        attack_ratio = 0.24
        n_entities = 25
        entities = np.array([f"192.168.1.{i}" for i in rng.integers(1, n_entities + 1, size=n_samples)])
        timestamps = np.sort(rng.integers(1_700_000_000, 1_700_010_000, size=n_samples))
        y = (rng.random(n_samples) < attack_ratio).astype(np.int64)
        df = pd.DataFrame(
            {
                "src_ip": entities,
                "ts": timestamps,
                "src_bytes": rng.exponential(500.0, n_samples) + y * 1500.0,
                "dst_bytes": rng.exponential(400.0, n_samples),
                "duration": rng.exponential(1.5, n_samples) + y * 4.0,
                "proto": rng.choice(["tcp", "udp", "icmp"], size=n_samples),
                "service": rng.choice(["http", "dns", "mqtt", "-"], size=n_samples),
                "service_log": np.where(
                    y == 1,
                    "anomalous burst connection timeout detected on port",
                    "routine telemetry heartbeat completed successfully",
                ),
                "label": y,
            }
        )
        return _prepare_bundle(
            df,
            "ton_iot",
            "label",
            "src_ip",
            "ts",
            explicit_text_cols=["service_log"],
        )

    raise ValueError(f"Unknown dataset_name: {dataset_name}")


def load_dataset(
    dataset_name: str,
    cfg: dict[str, Any],
    synthetic: bool = False,
    n_samples: int = 1000,
    max_rows: int | None = None,
) -> DatasetBundle:
    """Unified dataset loader supporting both real raw files and synthetic mode."""
    if synthetic:
        return make_synthetic_bundle(dataset_name, n_samples=n_samples)
    if dataset_name == "veremi_extension":
        return load_veremi_extension(cfg["datasets"]["veremi_extension"]["raw_dir"], cfg, max_rows=max_rows)
    if dataset_name == "ton_iot":
        return load_ton_iot(cfg["datasets"]["ton_iot"]["raw_dir"], cfg, max_rows=max_rows)
    raise ValueError(f"Unsupported dataset: {dataset_name}")
