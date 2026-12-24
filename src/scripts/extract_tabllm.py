"""CLI script to extract Part 3 TabLLM embeddings (Kişi 3).

Generates `embeddings/{dataset}_tabllm.npy` with dtype `np.float32`, shape `(N, D)`,
strictly aligned with `splits/{dataset}_seed{seed}.npz` row order and zero label leakage.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from src.branches.tabllm_branch import (
    DATASET_EXTRA_LEAKAGE_COLS,
    TabLLMFeatureExtractor,
    serialize_row,
)
from src.config import load_config
from src.data import load_dataset, load_split


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract leakage-free TabLLM hidden-layer embeddings (Part 3)."
    )
    parser.add_argument("--dataset", required=True, choices=["veremi_extension", "ton_iot"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--embeddings-dir", default="embeddings")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--model-name", default=None, help="Override config TabLLM model name.")
    parser.add_argument("--layer-index", type=int, default=None, help="Override hidden layer index.")
    parser.add_argument(
        "--pooling",
        default=None,
        choices=["mean", "cls", "max"],
        help="Override token pooling strategy.",
    )
    parser.add_argument("--max-length", type=int, default=None, help="Override max token length.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override inference batch size.")
    parser.add_argument("--device", default=None, help="Device override (e.g., cuda, cpu).")
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=50_000,
        help="Flush memmap and save checkpoint every N rows (0 disables periodic checkpoints).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing checkpoint and overwrite output file from scratch.",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Disable deduplication on medium datasets.",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=2,
        help="Print N sample serialized sentences before extraction for sanity checking.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["branches"]["tabllm"]

    model_name = args.model_name or tcfg["model_name"]
    layer_index = tcfg["layer_index"] if args.layer_index is None else args.layer_index
    pooling = args.pooling or tcfg["pooling"]
    max_length = tcfg["max_length"] if args.max_length is None else args.max_length
    batch_size = tcfg["batch_size"] if args.batch_size is None else args.batch_size

    bundle = load_dataset(
        dataset_name=args.dataset,
        cfg=cfg,
        synthetic=args.synthetic,
        n_samples=args.n_samples,
        max_rows=args.max_rows,
    )

    split_path = Path(args.splits_dir) / f"{args.dataset}_seed{args.seed}.npz"
    split = load_split(split_path)
    if len(split["row_ids"]) != len(bundle.y):
        raise RuntimeError(
            f"Split length ({len(split['row_ids'])}) != dataset length ({len(bundle.y)}). "
            "Ensure raw data and splits match INTERFACE.md."
        )
    if not np.array_equal(split["y"], bundle.y):
        raise RuntimeError(
            f"Label alignment mismatch between {split_path} and loaded dataset '{args.dataset}'! "
            "Row ordering must match Kişi 1's splits/*.npz exactly."
        )

    out_dir = Path(args.embeddings_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.dataset}_tabllm.npy"

    extractor = TabLLMFeatureExtractor(
        model_name=model_name,
        layer_index=layer_index,
        pooling=pooling,
        max_length=max_length,
        batch_size=batch_size,
        device=args.device,
        deduplicate=not args.no_dedup,
    )

    if args.preview_rows > 0:
        fcols = extractor._select_feature_cols(bundle)
        extra_forb = DATASET_EXTRA_LEAKAGE_COLS.get(args.dataset)
        print(f"[TabLLM] Dataset={args.dataset} | rows={len(bundle.df)} | cols={len(fcols)}")
        for idx in range(min(args.preview_rows, len(bundle.df))):
            row_dict = bundle.df.iloc[idx][fcols].to_dict()
            sample_txt = serialize_row(row_dict, fcols, extra_forbidden_cols=extra_forb)
            print(f"  Sample[{idx}]: {sample_txt[:220]}{'...' if len(sample_txt) > 220 else ''}")

    stats = extractor.measure_token_stats(bundle, sample_size=1000)
    print(
        f"[TabLLM] Token stats (n={int(stats['sample_size'])}): "
        f"min={int(stats['min_tokens'])}, median={stats['median_tokens']:.1f}, "
        f"p95={stats['p95_tokens']:.1f}, max={int(stats['max_tokens'])}, "
        f"truncated@{max_length}={stats['truncated_pct']:.2f}%"
    )

    t0 = time.perf_counter()
    emb = extractor.extract(
        bundle=bundle,
        train_idx=split["train_idx"],
        output_path=out_path,
        checkpoint_every=args.checkpoint_every,
        resume=not args.no_resume,
    )
    elapsed = time.perf_counter() - t0
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[TabLLM] Saved {out_path} | shape={emb.shape} | dtype={emb.dtype} | "
        f"size={size_mb:.1f} MB | model={model_name} | layer={layer_index} | "
        f"pooling={pooling} | {elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
