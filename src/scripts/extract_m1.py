"""CLI script to extract Part 1 (M1) RoBERTa and TCN embeddings."""

import argparse
import time
from pathlib import Path

import numpy as np

from src.branches import RoBERTaFeatureExtractor, TCNFeatureExtractor
from src.config import load_config
from src.data import build_text_inputs, load_dataset, load_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract RoBERTa and TCN embeddings for M1.")
    parser.add_argument("--dataset", required=True, choices=["veremi_extension", "ton_iot"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--embeddings-dir", default="embeddings")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--skip-roberta", action="store_true")
    parser.add_argument("--skip-tcn", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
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
            "Re-run prepare_splits with matching dataset options."
        )

    out_dir = Path(args.embeddings_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_roberta:
        t0 = time.perf_counter()
        rcfg = cfg["branches"]["roberta"]
        texts = build_text_inputs(bundle)
        roberta = RoBERTaFeatureExtractor(
            model_name=rcfg["model_name"],
            max_length=rcfg["max_length"],
            batch_size=rcfg["batch_size"],
            deduplicate=rcfg["deduplicate"],
        )
        rob_emb = roberta.extract(texts)
        rob_path = out_dir / f"{args.dataset}_roberta.npy"
        np.save(rob_path, rob_emb)
        print(
            f"[RoBERTa] Saved {rob_path} | shape={rob_emb.shape} | "
            f"dtype={rob_emb.dtype} | {time.perf_counter() - t0:.2f}s"
        )

    if not args.skip_tcn:
        t0 = time.perf_counter()
        tcfg = cfg["branches"]["tcn"]
        X_num = bundle.df[bundle.numeric_cols].to_numpy(dtype=np.float32)
        tcn = TCNFeatureExtractor(
            window_size=tcfg["window_size"],
            hidden_channels=tcfg["hidden_channels"],
            output_dim=tcfg["output_dim"],
            kernel_size=tcfg["kernel_size"],
            num_layers=tcfg["num_layers"],
            dropout=tcfg["dropout"],
            batch_size=tcfg["batch_size"],
            epochs=tcfg.get("epochs", 10),
            lr=tcfg.get("lr", 1e-3),
            max_train_windows=tcfg.get("max_train_windows", 250_000),
            seed=args.seed,
        )
        tcn_emb = tcn.extract(X_num, bundle.entity_ids, split["train_idx"])
        tcn_path = out_dir / f"{args.dataset}_tcn_seed{args.seed}.npy"
        np.save(tcn_path, tcn_emb)
        print(
            f"[TCN] Saved {tcn_path} | shape={tcn_emb.shape} | "
            f"dtype={tcn_emb.dtype} | {time.perf_counter() - t0:.2f}s"
        )


if __name__ == "__main__":
    main()
