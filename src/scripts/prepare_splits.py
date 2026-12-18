"""CLI script to prepare deterministic 80/20 stratified splits (5 seeds)."""

import argparse

from src.config import load_config
from src.data import create_and_save_splits, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare fixed stratified splits.")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["veremi_extension", "ton_iot"],
        help="Target dataset name.",
    )
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--out-dir", default="splits", help="Directory to save .npz splits.")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic smoke-test data.")
    parser.add_argument("--n-samples", type=int, default=1000, help="Synthetic sample count.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional max rows to read.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    bundle = load_dataset(
        dataset_name=args.dataset,
        cfg=cfg,
        synthetic=args.synthetic,
        n_samples=args.n_samples,
        max_rows=args.max_rows,
    )

    n_total = len(bundle.y)
    n_attack = int(bundle.y.sum())
    print(f"Dataset: {bundle.dataset_name} | Rows: {n_total} | Attacks: {n_attack} ({n_attack / n_total:.2%})")
    print(
        f"Feature columns -> numeric: {len(bundle.numeric_cols)}, "
        f"categorical: {len(bundle.categorical_cols)}, textual: {len(bundle.textual_cols)}"
    )

    saved = create_and_save_splits(
        y=bundle.y,
        dataset_name=bundle.dataset_name,
        out_dir=args.out_dir,
        seeds=cfg["split"]["seeds"],
        test_size=cfg["split"]["test_size"],
    )
    for path in saved:
        print(f"Saved split: {path}")


if __name__ == "__main__":
    main()
