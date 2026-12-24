"""Batch runner for Part 3 experiments: M2 (RoBERTa + TabLLM) and M3 (TCN + TabLLM).

Invokes the shared `src.scripts.run_experiment` entrypoint across all 5 fixed seeds
(42..46) and summarizes aggregated mean +/- std metrics once Part 2 (UMAP/VAE/FEIF)
is merged.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.config import load_config


def summarize_results(results_dir: Path, datasets: list[str], exps: list[str], seeds: list[int]) -> None:
    """Print mean +/- std summary across completed JSON result files."""
    metric_keys = ["precision", "recall", "f1", "macro_f1", "fpr", "roc_auc", "inference_time_ms"]
    print("\n=== Part 3 Aggregated Results (Mean +/- Std across seeds) ===")
    for ds in datasets:
        for exp in exps:
            records = []
            for seed in seeds:
                fpath = results_dir / f"{ds}_{exp}_seed{seed}.json"
                if fpath.exists():
                    data = json.loads(fpath.read_text(encoding="utf-8"))
                    records.append(data.get("metrics", {}))
            if not records:
                print(f"  {ds} | {exp}: no completed runs found")
                continue
            parts = []
            for k in metric_keys:
                vals = [float(r[k]) for r in records if k in r and r[k] is not None]
                if vals:
                    parts.append(f"{k}={np.mean(vals):.4f}+/-{np.std(vals):.4f}")
            print(f"  {ds} | {exp} (n={len(records)}): " + ", ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part 3 experiments (M2 and M3) across 5 seeds.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["ton_iot", "veremi_extension"],
        choices=["veremi_extension", "ton_iot"],
    )
    parser.add_argument("--exps", nargs="+", default=["M2", "M3"], choices=["M1", "M2", "M3", "M4"])
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--embeddings-dir", default="embeddings")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--fusion-mode", default="concat", choices=["concat", "attention"])
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seeds = args.seeds if args.seeds is not None else [int(s) for s in cfg["split"]["seeds"]]
    results_dir = Path(args.results_dir)

    if not args.summary_only:
        for ds in args.datasets:
            for exp in args.exps:
                for seed in seeds:
                    out_file = results_dir / f"{ds}_{exp}_seed{seed}.json"
                    if args.skip_existing and out_file.exists():
                        print(f"[Skip] Already exists: {out_file}")
                        continue
                    cmd = [
                        sys.executable,
                        "-m",
                        "src.scripts.run_experiment",
                        "--dataset",
                        ds,
                        "--exp",
                        exp,
                        "--seed",
                        str(seed),
                        "--config",
                        args.config,
                        "--splits-dir",
                        args.splits_dir,
                        "--embeddings-dir",
                        args.embeddings_dir,
                        "--results-dir",
                        args.results_dir,
                        "--fusion-mode",
                        args.fusion_mode,
                    ]
                    print(f"[Run] {' '.join(cmd)}")
                    subprocess.run(cmd, check=True)

    summarize_results(results_dir, args.datasets, args.exps, seeds)


if __name__ == "__main__":
    main()
