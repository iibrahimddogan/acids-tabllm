"""Unified CLI runner for M1, M2, M3, and M4 experiments (Shared entrypoint)."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.config import load_config
from src.data import load_split
from src.eval import compute_metrics
from src.models import (
    FineGrainedExtendedIsolationForest,
    LeakFreeUMAP,
    VAEFeatureSelector,
    fuse_embeddings,
)


def _load_branch_embedding(
    embeddings_dir: Path,
    dataset: str,
    branch: str,
    seed: int,
) -> np.ndarray:
    """Load a branch embedding file following the INTERFACE.md naming contract."""
    if branch == "tcn":
        path = embeddings_dir / f"{dataset}_tcn_seed{seed}.npy"
    else:
        path = embeddings_dir / f"{dataset}_{branch}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing {branch} embedding file: {path}")
    arr = np.load(path, mmap_mode="r")  # callers copy only the rows they index
    if arr.dtype != np.float32 or arr.ndim != 2:
        raise ValueError(f"Expected 2D float32 array in {path}, got {arr.shape} {arr.dtype}")
    return arr


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M1-M4 experiment on fixed splits.")
    parser.add_argument("--dataset", required=True, choices=["veremi_extension", "ton_iot"])
    parser.add_argument("--exp", required=True, choices=["M1", "M2", "M3", "M4"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--embeddings-dir", default="embeddings")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--fusion-mode", default="concat", choices=["concat", "attention"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    split = load_split(Path(args.splits_dir) / f"{args.dataset}_seed{args.seed}.npz")
    train_idx = split["train_idx"]
    test_idx = split["test_idx"]
    y = split["y"]

    branch_names = cfg["experiments"][args.exp]
    emb_dir = Path(args.embeddings_dir)
    train_branches: list[np.ndarray] = []
    test_branches: list[np.ndarray] = []
    for branch in branch_names:
        emb = _load_branch_embedding(emb_dir, args.dataset, branch, args.seed)
        if len(emb) != len(y):
            raise RuntimeError(f"Row count mismatch in {branch}: {len(emb)} != {len(y)}")
        train_branches.append(emb[train_idx])
        test_branches.append(emb[test_idx])

    X_train_fused, X_test_fused = fuse_embeddings(
        train_branches, test_branches, mode=args.fusion_mode
    )
    del train_branches, test_branches  # about 17 GB for M4 on VeReMi_Extension

    ucfg = cfg["umap"]
    umap_model = LeakFreeUMAP(
        n_components=ucfg["n_components"],
        n_neighbors=ucfg["n_neighbors"],
        min_dist=ucfg["min_dist"],
        metric=ucfg["metric"],
        random_state=args.seed,
        max_fit_samples=ucfg.get("max_fit_samples"),
    ).fit(X_train_fused)
    X_train_umap = umap_model.transform(X_train_fused)

    vcfg = cfg["vae"]
    vae_model = VAEFeatureSelector(
        latent_dim=vcfg["latent_dim"],
        top_k=vcfg["top_k"],
        epochs=vcfg["epochs"],
        batch_size=vcfg["batch_size"],
        lr=vcfg["lr"],
        seed=args.seed,
    ).fit(X_train_umap)
    X_train_vae = vae_model.transform(X_train_umap)

    fcfg = cfg["feif"]
    feif_model = FineGrainedExtendedIsolationForest(
        n_estimators=fcfg["n_estimators"],
        max_depth=fcfg["max_depth"],
        splitting_threshold=fcfg["splitting_threshold"],
        threshold_std_k=fcfg["threshold_std_k"],
        seed=args.seed,
    ).fit(X_train_vae)

    # Detection latency over the whole test set: UMAP + VAE + one FEIF scoring pass.
    # Branch embeddings are precomputed, so encoder time is not included.
    t0 = time.perf_counter()
    X_test_vae = vae_model.transform(umap_model.transform(X_test_fused))
    scores = feif_model.anomaly_score(X_test_vae)
    y_pred = (scores >= feif_model.theta_).astype(np.int64)
    inference_time_ms = (time.perf_counter() - t0) * 1000.0

    metrics = compute_metrics(
        y_true=y[test_idx],
        y_pred=y_pred,
        scores=scores,
        inference_time_ms=inference_time_ms,
    )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / f"{args.dataset}_{args.exp}_seed{args.seed}.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": args.dataset,
                "experiment": args.exp,
                "branches": branch_names,
                "seed": args.seed,
                "metrics": metrics,
            },
            f,
            indent=2,
        )
    print(f"Saved results to {out_file}")


if __name__ == "__main__":
    main()
