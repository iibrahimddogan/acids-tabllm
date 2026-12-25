"""Tests for Part 2: fusion, UMAP, VAE, FEIF and metrics."""

import json
import sys

import numpy as np
import pytest

from src.eval import compute_metrics
from src.models import (
    FineGrainedExtendedIsolationForest,
    LeakFreeUMAP,
    VAEFeatureSelector,
    fuse_embeddings,
)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_fusion_uses_train_statistics_only(rng):
    train = [rng.normal(5, 3, (500, 40)).astype(np.float32), rng.normal(size=(500, 4)).astype(np.float32)]
    test = [rng.normal(5, 3, (50, 40)).astype(np.float32), rng.normal(size=(50, 4)).astype(np.float32)]
    f_train, f_test = fuse_embeddings(train, test)
    assert f_train.shape == (500, 44) and f_test.shape == (50, 44)
    assert f_train.dtype == f_test.dtype == np.float32

    other_train, other_test = fuse_embeddings(train, [t * 100 for t in test])
    np.testing.assert_array_equal(f_train, other_train)
    expected = (test[1] * 100 - train[1].mean(0)) / train[1].std(0) / 2
    np.testing.assert_allclose(other_test[:, 40:], expected, rtol=1e-3, atol=1e-3)


def test_fusion_balances_branches_and_survives_constant_columns(rng):
    train = [rng.normal(size=(1000, 768)).astype(np.float32), rng.normal(size=(1000, 32)).astype(np.float32)]
    train[0][:, 0] = 0.1
    test = [b[:10].copy() for b in train]
    test[0][:, 0] = 7.0
    f_train, f_test = fuse_embeddings(train, test)
    energy = [(f_train[:, :768] ** 2).sum(1).mean(), (f_train[:, 768:] ** 2).sum(1).mean()]
    np.testing.assert_allclose(energy, 1.0, atol=0.01)
    assert (f_test[:, 0] == 0).all()


def test_umap_shapes_determinism_and_subsampled_fit(rng):
    X = rng.normal(size=(300, 20)).astype(np.float32)
    runs = [
        LeakFreeUMAP(n_components=4, random_state=1, max_fit_samples=200).fit(X[:250]).transform(X[250:])
        for _ in range(2)
    ]
    assert runs[0].shape == (50, 4) and runs[0].dtype == np.float32
    np.testing.assert_array_equal(*runs)


def test_umap_is_reproducible_with_duplicated_disconnected_rows(rng):
    """Fails if the eigensolver restarts of the spectral initialization are unseeded."""
    centers = 50 * rng.normal(size=(4, 1, 20))
    X = np.repeat(centers + rng.normal(size=(4, 8, 20)), 20, axis=1).reshape(-1, 20)
    runs = [
        LeakFreeUMAP(n_components=8, random_state=1).fit(X.astype(np.float32))._model.embedding_
        for _ in range(2)
    ]
    np.testing.assert_array_equal(*runs)


def test_vae_learns_and_follows_importance_formula(rng):
    basis = rng.normal(size=(3, 12))
    X = (rng.normal(size=(2000, 3)) @ basis).astype(np.float32)
    vae = VAEFeatureSelector(latent_dim=8, top_k=3, epochs=15, seed=3, device="cpu").fit(X)
    assert vae.loss_history_[-1] < 0.8 * vae.loss_history_[0]

    mu, sigma = vae._encode(X)
    imp = mu.var(0) + sigma.mean(0)
    assert set(vae.selected_) == set(np.argsort(-imp)[:3])
    np.testing.assert_array_equal(vae.transform(X), mu[:, vae.selected_])
    again = VAEFeatureSelector(latent_dim=8, top_k=3, epochs=15, seed=3, device="cpu").fit(X)
    np.testing.assert_array_equal(vae.transform(X), again.transform(X))


@pytest.mark.parametrize("max_samples", [None, 256])
def test_feif_finds_outliers_and_is_deterministic(rng, max_samples):
    normal = rng.normal(size=(3000, 6))
    outliers = rng.normal(size=(60, 6)) + 7
    X = np.vstack([normal, outliers]).astype(np.float32)
    y = np.r_[np.zeros(3000, int), np.ones(60, int)]
    model = FineGrainedExtendedIsolationForest(seed=5, max_samples=max_samples).fit(X)
    scores, pred = model.anomaly_score(X), model.predict(X)
    assert scores.dtype == np.float32 and pred.dtype == np.int64
    assert ((scores > 0) & (scores <= 1)).all()
    m = compute_metrics(y, pred, scores, 1.0)
    assert m["roc_auc"] > 0.99 and m["recall"] > 0.95 and m["fpr"] < 0.05
    assert model.theta_ == pytest.approx(scores.mean() + 2 * scores.std(), rel=1e-5)

    again = FineGrainedExtendedIsolationForest(seed=5, max_samples=max_samples).fit(X)
    np.testing.assert_array_equal(scores, again.anomaly_score(X))


def test_feif_training_rows_reach_the_leaf_that_counted_them(rng):
    """Scoring must route points exactly as building did, or path lengths are wrong."""
    X = rng.normal(scale=0.1, size=(400, 3)).astype(np.float32)  # most points in the epsilon band
    model = FineGrainedExtendedIsolationForest(n_estimators=5, max_depth=4, seed=0).fit(X)
    W, B, fine, left, path = model._trees
    assert fine.any()
    from src.models.feif import _avg_path, _goes_right

    for t in range(5):
        counts, depths = {}, {}
        for x in X:
            node = depth = 0
            while left[t, node] != -1:
                node = left[t, node] + int(_goes_right(x, node, W[t], B[t], fine[t], 0.05))
                depth += 1
            counts[node] = counts.get(node, 0) + 1
            depths[node] = depth
        for node, n in counts.items():
            assert path[t, node] == pytest.approx(depths[node] + _avg_path(n))


def test_feif_handles_duplicate_rows():
    X = np.ones((500, 4), dtype=np.float32)
    X[0] = 5
    model = FineGrainedExtendedIsolationForest(seed=0).fit(X)
    assert model.predict(X).tolist() == [1] + [0] * 499


def test_metrics_match_hand_calculation():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0, 0, 0, 1, 1, 1, 0, 0])
    m = compute_metrics(y, p, np.array([1, 2, 3, 6, 7, 8, 4, 5]) / 10, 12.5)
    assert m["confusion_matrix"] == [[3, 1], [2, 2]]
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == 0.5 and m["fpr"] == 0.25
    assert m["f1"] == pytest.approx(4 / 7)
    assert m["macro_f1"] == pytest.approx((4 / 7 + 2 / 3) / 2)
    assert m["roc_auc"] == pytest.approx(14 / 16)
    json.dumps(m)
    none = compute_metrics(y, np.zeros(8, int), np.arange(8), 1.0)
    assert none["precision"] == none["recall"] == none["f1"] == 0.0


@pytest.mark.parametrize("exp", ["M1", "M4"])
def test_runner_end_to_end(rng, tmp_path, monkeypatch, exp):
    from src.data.splits import create_and_save_splits
    from src.scripts import run_experiment

    y = (rng.random(400) < 0.3).astype(np.int64)
    create_and_save_splits(y, "ton_iot", tmp_path / "splits", seeds=[42])
    emb = tmp_path / "embeddings"
    emb.mkdir()
    for name, dim in (("roberta", 48), ("tcn_seed42", 8), ("tabllm", 48)):
        np.save(emb / f"ton_iot_{name}.npy", rng.normal(size=(400, dim)).astype(np.float32))
    argv = ["run", "--dataset", "ton_iot", "--exp", exp, "--results-dir", str(tmp_path / "results")]
    argv += ["--splits-dir", str(tmp_path / "splits"), "--embeddings-dir", str(emb)]
    monkeypatch.setattr(sys, "argv", argv)
    run_experiment.main()
    out = json.loads((tmp_path / "results" / f"ton_iot_{exp}_seed42.json").read_text())
    required = {"precision", "recall", "f1", "macro_f1", "fpr", "roc_auc", "inference_time_ms", "confusion_matrix"}
    assert required <= set(out["metrics"])
    assert sum(map(sum, out["metrics"]["confusion_matrix"])) == 80
