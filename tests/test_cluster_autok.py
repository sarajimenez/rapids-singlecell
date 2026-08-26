from __future__ import annotations

import numpy as np
import pytest
from scanpy.datasets import pbmc68k_reduced
from sklearn.metrics import fowlkes_mallows_score

import rapids_singlecell as rsc
from rapids_singlecell.squidpy_gpu._cluster_autok import (
    _expand_n_clusters,
    _fowlkes_mallows_gpu,
    _mirror_stability,
)


def _blob_embedding(n_per: int = 150, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = np.asarray(
        [
            [-8.0, -8.0, 0.0, 0.0],
            [8.0, -8.0, 0.0, 0.0],
            [0.0, 8.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    X = np.vstack(
        [rng.normal(center, 0.35, size=(n_per, 4)) for center in centers]
    ).astype(np.float32)
    return X[rng.permutation(len(X))]


def test_expand_n_clusters_matches_cellcharter_halo():
    assert _expand_n_clusters((2, 6)) == [1, 2, 3, 4, 5, 6, 7]
    assert _expand_n_clusters((2, 10)) == list(range(1, 12))
    assert _expand_n_clusters([2, 3, 5]) == [2, 3, 5]

    with pytest.raises(ValueError, match="at least three"):
        _expand_n_clusters([2, 3])

    with pytest.raises(ValueError, match="sorted and unique"):
        _expand_n_clusters([3, 2, 4])


def test_mirror_stability_matches_cellcharter_layout():
    flat = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]
    mirrored = _mirror_stability(flat, n_cluster_values=5)
    np.testing.assert_array_equal(
        mirrored,
        np.asarray(
            [
                [2.0, 20.0, 1.0, 10.0],
                [3.0, 30.0, 2.0, 20.0],
                [4.0, 40.0, 3.0, 30.0],
            ]
        ),
    )


def test_gpu_fowlkes_mallows_matches_sklearn():
    labels_a = np.asarray([0, 0, 1, 1, 2, 2, 2, 3])
    labels_b = np.asarray([1, 1, 0, 2, 2, 2, 3, 3])
    expected = fowlkes_mallows_score(labels_a, labels_b)
    assert _fowlkes_mallows_gpu(labels_a, labels_b) == pytest.approx(
        expected, abs=1e-12
    )


def test_cluster_autok_writes_obs_and_uns_schema():
    import anndata as ad

    X = _blob_embedding()
    adata = ad.AnnData(X=np.zeros((X.shape[0], 1), dtype=np.float32))
    adata.obsm["X_cellcharter"] = X

    result = rsc.gr.cluster_autok(
        adata,
        use_rep="X_cellcharter",
        n_clusters=(2, 4),
        max_runs=3,
        rng=42,
        init="sklearn_kmeans",
        max_iter=50,
    )
    assert result is None
    assert "cluster_autok" in adata.obs
    assert adata.obs["cluster_autok"].dtype.name == "category"

    meta = adata.uns["cluster_autok"]
    required = {
        "best_k",
        "peaks",
        "reported_k",
        "fitted_k",
        "stability_mean",
        "stability_std",
        "params",
    }
    assert required <= set(meta)
    assert meta["reported_k"] == [2, 3, 4]
    assert meta["fitted_k"] == [1, 2, 3, 4, 5]
    assert meta["best_k"] in meta["reported_k"]
    assert meta["best_k"] == 3  # recovers the 3 well-separated blobs
    assert len(meta["stability_mean"]) == len(meta["reported_k"])
    assert len(meta["stability_std"]) == len(meta["reported_k"])
    assert meta["params"]["init"] == "sklearn_kmeans"
    assert meta["params"]["use_rep"] == "X_cellcharter"
    assert meta["params"]["max_runs"] == 3


def test_cluster_autok_copy_returns_new_object():
    import anndata as ad

    X = _blob_embedding(seed=1)
    adata = ad.AnnData(X=np.zeros((X.shape[0], 1), dtype=np.float32))
    adata.obsm["X_cellcharter"] = X

    out = rsc.gr.cluster_autok(
        adata,
        n_clusters=(2, 3),
        max_runs=2,
        rng=0,
        init="sklearn_kmeans",
        copy=True,
        max_iter=40,
    )
    assert out is not adata
    assert "cluster_autok" in out.obs
    assert "cluster_autok" not in adata.obs


def test_cluster_autok_rejects_bad_init():
    import anndata as ad

    adata = ad.AnnData(X=np.zeros((10, 1), dtype=np.float32))
    adata.obsm["X_cellcharter"] = np.zeros((10, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="init must be"):
        rsc.gr.cluster_autok(adata, init="not_a_real_init")


def test_cluster_autok_missing_rep_raises():
    import anndata as ad

    adata = ad.AnnData(X=np.zeros((10, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="Did not find"):
        rsc.gr.cluster_autok(adata, use_rep="X_cellcharter", n_clusters=(2, 4))


def test_cluster_autok_on_real_dataset_pca():
    """End-to-end smoke test on a real, non-blob AnnData (unlike the synthetic tests above)."""
    adata = pbmc68k_reduced()
    rsc.gr.cluster_autok(
        adata,
        use_rep="X_pca",
        n_clusters=(2, 6),
        max_runs=2,
        rng=0,
        init="sklearn_kmeans",
        max_iter=50,
        key_added="autok",
    )
    assert "autok" in adata.obs
    assert adata.obs["autok"].nunique() >= 2
    assert adata.uns["autok"]["best_k"] in adata.uns["autok"]["reported_k"]
