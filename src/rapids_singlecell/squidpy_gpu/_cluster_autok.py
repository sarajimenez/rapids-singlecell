"""ClusterAutoK: stability-based selection of the number of clusters.

Mirrors the semantics of :class:`cellcharter.tl.ClusterAutoK` (repeated
full-covariance GMM fits across candidate ``k`` values, adjacent-``k``
Fowlkes-Mallows stability, best-``k`` via the stability peak) without
adopting its class-based, PyTorch-Lightning-backed API.

The GMM fits reuse the private, CUDA-backed primitives in :mod:`._gmm`
(added for :func:`~rapids_singlecell.gr.calculate_niche_cellcharter`)
because AutoK's best-model-per-``k`` selection needs the fitted parameters
and per-fit negative log-likelihood, not just labels.
:func:`~rapids_singlecell.squidpy_gpu._gmm.gmm_fit_predict` only returns
labels, so it is not reused directly here; see the accompanying issue for
the proposal to grow that module's public surface instead.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.metrics import mean_absolute_percentage_error

from rapids_singlecell._utils._random import RNGLike, SeedLike, _seed_from_rng
from rapids_singlecell.tools._utils import _choose_representation

if TYPE_CHECKING:
    from anndata import AnnData

GMMInit = Literal["sklearn_kmeans", "kmeans", "random_from_data"]

__all__ = ["cluster_autok"]


def _as_n_clusters_param(
    n_clusters: tuple[int, int] | Sequence[int],
) -> tuple[int, int] | list[int]:
    if isinstance(n_clusters, tuple) and len(n_clusters) == 2:
        return (int(n_clusters[0]), int(n_clusters[1]))
    return [int(v) for v in n_clusters]


def _expand_n_clusters(n_clusters: tuple[int, int] | list[int]) -> list[int]:
    """Apply CellCharter's +/-1 ``k`` halo expansion for tuple bounds.

    The halo ``k`` values (``k_min - 1`` and ``k_max + 1``) are fitted so
    adjacent-``k`` stability is defined at the boundaries of the requested
    range, but they are never eligible to be ``best_k``.
    """
    if isinstance(n_clusters, tuple):
        k_min, k_max = (int(v) for v in n_clusters)
        if k_min > k_max:
            raise ValueError("n_clusters minimum cannot exceed maximum.")
        if k_min < 1:
            raise ValueError("n_clusters minimum must be >= 1.")
        return list(range(max(1, k_min - 1), k_max + 2))

    values = [int(v) for v in n_clusters]
    if not values or any(k < 1 for k in values):
        raise ValueError("n_clusters must contain positive integers.")
    if values != sorted(values) or len(values) != len(set(values)):
        raise ValueError("n_clusters must be sorted and unique.")
    if len(values) < 3:
        raise ValueError("cluster_autok requires at least three candidate k values.")
    return values


def _mirror_stability(stability: list[float], n_cluster_values: int) -> np.ndarray:
    """Transform flat adjacent-k Fowlkes-Mallows scores into CellCharter's layout.

    Returns an ``(n_reported_k, 2 * (max_runs - 1))`` array: for each reported
    ``k`` (excluding the two halo values), the stability of the ``(k-1, k)``
    and ``(k, k+1)`` pairs across every completed pair of runs.
    """
    width = n_cluster_values - 1
    if len(stability) % width:
        raise ValueError("Stability score count is incompatible with n_clusters.")

    chunks = [stability[i : i + width] for i in range(0, len(stability), width)]
    if not chunks:
        return np.empty((n_cluster_values - 2, 0), dtype=float)
    by_adjacent_pair = list(map(list, zip(*chunks, strict=True)))
    return np.asarray(
        [by_adjacent_pair[i] + by_adjacent_pair[i - 1] for i in range(1, width)],
        dtype=float,
    )


def _fowlkes_mallows_gpu(labels_a: Any, labels_b: Any) -> float:
    """Label-invariant Fowlkes-Mallows score computed on-device with CuPy."""
    import cupy as cp

    a = cp.asarray(labels_a).ravel()
    b = cp.asarray(labels_b).ravel()
    _, a_inverse = cp.unique(a, return_inverse=True)
    _, b_inverse = cp.unique(b, return_inverse=True)
    n_a = int(a_inverse.max().item()) + 1
    n_b = int(b_inverse.max().item()) + 1
    contingency = cp.bincount(
        a_inverse.astype(cp.int64) * n_b + b_inverse.astype(cp.int64),
        minlength=n_a * n_b,
    )

    def _pairs(counts: cp.ndarray) -> cp.ndarray:
        counts = counts.astype(cp.float64, copy=False)
        return cp.sum(counts * (counts - 1.0) / 2.0)

    true_positive = _pairs(contingency)
    same_a = _pairs(cp.bincount(a_inverse))
    same_b = _pairs(cp.bincount(b_inverse))
    denominator = cp.sqrt(same_a * same_b)
    score = cp.where(denominator > 0, true_positive / denominator, 0.0)
    return float(score.item())


@dataclass
class _ClusterAutoKGMM:
    """Thin wrapper around the private full-covariance CUDA GMM.

    Exposes ``weights_``/``means_``/``covariances_``/``nll_`` in addition to
    labels, which ``ClusterAutoK`` needs to keep the lowest-NLL fit per ``k``
    and which :func:`~rapids_singlecell.squidpy_gpu._gmm.gmm_fit_predict`
    does not surface.
    """

    n_clusters: int
    seed: int
    max_iter: int = 100
    tol: float = 1e-3
    reg_covar: float = 1e-6
    init: GMMInit = "sklearn_kmeans"
    kmeans_n_init: int = 1
    labels_: Any = field(default=None, repr=False)
    nll_: float = field(default=np.inf, repr=False)

    def fit(self, X: Any) -> _ClusterAutoKGMM:
        import cupy as cp

        from . import _gmm

        X_gpu = cp.ascontiguousarray(cp.asarray(X, dtype=cp.float32))
        self._weights, self._means, self._covariances = _gmm._initialize_parameters(
            X_gpu,
            int(self.n_clusters),
            init=self.init,
            random_state=int(self.seed),
            reg_covar=float(self.reg_covar),
            kmeans_n_init=int(self.kmeans_n_init),
        )
        _gmm._run_em(
            X_gpu,
            self._weights,
            self._means,
            self._covariances,
            max_iter=int(self.max_iter),
            tol=float(self.tol),
            reg_covar=float(self.reg_covar),
        )
        responsibilities, mean_log_likelihood = self._responsibilities(X_gpu, _gmm)
        self.labels_ = responsibilities.argmax(axis=1).astype(cp.int32)
        self.nll_ = -float(mean_log_likelihood.item())
        return self

    def _responsibilities(self, X: Any, _gmm: Any) -> tuple[Any, Any]:
        import cupy as cp

        precision_cholesky, log_det_half = _gmm._precision_cholesky(self._covariances)
        e_step_route = _gmm._choose_e_step(int(X.shape[1]), X.dtype)
        workspace = _gmm._allocate_em_workspace(X, int(self.n_clusters), e_step_route)
        return _gmm._e_step(
            X,
            self._weights,
            self._means,
            precision_cholesky,
            log_det_half,
            log_prob=workspace["log_prob"],
            responsibilities=workspace["responsibilities"],
            ll_per_cell=workspace["ll_per_cell"],
            centered=workspace["centered"],
            e_step_y=workspace.get("e_step_y"),
            e_step_route=e_step_route,
            stream=cp.cuda.get_current_stream().ptr,
            handle=cp.cuda.device.get_cublas_handle(),
        )

    def predict(self, X: Any) -> Any:
        import cupy as cp

        from . import _gmm

        X_gpu = cp.ascontiguousarray(cp.asarray(X, dtype=cp.float32))
        responsibilities, _ = self._responsibilities(X_gpu, _gmm)
        return responsibilities.argmax(axis=1).astype(cp.int32)


class _ClusterAutoK:
    """GPU engine behind :func:`cluster_autok`; not part of the public API."""

    def __init__(
        self,
        n_clusters: tuple[int, int] | list[int],
        *,
        max_runs: int,
        convergence_tol: float,
        rng: np.random.Generator,
        model_params: dict[str, Any],
    ) -> None:
        self.n_clusters = _expand_n_clusters(n_clusters)
        self.max_runs = int(max_runs)
        self.convergence_tol = float(convergence_tol)
        self.rng = rng
        self.model_params = dict(model_params)
        self.stability: np.ndarray | None = None

    def fit(self, X: Any) -> _ClusterAutoK:
        import cupy as cp

        X_gpu = cp.ascontiguousarray(cp.asarray(X, dtype=cp.float32))
        self.labels: dict[int, list[Any]] = defaultdict(list)
        self.best_models: dict[int, _ClusterAutoKGMM] = {}
        flat_stability: list[float] = []
        previous_stability: list[float] | None = None

        for run_i in range(self.max_runs):
            new_labels: dict[int, Any] = {}
            for k in self.n_clusters:
                model = _ClusterAutoKGMM(
                    n_clusters=k,
                    seed=_seed_from_rng(self.rng, allow_none=False),
                    **self.model_params,
                ).fit(X_gpu)
                new_labels[k] = model.labels_.copy()
                if k not in self.best_models or model.nll_ < self.best_models[k].nll_:
                    self.best_models[k] = model

            if run_i > 0:
                for previous_run in range(len(next(iter(self.labels.values())))):
                    for left_k, right_k in zip(
                        self.n_clusters[:-1], self.n_clusters[1:], strict=True
                    ):
                        flat_stability.append(
                            _fowlkes_mallows_gpu(
                                new_labels[left_k],
                                self.labels[right_k][previous_run],
                            )
                        )

                if previous_stability is not None and self.convergence_tol > 0:
                    old_curve = _mirror_stability(
                        previous_stability, len(self.n_clusters)
                    ).mean(axis=1)
                    new_curve = _mirror_stability(
                        flat_stability, len(self.n_clusters)
                    ).mean(axis=1)
                    change = float(
                        mean_absolute_percentage_error(old_curve, new_curve)
                    )
                    if change < self.convergence_tol:
                        for k, labels in new_labels.items():
                            self.labels[k].append(labels)
                        break

                previous_stability = deepcopy(flat_stability)

            for k, labels in new_labels.items():
                self.labels[k].append(labels)

        self.stability = (
            _mirror_stability(flat_stability, len(self.n_clusters))
            if self.max_runs > 1
            else None
        )
        return self

    @property
    def stability_mean(self) -> np.ndarray:
        if self.stability is None:
            raise ValueError("Cannot compute stability with max_runs <= 1.")
        return np.mean(self.stability, axis=1)

    @property
    def stability_std(self) -> np.ndarray:
        if self.stability is None:
            raise ValueError("Cannot compute stability with max_runs <= 1.")
        return np.std(self.stability, axis=1)

    @property
    def best_k(self) -> int:
        return self.n_clusters[int(np.argmax(self.stability_mean)) + 1]

    @property
    def peaks(self) -> np.ndarray:
        peak_indices, _ = find_peaks(self.stability_mean)
        return np.asarray(self.n_clusters[1:-1], dtype=int)[peak_indices]

    def predict(self, X: Any, k: int) -> Any:
        if k not in self.best_models:
            raise ValueError(f"No fitted model for k={k}.")
        import cupy as cp

        return cp.asnumpy(self.best_models[k].predict(X))


def cluster_autok(
    adata: AnnData,
    *,
    use_rep: str = "X_cellcharter",
    n_clusters: tuple[int, int] | Sequence[int] = (2, 10),
    max_runs: int = 10,
    convergence_tol: float = 0.0,
    rng: SeedLike | RNGLike | None = 0,
    init: GMMInit = "sklearn_kmeans",
    key_added: str = "cluster_autok",
    copy: bool = False,
    **model_params: Any,
) -> AnnData | None:
    """
    Select the number of clusters by GMM fit stability, following :cite:t:`CellCharter2024`'s ClusterAutoK.

    Repeatedly fits a full-covariance Gaussian mixture across every candidate
    ``k`` (plus a +/-1 halo) for ``max_runs`` independent runs, scores
    adjacent-``k`` stability with the label-invariant Fowlkes-Mallows index
    across runs, and writes cluster labels for the ``k`` with peak mean
    stability. This mirrors the *semantics* of
    :class:`cellcharter.tl.ClusterAutoK`, not its class-based,
    PyTorch-Lightning-backed API: there is no persistent estimator object and
    no ``predict`` for a different ``k`` without calling this function again.

    Lives alongside :func:`~rapids_singlecell.gr.calculate_niche_cellcharter`
    rather than in `tl` because it shares that function's private GMM
    dependency (:mod:`~rapids_singlecell.squidpy_gpu._gmm`) and CellCharter
    provenance; the two are commonly used back-to-back on a niche embedding.

    Parameters
    ----------
        adata
            Annotated data matrix with the embedding to cluster in `.obsm`.
        use_rep
            Key in `.obsm` to cluster on. `'X'` is also accepted. CellCharter
            workflows typically pass the output of
            :func:`~rapids_singlecell.gr.calculate_niche_cellcharter`'s
            neighborhood aggregation (`'X_cellcharter'`).
        n_clusters
            Either `(min, max)` bounds -- expanded with CellCharter's +/-1 `k`
            halo so stability is defined at the range's edges -- or an
            explicit sorted, unique list/tuple of candidate `k` values (no
            halo is added in that case). Requires at least 3 fitted `k` values.
        max_runs
            Number of independent GMM repetitions. Stability requires at
            least 2.
        convergence_tol
            Stop early once the mean absolute percentage change in the mean
            stability curve between successive runs drops below this
            threshold. `0` (the default) disables early stopping and always
            runs `max_runs` repetitions.
        rng
            Random seed or :class:`~numpy.random.Generator`. Each of the
            `max_runs` repetitions draws an independent seed from it, so
            results are reproducible for a fixed `rng` but do not depend on
            `max_runs` in a linear/offset way.
        init
            GMM initialization strategy forwarded to the private
            :mod:`rapids_singlecell.squidpy_gpu._gmm` primitives.
            `'sklearn_kmeans'` (sklearn k-means++ seeding, then CUDA EM)
            matches CellCharter's own default and its CPU results most
            closely; `'kmeans'` uses cuML `KMeans` seeding (fully on-device,
            faster, but may select a different `best_k`); `'random_from_data'`
            seeds from random observations.
        key_added
            `adata.obs` key for the labels at `best_k`, and `adata.uns` key
            for the stability curve and parameters (see Notes).
        copy
            Whether to copy `adata` or modify it in place.
        **model_params
            Extra keyword arguments forwarded to the GMM fit, e.g. `max_iter`,
            `tol`, `reg_covar`, `kmeans_n_init`.

    Returns
    -------
        Returns `None` if `copy=False`, else returns a modified copy.

        Sets the following fields:

        `adata.obs[key_added]` : :class:`pandas.Categorical` (dtype `category`)
            Cluster labels at `best_k`.
        `adata.uns[key_added]` : :class:`dict`
            `'best_k'` (`int`): the `k` with peak mean stability among
            `'reported_k'`.
            `'peaks'` (`list[int]`): every local peak in the mean stability
            curve, for plotting alternative candidates.
            `'reported_k'` (`list[int]`): the requested `k` values, i.e.
            excluding the halo.
            `'fitted_k'` (`list[int]`): every fitted `k`, including the halo.
            `'stability_mean'` / `'stability_std'` (`list[float]`): mean and
            standard deviation of the adjacent-`k` Fowlkes-Mallows stability
            for each `k` in `'reported_k'`, for plotting `k` vs. stability.
            `'params'` (`dict`): the parameters this function was called
            with, for provenance.

    Notes
    -----
        Fitted GMM models are not stored in `.uns` and are discarded once this
        function returns. Exploring a different `k` requires a new call.

    Examples
    --------
        >>> import rapids_singlecell as rsc
        >>> from scanpy.datasets import pbmc68k_reduced
        >>> adata = pbmc68k_reduced()  # doctest: +SKIP
        >>> rsc.gr.cluster_autok(adata, use_rep="X_pca", n_clusters=(2, 10))  # doctest: +SKIP
        >>> adata.obs["cluster_autok"]  # doctest: +SKIP
        >>> meta = adata.uns["cluster_autok"]  # doctest: +SKIP
    """
    if init not in ("sklearn_kmeans", "kmeans", "random_from_data"):
        raise ValueError(
            "init must be one of 'sklearn_kmeans', 'kmeans', 'random_from_data', "
            f"got {init!r}."
        )
    if max_runs < 1:
        raise ValueError("max_runs must be at least 1.")

    adata = adata.copy() if copy else adata
    X = _choose_representation(adata, use_rep=use_rep)
    X = X.toarray() if hasattr(X, "toarray") else X
    n_clusters_param = _as_n_clusters_param(n_clusters)
    rng_generator = np.random.default_rng(rng)

    autok = _ClusterAutoK(
        n_clusters_param,
        max_runs=max_runs,
        convergence_tol=convergence_tol,
        rng=rng_generator,
        model_params={"init": init, **model_params},
    )
    autok.fit(X)

    labels = autok.predict(X, k=autok.best_k).astype(str)
    adata.obs[key_added] = pd.Categorical(
        labels, categories=[str(i) for i in range(autok.best_k)]
    )

    stability = autok.stability
    reported_k = [int(k) for k in autok.n_clusters[1:-1]]
    adata.uns[key_added] = {
        "best_k": int(autok.best_k),
        "peaks": [int(k) for k in np.asarray(autok.peaks).tolist()],
        "reported_k": reported_k,
        "fitted_k": [int(k) for k in autok.n_clusters],
        "stability_mean": np.asarray(stability, dtype=float).mean(axis=1).tolist(),
        "stability_std": np.asarray(stability, dtype=float).std(axis=1).tolist(),
        "params": {
            "use_rep": use_rep,
            "n_clusters": list(n_clusters_param),
            "max_runs": int(max_runs),
            "convergence_tol": float(convergence_tol),
            "init": init,
        },
    }

    return adata if copy else None
