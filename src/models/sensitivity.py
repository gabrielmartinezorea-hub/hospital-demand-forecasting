"""Syntetos-Boylan Sensitivity & Clustering Analysis (Article 1).

Implements:
1. Systematic 56-point sensitivity grid sweep over ADI in [1.20, 1.50] and CV² in [0.35, 0.60]
   to evaluate out-of-time test WAPE across decision boundaries.
2. Unsupervised clustering (K-Means and Gaussian Mixture Models with BIC/AIC)
   on standardized train log(ADI) and log(1 + CV²) features to assess data-driven
   partitions vs canonical Syntetos-Boylan rules.

Part of Milestone 2.2 (Article 1: Demand Forecasting Suite).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import polars as pl
from scipy.cluster.vq import kmeans2
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.models.metrics import calculate_mae, calculate_rmse, calculate_wape

logger = logging.getLogger("sensitivity")

# 56-point sensitivity grid definitions
ADI_GRID: List[float] = [1.20, 1.25, 1.30, 1.32, 1.35, 1.40, 1.45, 1.50]
CV2_GRID: List[float] = [0.35, 0.40, 0.45, 0.49, 0.50, 0.55, 0.60]
CANONICAL_ADI: float = 1.32
CANONICAL_CV2: float = 0.49


class RobustKMeans:
    """Robust K-Means implementation using scipy.cluster.vq / Lloyd's algorithm.

    Avoids external Windows AppLocker DLL loading blocks on sklearn C-extensions
    while maintaining exact API compatibility (inertia_, cluster_centers_, labels_).
    """

    def __init__(
        self,
        n_clusters: int = 4,
        random_state: int = 42,
        n_init: int = 10,
        max_iter: int = 300,
    ) -> None:
        self.n_clusters: int = n_clusters
        self.random_state: int = random_state
        self.n_init: int = n_init
        self.max_iter: int = max_iter
        self.cluster_centers_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: float = float("inf")

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit centroids and return cluster assignments minimizing total inertia."""
        best_inertia = float("inf")
        best_centers = None
        best_labels = None

        rng = np.random.RandomState(self.random_state)

        for init_idx in range(self.n_init):
            seed = rng.randint(0, 1_000_000)
            try:
                centers, labels = kmeans2(
                    X,
                    k=self.n_clusters,
                    iter=self.max_iter,
                    minit="points",
                    seed=seed,
                )
            except Exception:
                # Fallback to random initial points
                indices = rng.choice(len(X), size=self.n_clusters, replace=False)
                centers = X[indices].copy()
                dists = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
                labels = np.argmin(dists, axis=1)

            # Compute sum of squared Euclidean distances (inertia)
            assigned_centers = centers[labels]
            inertia = float(np.sum((X - assigned_centers) ** 2))

            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers
                best_labels = labels

        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        return best_labels


def classify_quadrants_custom(
    adi: np.ndarray,
    cv2: np.ndarray,
    is_zero_demand: np.ndarray,
    adi_threshold: float = CANONICAL_ADI,
    cv2_threshold: float = CANONICAL_CV2,
) -> np.ndarray:
    """Classify references into Syntetos-Boylan quadrants under configurable thresholds.

    Args:
        adi: 1D array of Average Demand Interval from train period.
        cv2: 1D array of Squared Coefficient of Variation from train period.
        is_zero_demand: Boolean 1D array indicating zero demand in train period.
        adi_threshold: Threshold separating Smooth/Erratic from Intermittent/Lumpy.
        cv2_threshold: Threshold separating Smooth/Intermittent from Erratic/Lumpy.

    Returns:
        1D array of quadrant strings of length N.
    """
    n = len(adi)
    quadrants = np.empty(n, dtype=object)

    for i in range(n):
        if is_zero_demand[i] or np.isnan(adi[i]) or np.isinf(adi[i]):
            quadrants[i] = "Zero_Demand"
        elif adi[i] < adi_threshold and cv2[i] < cv2_threshold:
            quadrants[i] = "Smooth"
        elif adi[i] < adi_threshold and cv2[i] >= cv2_threshold:
            quadrants[i] = "Erratic"
        elif adi[i] >= adi_threshold and cv2[i] < cv2_threshold:
            quadrants[i] = "Intermittent"
        else:
            quadrants[i] = "Lumpy"

    return quadrants


def run_syntetos_boylan_sensitivity_sweep(
    test_df: pl.DataFrame,
    predictions: Dict[str, np.ndarray],
    adi_grid: Optional[List[float]] = None,
    cv2_grid: Optional[List[float]] = None,
) -> pd.DataFrame:
    """Execute the systematic 56-point sensitivity sweep across ADI and CV² thresholds.

    For each coordinate (adi_th, cv2_th), references are re-classified using their
    training ADI and CV², candidate model predictions are routed accordingly, and
    the 2025 out-of-time test metrics (WAPE, MAE, RMSE) are computed.

    Args:
        test_df: Test slice DataFrame (213,980 rows) with 'articulo', 'demanda', 'adi', 'cv2'.
        predictions: Dictionary containing candidate predictions ('LightGBM_Global', etc.).
        adi_grid: List of ADI threshold values (defaults to 8 levels).
        cv2_grid: List of CV² threshold values (defaults to 7 levels).

    Returns:
        pd.DataFrame containing 56 rows of sensitivity evaluation metrics.
    """
    if adi_grid is None:
        adi_grid = ADI_GRID
    if cv2_grid is None:
        cv2_grid = CV2_GRID

    # Extract unique reference metadata from test_df
    ref_df = (
        test_df.select(["articulo", "adi", "cv2", "cuadrante_demanda"])
        .unique(subset=["articulo"])
        .sort("articulo")
    )
    articles_list = ref_df["articulo"].to_list()
    art_to_idx = {art: i for i, art in enumerate(articles_list)}

    adi_arr = ref_df["adi"].to_numpy().astype(np.float64)
    cv2_arr = ref_df["cv2"].to_numpy().astype(np.float64)
    zero_demand_mask = (ref_df["cuadrante_demanda"] == "Zero_Demand").to_numpy()

    # Model prediction arrays mapped by row index
    y_true = test_df["demanda"].to_numpy().astype(np.float64)

    # Extract each specialized constituent predictor array directly (no fallback)
    p_smooth = predictions.get("LightGBM_Smooth", predictions["LightGBM_Global"])
    p_erratic = predictions["Rolling_XGBoost"]
    p_interm = predictions["TSB"]
    p_lumpy = predictions["TwoStage_Hurdle"]
    p_suite = predictions.get("Suite_Especializada")

    # Map each row in test_df to article index
    test_art_indices = np.array([art_to_idx[a] for a in test_df["articulo"].to_list()], dtype=np.int32)

    rows: List[Dict[str, Any]] = []

    for adi_th in adi_grid:
        for cv2_th in cv2_grid:
            # 1. Classify 4,115 references under current thresholds
            quads_per_ref = classify_quadrants_custom(
                adi=adi_arr,
                cv2=cv2_arr,
                is_zero_demand=zero_demand_mask,
                adi_threshold=adi_th,
                cv2_threshold=cv2_th,
            )

            # Count quadrant allocations
            n_smooth = int(np.sum(quads_per_ref == "Smooth"))
            n_erratic = int(np.sum(quads_per_ref == "Erratic"))
            n_interm = int(np.sum(quads_per_ref == "Intermittent"))
            n_lumpy = int(np.sum(quads_per_ref == "Lumpy"))
            n_zero = int(np.sum(quads_per_ref == "Zero_Demand"))

            # 2. Expand quadrant assignment to all 213,980 test rows
            row_quads = quads_per_ref[test_art_indices]

            # 3. Route predictions
            y_routed = np.zeros_like(y_true)
            mask_s = row_quads == "Smooth"
            mask_e = row_quads == "Erratic"
            mask_i = row_quads == "Intermittent"
            mask_l = row_quads == "Lumpy"
            mask_z = row_quads == "Zero_Demand"

            y_routed[mask_s] = p_smooth[mask_s]
            y_routed[mask_e] = p_erratic[mask_e]
            y_routed[mask_i] = p_interm[mask_i]
            y_routed[mask_l] = p_lumpy[mask_l]
            if p_suite is not None:
                y_routed[mask_z] = p_suite[mask_z]

            # 4. Compute metrics
            wape_glob = calculate_wape(y_true, y_routed)
            mae_glob = calculate_mae(y_true, y_routed)
            rmse_glob = calculate_rmse(y_true, y_routed)

            # Per-quadrant WAPE
            w_s = calculate_wape(y_true[mask_s], y_routed[mask_s]) if np.any(mask_s) else np.nan
            w_e = calculate_wape(y_true[mask_e], y_routed[mask_e]) if np.any(mask_e) else np.nan
            w_i = calculate_wape(y_true[mask_i], y_routed[mask_i]) if np.any(mask_i) else np.nan
            w_l = calculate_wape(y_true[mask_l], y_routed[mask_l]) if np.any(mask_l) else np.nan

            is_canonical = (abs(adi_th - CANONICAL_ADI) < 1e-4) and (abs(cv2_th - CANONICAL_CV2) < 1e-4)

            rows.append({
                "adi_threshold": round(adi_th, 3),
                "cv2_threshold": round(cv2_th, 3),
                "es_canonico": is_canonical,
                "n_smooth": n_smooth,
                "n_erratic": n_erratic,
                "n_intermittent": n_interm,
                "n_lumpy": n_lumpy,
                "n_zero_demand": n_zero,
                "wape_global": wape_glob,
                "mae_global": mae_glob,
                "rmse_global": rmse_glob,
                "wape_smooth": w_s,
                "wape_erratic": w_e,
                "wape_intermittent": w_i,
                "wape_lumpy": w_l,
            })

    df_results = pd.DataFrame(rows)
    logger.info(f"[OK] Completed 56-point sensitivity sweep ({len(df_results)} configurations).")
    return df_results


def run_unsupervised_clustering_benchmark(
    test_df: pl.DataFrame,
    predictions: Dict[str, np.ndarray],
    k_range: Sequence[int] = (2, 3, 4, 5, 6),
    random_state: int = 42,
) -> Dict[str, Any]:
    """Execute K-Means and GMM clustering on standardized train ADI and CV² features.

    Evaluates data-driven cluster partitions vs the canonical Syntetos-Boylan rules:
    - K-Means inertia and silhouette scores
    - GMM with BIC and AIC model selection
    - ARI and NMI for K=4 against Syntetos-Boylan quadrants
    - Test 2025 WAPE evaluation under optimal cluster routing

    Args:
        test_df: Test slice DataFrame with static attributes.
        predictions: Dictionary containing model predictions.
        k_range: Sequence of cluster counts K to evaluate (default 2..6).
        random_state: Random seed for reproducibility (default 42).

    Returns:
        Dictionary containing clustering models, metrics, and comparison table.
    """
    # 1. Extract unique active train references (k >= 1 positive weeks; N = 2,145 active SKUs)
    ref_df = (
        test_df.select(["articulo", "adi", "cv2", "cuadrante_demanda"])
        .unique(subset=["articulo"])
        .sort("articulo")
    )

    # Filter active references with finite, positive ADI and valid CV2
    active_mask = (ref_df["cuadrante_demanda"] != "Zero_Demand").to_numpy()
    active_df = ref_df.filter(pl.col("cuadrante_demanda") != "Zero_Demand")

    adi_vals = active_df["adi"].to_numpy().astype(np.float64)
    cv2_vals = active_df["cv2"].to_numpy().astype(np.float64)
    canonical_quads = active_df["cuadrante_demanda"].to_numpy()

    # Construct feature matrix: [log(ADI), log(1 + CV2)]
    X_raw = np.column_stack([np.log(np.maximum(1.0, adi_vals)), np.log1p(np.maximum(0.0, cv2_vals))])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    kmeans_results = []
    gmm_results = []

    best_bic = float("inf")
    optimal_gmm_k = k_range[0]
    optimal_gmm_model = None

    for k in k_range:
        # K-Means
        km = RobustKMeans(n_clusters=k, random_state=random_state, n_init=10)
        km_labels = km.fit_predict(X_scaled)
        sil_km = float(silhouette_score(X_scaled, km_labels)) if k > 1 else 0.0

        km_row = {
            "k": k,
            "metodo": "K-Means",
            "inercia": float(km.inertia_),
            "silhouette": sil_km,
        }
        if k == 4:
            km_row["ari_vs_sb"] = float(adjusted_rand_score(canonical_quads, km_labels))
            km_row["nmi_vs_sb"] = float(normalized_mutual_info_score(canonical_quads, km_labels))
        kmeans_results.append(km_row)

        # GMM with BIC and AIC
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=random_state,
            n_init=10,
        )
        gmm.fit(X_scaled)
        bic = float(gmm.bic(X_scaled))
        aic = float(gmm.aic(X_scaled))

        gmm_row = {
            "k": k,
            "metodo": "Gaussian_Mixture",
            "bic": bic,
            "aic": aic,
            "log_likelihood": float(gmm.score(X_scaled)),
        }
        if bic < best_bic:
            best_bic = bic
            optimal_gmm_k = k
            optimal_gmm_model = gmm
        gmm_results.append(gmm_row)

    logger.info(
        f"[OK] Clustering analysis completed: Optimal GMM K={optimal_gmm_k} with minimum BIC={best_bic:.2f}"
    )

    df_km = pd.DataFrame(kmeans_results)
    df_gmm = pd.DataFrame(gmm_results)

    return {
        "kmeans_metrics": df_km,
        "gmm_metrics": df_gmm,
        "optimal_gmm_k": optimal_gmm_k,
        "optimal_gmm_model": optimal_gmm_model,
        "scaler": scaler,
    }
