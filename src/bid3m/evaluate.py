import gc
import os
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestRegressor
from .alphaearth import export_alphaearth_features
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from bid3m.api import BID3M
from bid3m.core.spatial import _extract_coords_array


def _to_numpy_2d(arr):
    if isinstance(arr, pd.DataFrame):
        return arr.to_numpy(dtype=np.float64), list(arr.columns), arr.index
    arr_np = np.asarray(arr, dtype=np.float64)
    if arr_np.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr_np.shape}.")
    return arr_np, [f"species_{i}" for i in range(arr_np.shape[1])], None


def _slice_rows(obj, mask):
    if obj is None:
        return None
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return obj.iloc[mask]
    return np.asarray(obj)[mask]


def compute_auc_roc(y_true, y_pred):
    """Compute ROC-AUC for a single species, returning NaN if only one class is present."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if np.unique(y_t).size < 2:
        return np.nan
    return float(roc_auc_score(y_t, y_p))


def compute_auc_pr(y_true, y_pred):
    """Compute PR-AUC (Average Precision) for a single species, returning NaN if no presences."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if np.sum(y_t > 0) < 1:
        return np.nan
    return float(average_precision_score(y_t, y_p))


def compute_boyce_index(presence_preds, background_preds, n_bins=101, window_width=0.1):
    """
    Compute the Continuous Boyce Index (CBI) using a moving suitability window.

    Args:
        presence_preds: 1D array of predicted suitability/intensity at observed presences.
        background_preds: 1D array of predicted suitability/intensity across all reference/background sites.
        n_bins (int): Number of moving-window centres across the suitability range.
        window_width (float): Relative window width as a fraction of the suitability span.

    Returns:
        float: Spearman rank correlation between bin midpoints and P/E ratios, or NaN if undefined.
    """
    pres = np.asarray(presence_preds, dtype=np.float64)
    bg = np.asarray(background_preds, dtype=np.float64)
    pres = pres[np.isfinite(pres)]
    bg = bg[np.isfinite(bg)]

    if pres.size < 2 or bg.size < 2:
        return np.nan

    min_val = float(min(np.min(pres), np.min(bg)))
    max_val = float(max(np.max(pres), np.max(bg)))
    span = max_val - min_val
    if span <= 0.0:
        return np.nan

    half_w = 0.5 * window_width * span
    centres = np.linspace(min_val, max_val, n_bins)

    pe_ratios = []
    valid_centres = []
    for c in centres:
        low = c - half_w
        high = c + half_w
        if c == max_val:
            e_count = np.sum((bg >= low) & (bg <= high))
            p_count = np.sum((pres >= low) & (pres <= high))
        else:
            e_count = np.sum((bg >= low) & (bg < high))
            p_count = np.sum((pres >= low) & (pres < high))

        if e_count > 0:
            p_freq = p_count / pres.size
            e_freq = e_count / bg.size
            pe_ratios.append(p_freq / e_freq)
            valid_centres.append(c)

    if len(valid_centres) < 2 or np.std(pe_ratios) == 0.0:
        return np.nan

    res = spearmanr(valid_centres, pe_ratios)
    return float(res.statistic) if np.isfinite(res.statistic) else np.nan


def compute_tss_metrics(y_true, y_pred, threshold=0.5):
    """
    Compute True Skill Statistic (TSS), Sensitivity, and Specificity at a given threshold.
    """
    y_t = np.asarray(y_true, dtype=np.float64) > 0
    y_p = np.asarray(y_pred, dtype=np.float64) >= float(threshold)

    n_pos = int(np.sum(y_t))
    n_neg = int(np.sum(~y_t))

    sensitivity = float(np.sum(y_t & y_p) / n_pos) if n_pos > 0 else np.nan
    specificity = float(np.sum((~y_t) & (~y_p)) / n_neg) if n_neg > 0 else np.nan
    tss = (
        float(sensitivity + specificity - 1.0)
        if np.isfinite(sensitivity) and np.isfinite(specificity)
        else np.nan
    )
    return tss, sensitivity, specificity


def calibrate_max_tss_thresholds(y_true, y_pred, grid_size=101):
    """
    Calibrate per-species classification thresholds that maximise TSS on (y_true, y_pred).
    """
    y_t_mat, _, _ = _to_numpy_2d(y_true)
    y_p_mat, _, _ = _to_numpy_2d(y_pred)
    n_species = y_t_mat.shape[1]
    thresholds = np.full(n_species, 0.5, dtype=np.float64)
    grid = np.linspace(0.01, 0.99, grid_size)

    for j in range(n_species):
        yt = y_t_mat[:, j] > 0
        yp = y_p_mat[:, j]
        n_pos = int(np.sum(yt))
        n_neg = int(np.sum(~yt))
        if n_pos == 0 or n_neg == 0:
            continue

        preds_pos = yp[yt]
        preds_neg = yp[~yt]
        sens = np.mean(preds_pos[:, None] >= grid[None, :], axis=0)
        spec = np.mean(preds_neg[:, None] < grid[None, :], axis=0)
        tss_vals = sens + spec - 1.0
        best_idx = int(np.argmax(tss_vals))
        thresholds[j] = float(grid[best_idx])

    return thresholds


def compute_brier_score(y_true, y_pred):
    """Compute Brier score for a single species."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, 1.0)
    return float(brier_score_loss(y_t, y_p))


def compute_calibration_curve(y_true, y_pred, n_bins=10, strategy="quantile"):
    """
    Compute binned reliability / calibration curve for pooled predictions.
    """
    y_t = (np.asarray(y_true, dtype=np.float64).ravel() > 0).astype(int)
    y_p = np.clip(np.asarray(y_pred, dtype=np.float64).ravel(), 0.0, 1.0)

    if y_t.size == 0 or np.unique(y_t).size < 2:
        return pd.DataFrame(columns=["bin", "mean_pred", "obs_freq", "count"])

    used_strategy = strategy
    if strategy == "quantile":
        edges = np.unique(np.quantile(y_p, np.linspace(0.0, 1.0, n_bins + 1)))
        if edges.size < 3:
            used_strategy = "uniform"

    obs_freq, mean_pred = calibration_curve(
        y_t, y_p, n_bins=n_bins, strategy=used_strategy
    )

    if used_strategy == "quantile":
        edges = np.quantile(y_p, np.linspace(0.0, 1.0, n_bins + 1))
        edges = np.unique(edges)
        edges[0] -= 1e-12
        edges[-1] += 1e-12
        counts, _ = np.histogram(y_p, bins=edges)
        counts = counts[counts > 0]
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        edges[0] -= 1e-12
        edges[-1] += 1e-12
        counts, _ = np.histogram(y_p, bins=edges)
        counts = counts[counts > 0]

    n_out = len(mean_pred)
    return pd.DataFrame(
        {
            "bin": np.arange(1, n_out + 1),
            "mean_pred": mean_pred,
            "obs_freq": obs_freq,
            "count": counts[:n_out] if len(counts) >= n_out else np.nan,
        }
    )


def compute_community_metrics(y_true, y_pred, thresholds=None):
    """
    Compute JSDM community-level metrics across sites:
      - Site richness correlation (Pearson r, Spearman rho), R^2, RMSE, MAE
      - Mean site-level Sorensen similarity (when thresholds are provided)
    """
    y_t_mat, _, _ = _to_numpy_2d(y_true)
    y_p_mat, _, _ = _to_numpy_2d(y_pred)

    obs_richness = np.sum(y_t_mat > 0, axis=1).astype(np.float64)
    pred_richness = np.sum(y_p_mat, axis=1).astype(np.float64)

    if obs_richness.size < 2 or np.std(obs_richness) == 0.0 or np.std(pred_richness) == 0.0:
        r_pearson = np.nan
        r_spearman = np.nan
    else:
        r_pearson = float(pearsonr(obs_richness, pred_richness).statistic)
        r_spearman = float(spearmanr(obs_richness, pred_richness).statistic)

    r2 = float(r2_score(obs_richness, pred_richness)) if obs_richness.size >= 2 else np.nan
    rmse = float(root_mean_squared_error(obs_richness, pred_richness))
    mae = float(mean_absolute_error(obs_richness, pred_richness))

    mean_sorensen = np.nan
    if thresholds is not None:
        thresh_arr = np.asarray(thresholds, dtype=np.float64)[None, :]
        y_hat = y_p_mat >= thresh_arr
        y_obs = y_t_mat > 0
        tp = np.sum(y_obs & y_hat, axis=1).astype(np.float64)
        fp = np.sum((~y_obs) & y_hat, axis=1).astype(np.float64)
        fn = np.sum(y_obs & (~y_hat), axis=1).astype(np.float64)
        denom = 2.0 * tp + fp + fn
        valid = denom > 0
        if np.any(valid):
            mean_sorensen = float(np.mean((2.0 * tp[valid]) / denom[valid]))

    return {
        "richness_pearson_r": r_pearson,
        "richness_spearman_r": r_spearman,
        "richness_r2": r2,
        "richness_rmse": rmse,
        "richness_mae": mae,
        "mean_sorensen": mean_sorensen,
    }


def evaluate_site_predictions(
    y_true,
    y_pred,
    thresholds=None,
    species_names=None,
    n_calibration_bins=10,
):
    """
    Evaluate site-level species occurrence predictions against observed presence/absence data.
    """
    y_t_mat, inferred_names, _ = _to_numpy_2d(y_true)
    y_p_mat, _, _ = _to_numpy_2d(y_pred)

    if y_t_mat.shape != y_p_mat.shape:
        raise ValueError(
            f"Shape mismatch: y_true has shape {y_t_mat.shape}, y_pred has shape {y_p_mat.shape}."
        )

    names = list(species_names) if species_names is not None else inferred_names
    used_thresholds = (
        np.asarray(thresholds, dtype=np.float64)
        if thresholds is not None
        else calibrate_max_tss_thresholds(y_t_mat, y_p_mat)
    )

    rows = []
    for j, sp in enumerate(names):
        yt = y_t_mat[:, j]
        yp = y_p_mat[:, j]
        n_pres = int(np.sum(yt > 0))
        prev = float(n_pres / yt.shape[0]) if yt.shape[0] > 0 else np.nan
        tss, sens, spec = compute_tss_metrics(yt, yp, threshold=used_thresholds[j])

        rows.append(
            {
                "species": sp,
                "n_presences": n_pres,
                "prevalence": prev,
                "auc_roc": compute_auc_roc(yt, yp),
                "auc_pr": compute_auc_pr(yt, yp),
                "boyce": compute_boyce_index(yp[yt > 0], yp),
                "tss": tss,
                "sensitivity": sens,
                "specificity": spec,
                "threshold": float(used_thresholds[j]),
                "brier": compute_brier_score(yt, yp),
            }
        )

    per_species_df = pd.DataFrame(rows)
    community = compute_community_metrics(y_t_mat, y_p_mat, thresholds=used_thresholds)
    calibration_df = compute_calibration_curve(
        y_t_mat, y_p_mat, n_bins=n_calibration_bins
    )

    metric_cols = [
        "auc_roc",
        "auc_pr",
        "boyce",
        "tss",
        "sensitivity",
        "specificity",
        "brier",
    ]
    summary = {}
    for col in metric_cols:
        vals = per_species_df[col].dropna().to_numpy(dtype=np.float64)
        summary[f"{col}_mean"] = float(np.mean(vals)) if vals.size > 0 else np.nan
        summary[f"{col}_sd"] = float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan
    summary.update(community)

    return {
        "per_species": per_species_df,
        "community": community,
        "summary": summary,
        "calibration": calibration_df,
    }


def make_spatial_blocks(coords, block_size=25000.0, n_folds=5, seed=42):
    """
    Assign spatial coordinates to contiguous square blocks and partition non-empty
    blocks into balanced cross-validation folds.
    """
    coords_arr = _extract_coords_array(coords)
    n_sites = coords_arr.shape[0]
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}.")

    x_min = float(np.min(coords_arr[:, 0]))
    y_min = float(np.min(coords_arr[:, 1]))

    ix = np.floor((coords_arr[:, 0] - x_min) / float(block_size)).astype(np.int64)
    iy = np.floor((coords_arr[:, 1] - y_min) / float(block_size)).astype(np.int64)

    block_keys = list(zip(ix.tolist(), iy.tolist()))
    unique_blocks = sorted(set(block_keys))
    if len(unique_blocks) < n_folds:
        raise ValueError(
            f"Only {len(unique_blocks)} non-empty spatial blocks found with block_size={block_size}, "
            f"which is fewer than n_folds={n_folds}. Reduce block_size or n_folds."
        )

    block_to_idx = {b: idx for idx, b in enumerate(unique_blocks)}
    block_ids = np.array([block_to_idx[b] for b in block_keys], dtype=np.int64)

    block_counts = np.bincount(block_ids, minlength=len(unique_blocks))
    rng = np.random.default_rng(seed)
    shuffled_order = rng.permutation(len(unique_blocks))
    # Sort descending by block size (using shuffled order to break ties randomly)
    ordered_blocks = sorted(
        shuffled_order.tolist(), key=lambda b_idx: int(block_counts[b_idx]), reverse=True
    )

    fold_counts = np.zeros(n_folds, dtype=np.int64)
    block_to_fold = np.zeros(len(unique_blocks), dtype=np.int64)
    for b_idx in ordered_blocks:
        target_fold = int(np.argmin(fold_counts))
        block_to_fold[b_idx] = target_fold
        fold_counts[target_fold] += block_counts[b_idx]

    fold_ids = block_to_fold[block_ids]
    block_key_to_fold = {
        unique_blocks[b_idx]: int(block_to_fold[b_idx])
        for b_idx in range(len(unique_blocks))
    }

    return {
        "fold_ids": fold_ids,
        "block_ids": block_ids,
        "grid_origin": (x_min, y_min),
        "block_size": float(block_size),
        "block_key_to_fold": block_key_to_fold,
    }


def _extract_po_coords(y_po, coords_po=None):
    if coords_po is not None:
        coords_arr = _extract_coords_array(coords_po)
        if len(coords_arr) != len(y_po):
            raise ValueError(
                f"Length mismatch: y_po has {len(y_po)} rows, but coords_po has {len(coords_arr)} rows."
            )
        return coords_arr
    if isinstance(y_po, pd.DataFrame):
        cols_lower = [str(c).strip().lower() for c in y_po.columns]
        for c1, c2 in [("x", "y"), ("lon", "lat"), ("long", "lat"), ("longitude", "latitude")]:
            if c1 in cols_lower and c2 in cols_lower:
                col_x = y_po.columns[cols_lower.index(c1)]
                col_y = y_po.columns[cols_lower.index(c2)]
                return _extract_coords_array(y_po[[col_x, col_y]])
    raise ValueError(
        "coords_po must be provided (or y_po must contain coordinate columns such as 'x'/'y' or 'lon'/'lat') "
        "when y_po is supplied for spatial_block_cv."
    )


def _assign_coords_to_folds(coords, grid_info, n_folds=5, seed=42, seed_offset=1):
    coords_arr = _extract_coords_array(coords)
    x_min, y_min = grid_info["grid_origin"]
    bs = grid_info["block_size"]
    ix = np.floor((coords_arr[:, 0] - x_min) / bs).astype(np.int64)
    iy = np.floor((coords_arr[:, 1] - y_min) / bs).astype(np.int64)
    block_key_to_fold = grid_info["block_key_to_fold"]

    keys = list(zip(ix.tolist(), iy.tolist()))
    unseen_blocks = sorted(set(keys) - set(block_key_to_fold.keys()))
    if unseen_blocks:
        unseen_counts = {b: 0 for b in unseen_blocks}
        for k in keys:
            if k in unseen_counts:
                unseen_counts[k] += 1
        rng = np.random.default_rng(seed + seed_offset)
        perm = rng.permutation(len(unseen_blocks))
        ordered_unseen = sorted(
            [unseen_blocks[i] for i in perm],
            key=lambda b: unseen_counts[b],
            reverse=True,
        )
        fold_counts = np.zeros(n_folds, dtype=np.int64)
        for b in ordered_unseen:
            target_fold = int(np.argmin(fold_counts))
            block_key_to_fold[b] = target_fold
            fold_counts[target_fold] += unseen_counts[b]

    return np.array([block_key_to_fold[k] for k in keys], dtype=np.int64)


_AE_META_COLS = {"site_index", "index", "x", "y", "lon", "lat"}


def _extract_ae_array(ae_features, n_sites):
    """Normalise AlphaEarth embeddings (DataFrame, ndarray, or CSV path) to (n_sites, D)."""
    if isinstance(ae_features, (str, os.PathLike)):
        ae_df = pd.read_csv(ae_features)
    elif isinstance(ae_features, pd.DataFrame):
        ae_df = ae_features
    else:
        arr = np.asarray(ae_features, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != n_sites:
            raise ValueError(
                f"Expected ae_features with shape ({n_sites}, D), got {arr.shape}."
            )
        return arr

    keep_cols = [c for c in ae_df.columns if str(c).lower() not in _AE_META_COLS]
    if not keep_cols:
        raise ValueError("ae_features contains no feature columns after dropping metadata.")
    arr = ae_df[keep_cols].to_numpy(dtype=np.float64)
    if arr.shape[0] != n_sites:
        raise ValueError(
            f"Length mismatch: y_pa has {n_sites} rows, but ae_features has {arr.shape[0]} rows."
        )
    return arr


def _reconstruct_realised_from_w(p_pool, w_pred, gamma_zero, z_j):
    """Reconstruct P_realised = P_pool * (1 - sigmoid(gamma_0 + W_pred @ Z^T))."""
    p_pool_arr = np.asarray(p_pool, dtype=np.float64)
    w_arr = np.asarray(w_pred, dtype=np.float64)
    gz_arr = np.asarray(gamma_zero, dtype=np.float64).ravel()
    z_arr = np.asarray(z_j, dtype=np.float64)
    if w_arr.ndim == 1:
        w_arr = w_arr[:, None]
    if z_arr.ndim == 1:
        z_arr = z_arr[:, None]

    logits = gz_arr[None, :] + w_arr @ z_arr.T
    pi_hat = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    return np.clip(p_pool_arr * (1.0 - pi_hat), 1e-7, 1.0 - 1e-7)


def spatial_block_cv(
    y_pa,
    x_pa,
    coords=None,
    coords_pa=None,
    y_po=None,
    x_po=None,
    bias_po=None,
    bg_po=None,
    coords_po=None,
    coords_bg=None,
    ae_features=None,
    rf_kwargs=None,
    n_folds=5,
    block_size=25000.0,
    seed=42,
    n_calibration_bins=10,
    pred_batch_size=256,
    model_kwargs=None,
    fit_kwargs=None,
    **kwargs,
):
    """
    Perform k-fold spatial block cross-validation on BID3M site predictions.

    Pass ``coords`` for spatial blocking with a non-spatial BID3M model (no spatial
    autocorrelation term), or pass ``coords_pa`` to also enable the HSGP spatial model.
    For presence-only data, pass ``coords_po`` (and optionally ``coords_bg`` for
    background quadrature points) so PO and background points are blocked on the
    same spatial grid.

    Accepts the same flat model and fit keyword arguments as ``BID3M(...)``
    (e.g. ``model_type``, ``num_factors``, ``num_iterations``, ``num_samples``,
    ``cuda``, ``pa_po_weight``, ``batch_size``, ``categorical_cols``).
    """
    blocking_coords = coords_pa if coords_pa is not None else coords
    if blocking_coords is None:
        raise ValueError(
            "Either 'coords' (for spatial blocking) or 'coords_pa' "
            "(for spatial blocking + HSGP spatial model) must be provided."
        )
    use_spatial_model = coords_pa is not None

    y_pa_np, species_names, site_index = _to_numpy_2d(y_pa)
    n_sites, n_species = y_pa_np.shape
    ae_arr = _extract_ae_array(ae_features, n_sites) if ae_features is not None else None
    oof_w_pred = None
    w_columns = None

    grid_info = make_spatial_blocks(
        blocking_coords, block_size=block_size, n_folds=n_folds, seed=seed
    )
    fold_ids = grid_info["fold_ids"]

    po_fold_ids = None
    if y_po is not None:
        po_coords_arr = _extract_po_coords(y_po, coords_po=coords_po)
        po_fold_ids = _assign_coords_to_folds(
            po_coords_arr, grid_info, n_folds=n_folds, seed=seed, seed_offset=1
        )

    bg_fold_ids = None
    if bg_po is not None and coords_bg is not None:
        if len(coords_bg) != len(bg_po):
            raise ValueError(
                f"Length mismatch: bg_po has {len(bg_po)} rows, but coords_bg has {len(coords_bg)} rows."
            )
        bg_fold_ids = _assign_coords_to_folds(
            coords_bg, grid_info, n_folds=n_folds, seed=seed, seed_offset=2
        )

    fit_only_keys = {"pa_po_weight", "po_weights", "categorical_cols", "batch_size"}
    flat_model_kwargs = {k: v for k, v in kwargs.items() if k not in fit_only_keys}
    flat_fit_kwargs = {k: v for k, v in kwargs.items() if k in fit_only_keys}

    m_kwargs = {**flat_model_kwargs, **(model_kwargs or {})}
    f_kwargs = {**flat_fit_kwargs, **(fit_kwargs or {})}

    oof_preds = np.full((n_sites, n_species), np.nan, dtype=np.float64)
    oof_thresholds = np.full((n_sites, n_species), np.nan, dtype=np.float64)
    fold_rows = []
    po_boyce_folds = []

    for k in range(n_folds):
        test_mask = fold_ids == k
        train_mask = ~test_mask

        y_train = _slice_rows(y_pa, train_mask)
        x_train = _slice_rows(x_pa, train_mask)
        coords_train = _slice_rows(coords_pa, train_mask) if use_spatial_model else None

        y_test = _slice_rows(y_pa, test_mask)
        x_test = _slice_rows(x_pa, test_mask)
        coords_test = _slice_rows(coords_pa, test_mask) if use_spatial_model else None

        po_train_kwargs = {}
        if y_po is not None and po_fold_ids is not None:
            po_train_mask = po_fold_ids != k
            po_train_kwargs["y_po"] = _slice_rows(y_po, po_train_mask)
            po_train_kwargs["x_po"] = _slice_rows(x_po, po_train_mask)
            po_train_kwargs["bias_po"] = _slice_rows(bias_po, po_train_mask)
            if bg_po is not None and bg_fold_ids is not None:
                po_train_kwargs["bg_po"] = _slice_rows(bg_po, bg_fold_ids != k)
            else:
                po_train_kwargs["bg_po"] = bg_po

        model = BID3M(**m_kwargs)
        model.fit(
            y_pa=y_train,
            x_pa=x_train,
            coords_pa=coords_train,
            strict_po_species=False,
            **po_train_kwargs,
            **f_kwargs,
        )

        train_pred = model.realised(
            pred_batch_size=pred_batch_size, return_means=True
        ).to_numpy(dtype=np.float64)
        train_thresholds = calibrate_max_tss_thresholds(y_train, train_pred)

        if ae_arr is not None:
            w_train_df = model.w_i(return_means=True)
            w_train = w_train_df.to_numpy(dtype=np.float64)
            n_factors = w_train.shape[1]
            if oof_w_pred is None:
                oof_w_pred = np.full((n_sites, n_factors), np.nan, dtype=np.float64)
                w_columns = list(w_train_df.columns)

            gz_np = model.gamma_zero(return_means=True).to_numpy(dtype=np.float64)
            z_np = model.z_j(return_means=True).to_numpy(dtype=np.float64)

            rf_params = {
                "n_estimators": 200,
                "n_jobs": -1,
                "random_state": seed + k,
                **(rf_kwargs or {}),
            }
            rf = RandomForestRegressor(**rf_params)
            rf_target = w_train if n_factors > 1 else w_train.ravel()
            rf.fit(ae_arr[train_mask], rf_target)
            w_test_pred = np.asarray(rf.predict(ae_arr[test_mask]), dtype=np.float64)
            if w_test_pred.ndim == 1:
                w_test_pred = w_test_pred[:, None]
            oof_w_pred[test_mask] = w_test_pred

            p_pool_test = model.pool(
                x=x_test,
                coords=coords_test,
                pred_batch_size=pred_batch_size,
                return_means=True,
            ).to_numpy(dtype=np.float64)
            test_pred = _reconstruct_realised_from_w(
                p_pool_test, w_test_pred, gz_np, z_np
            )
        else:
            test_pred = model.realised(
                x=x_test,
                coords=coords_test,
                pred_batch_size=pred_batch_size,
                return_means=True,
            ).to_numpy(dtype=np.float64)

        oof_preds[test_mask] = test_pred
        oof_thresholds[test_mask] = train_thresholds[None, :]

        fold_eval = evaluate_site_predictions(
            y_test,
            test_pred,
            thresholds=train_thresholds,
            species_names=species_names,
            n_calibration_bins=n_calibration_bins,
        )
        fold_summary = {"fold": k, "n_train": int(np.sum(train_mask)), "n_test": int(np.sum(test_mask))}
        fold_summary.update(fold_eval["summary"])
        fold_rows.append(fold_summary)

        if y_po is not None and bg_po is not None and po_fold_ids is not None:
            po_test_mask = po_fold_ids == k
            if np.any(po_test_mask):
                y_po_test = _slice_rows(y_po, po_test_mask)
                x_po_test = _slice_rows(x_po, po_test_mask)
                po_test_rates = model.po_intensity(
                    x=x_po_test,
                    bias=None,
                    pred_batch_size=pred_batch_size,
                    return_means=True,
                )
                bg_eval = (
                    _slice_rows(bg_po, bg_fold_ids == k)
                    if bg_fold_ids is not None and np.any(bg_fold_ids == k)
                    else bg_po
                )
                bg_rates = model.po_intensity(
                    x=bg_eval,
                    bias=None,
                    pred_batch_size=pred_batch_size,
                    return_means=True,
                )
                if isinstance(y_po_test, pd.DataFrame):
                    sp_col = (
                        y_po_test["species"]
                        if "species" in y_po_test.columns
                        else y_po_test.iloc[:, 0]
                    )
                else:
                    sp_col = pd.Series(np.asarray(y_po_test).ravel())

                fold_po_boyce = {"fold": k}
                for sp in species_names:
                    sp_mask = (sp_col == sp).to_numpy()
                    if np.sum(sp_mask) >= 2 and sp in po_test_rates.columns:
                        fold_po_boyce[sp] = compute_boyce_index(
                            po_test_rates.loc[sp_mask, sp].to_numpy(),
                            bg_rates[sp].to_numpy(),
                        )
                    else:
                        fold_po_boyce[sp] = np.nan
                po_boyce_folds.append(fold_po_boyce)

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    fold_summaries_df = pd.DataFrame(fold_rows)
    mean_thresholds = np.nanmean(oof_thresholds, axis=0)
    oof_eval = evaluate_site_predictions(
        y_pa_np,
        oof_preds,
        thresholds=mean_thresholds,
        species_names=species_names,
        n_calibration_bins=n_calibration_bins,
    )

    oof_df = pd.DataFrame(oof_preds, index=site_index, columns=species_names)
    oof_sum = oof_eval["summary"]

    species_metrics = [
        "auc_roc",
        "auc_pr",
        "boyce",
        "tss",
        "sensitivity",
        "specificity",
        "brier",
    ]
    community_metrics = [
        "richness_pearson_r",
        "richness_spearman_r",
        "richness_r2",
        "richness_rmse",
        "richness_mae",
        "mean_sorensen",
    ]

    summary_rows = []
    for m in species_metrics:
        fold_col = f"{m}_mean"
        vals = (
            fold_summaries_df[fold_col].dropna().to_numpy(dtype=np.float64)
            if fold_col in fold_summaries_df.columns
            else np.array([], dtype=np.float64)
        )
        summary_rows.append(
            {
                "metric": m,
                "oof": oof_sum.get(f"{m}_mean", np.nan),
                "oof_sd": oof_sum.get(f"{m}_sd", np.nan),
                "cv_mean": float(np.mean(vals)) if vals.size > 0 else np.nan,
                "cv_sd": float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan,
            }
        )

    for m in community_metrics:
        vals = (
            fold_summaries_df[m].dropna().to_numpy(dtype=np.float64)
            if m in fold_summaries_df.columns
            else np.array([], dtype=np.float64)
        )
        summary_rows.append(
            {
                "metric": m,
                "oof": oof_sum.get(m, np.nan),
                "oof_sd": np.nan,
                "cv_mean": float(np.mean(vals)) if vals.size > 0 else np.nan,
                "cv_sd": float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan,
            }
        )

    result = {
        "fold_summaries": fold_summaries_df,
        "per_species_oof": oof_eval["per_species"],
        "overall_summary": pd.DataFrame(summary_rows),
        "calibration": oof_eval["calibration"],
        "oof_predictions": oof_df,
        "fold_ids": fold_ids,
    }
    if oof_w_pred is not None:
        result["oof_w_pred"] = pd.DataFrame(
            oof_w_pred, index=site_index, columns=w_columns
        )

    if po_boyce_folds:
        po_df = pd.DataFrame(po_boyce_folds).set_index("fold")
        result["po_boyce_oof"] = pd.DataFrame(
            {
                "species": species_names,
                "po_boyce_mean": [po_df[sp].mean() for sp in species_names],
                "po_boyce_sd": [po_df[sp].std() for sp in species_names],
            }
        )
        valid_po = result["po_boyce_oof"]["po_boyce_mean"].dropna().to_numpy()
        po_row = pd.DataFrame(
            [
                {
                    "metric": "po_boyce",
                    "oof": np.nan,
                    "oof_sd": np.nan,
                    "cv_mean": float(np.mean(valid_po)) if valid_po.size > 0 else np.nan,
                    "cv_sd": float(np.std(valid_po, ddof=1)) if valid_po.size > 1 else np.nan,
                }
            ]
        )
        result["overall_summary"] = pd.concat(
            [result["overall_summary"], po_row], ignore_index=True
        )

    return result


def export_spatial_block_cv_folds(
    out_dir,
    y_pa,
    x_pa,
    coords=None,
    coords_pa=None,
    y_po=None,
    x_po=None,
    bias_po=None,
    bg_po=None,
    coords_po=None,
    coords_bg=None,
    n_folds=5,
    block_size=25000.0,
    seed=42,
    pred_batch_size=256,
    model_kwargs=None,
    fit_kwargs=None,
    **kwargs,
):
    """Run spatial block CV and export per-fold W_1..W_K, gamma_zero, Z, and P_pool."""
    from .api import BID3M

    blocking_coords = coords_pa if coords_pa is not None else coords
    if blocking_coords is None:
        raise ValueError("Either 'coords' or 'coords_pa' must be provided.")
    use_spatial_model = coords_pa is not None

    y_pa_np, species_names, site_index = _to_numpy_2d(y_pa)
    grid_info = make_spatial_blocks(
        blocking_coords, block_size=block_size, n_folds=n_folds, seed=seed
    )
    fold_ids = grid_info["fold_ids"]

    po_fold_ids = None
    if y_po is not None:
        po_coords_arr = _extract_po_coords(y_po, coords_po=coords_po)
        po_fold_ids = _assign_coords_to_folds(
            po_coords_arr, grid_info, n_folds=n_folds, seed=seed, seed_offset=1
        )

    bg_fold_ids = None
    if bg_po is not None and coords_bg is not None:
        bg_fold_ids = _assign_coords_to_folds(
            coords_bg, grid_info, n_folds=n_folds, seed=seed, seed_offset=2
        )

    fit_only_keys = {"pa_po_weight", "po_weights", "categorical_cols", "batch_size"}
    m_kwargs = {
        **{k: v for k, v in kwargs.items() if k not in fit_only_keys},
        **(model_kwargs or {}),
    }
    f_kwargs = {
        **{k: v for k, v in kwargs.items() if k in fit_only_keys},
        **(fit_kwargs or {}),
    }

    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"site_index": site_index, "fold": fold_ids}).to_csv(
        os.path.join(out_dir, "fold_ids.csv"), index=False
    )

    for k in range(n_folds):
        test_mask = fold_ids == k
        train_mask = ~test_mask
        y_train = _slice_rows(y_pa, train_mask)
        x_train = _slice_rows(x_pa, train_mask)
        coords_train = _slice_rows(coords_pa, train_mask) if use_spatial_model else None
        x_test = _slice_rows(x_pa, test_mask)
        coords_test = _slice_rows(coords_pa, test_mask) if use_spatial_model else None

        po_train_kwargs = {}
        if y_po is not None and po_fold_ids is not None:
            po_train_mask = po_fold_ids != k
            po_train_kwargs["y_po"] = _slice_rows(y_po, po_train_mask)
            po_train_kwargs["x_po"] = _slice_rows(x_po, po_train_mask)
            po_train_kwargs["bias_po"] = _slice_rows(bias_po, po_train_mask)
            po_train_kwargs["bg_po"] = (
                _slice_rows(bg_po, bg_fold_ids != k)
                if bg_po is not None and bg_fold_ids is not None
                else bg_po
            )

        model = BID3M(**m_kwargs)
        model.fit(
            y_pa=y_train,
            x_pa=x_train,
            coords_pa=coords_train,
            strict_po_species=False,
            **po_train_kwargs,
            **f_kwargs,
        )

        fold_dir = os.path.join(out_dir, f"fold_{k}")
        os.makedirs(fold_dir, exist_ok=True)
        model.w_i(return_means=True).to_csv(os.path.join(fold_dir, "w_train.csv"))
        model.gamma_zero(return_means=True).to_csv(
            os.path.join(fold_dir, "gamma_zero.csv")
        )
        model.z_j(return_means=True).to_csv(os.path.join(fold_dir, "z_j.csv"))
        model.pool(
            x=x_test, coords=coords_test, pred_batch_size=pred_batch_size, return_means=True
        ).to_csv(os.path.join(fold_dir, "p_pool_test.csv"))
        model.realised(
            pred_batch_size=pred_batch_size, return_means=True
        ).to_csv(os.path.join(fold_dir, "train_pred.csv"))

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {"out_dir": out_dir, "fold_ids": fold_ids, "species_names": species_names}


def evaluate_alphaearth_cv(
    folds_dir,
    y_pa,
    ae_features,
    rf_kwargs=None,
    seed=42,
    n_calibration_bins=10,
):
    """Evaluate exported spatial CV folds by predicting all W_1..W_K from AlphaEarth."""
    y_pa_np, species_names, site_index = _to_numpy_2d(y_pa)
    n_sites, n_species = y_pa_np.shape
    ae_arr = _extract_ae_array(ae_features, n_sites)
    fold_ids = pd.read_csv(os.path.join(folds_dir, "fold_ids.csv"))["fold"].to_numpy(
        dtype=np.int64
    )
    n_folds = int(np.max(fold_ids) + 1)

    oof_preds = np.full((n_sites, n_species), np.nan, dtype=np.float64)
    oof_w_pred = None
    w_columns = None
    fold_rows = []

    for k in range(n_folds):
        fold_dir = os.path.join(folds_dir, f"fold_{k}")
        test_mask = fold_ids == k
        train_mask = ~test_mask

        w_train_df = pd.read_csv(os.path.join(fold_dir, "w_train.csv"), index_col=0)
        w_train = w_train_df.to_numpy(dtype=np.float64)
        n_factors = w_train.shape[1]
        if oof_w_pred is None:
            oof_w_pred = np.full((n_sites, n_factors), np.nan, dtype=np.float64)
            w_columns = list(w_train_df.columns)

        gz_np = pd.read_csv(
            os.path.join(fold_dir, "gamma_zero.csv"), index_col=0
        ).iloc[:, 0].to_numpy(dtype=np.float64)
        z_np = pd.read_csv(
            os.path.join(fold_dir, "z_j.csv"), index_col=0
        ).to_numpy(dtype=np.float64)
        p_pool_test = pd.read_csv(
            os.path.join(fold_dir, "p_pool_test.csv"), index_col=0
        ).to_numpy(dtype=np.float64)
        train_pred = pd.read_csv(
            os.path.join(fold_dir, "train_pred.csv"), index_col=0
        ).to_numpy(dtype=np.float64)

        train_thresholds = calibrate_max_tss_thresholds(y_pa_np[train_mask], train_pred)
        rf_params = {
            "n_estimators": 200,
            "n_jobs": -1,
            "random_state": seed + k,
            **(rf_kwargs or {}),
        }
        rf = RandomForestRegressor(**rf_params)
        rf.fit(ae_arr[train_mask], w_train if n_factors > 1 else w_train.ravel())
        w_test_pred = np.asarray(rf.predict(ae_arr[test_mask]), dtype=np.float64)
        if w_test_pred.ndim == 1:
            w_test_pred = w_test_pred[:, None]
        oof_w_pred[test_mask] = w_test_pred

        test_pred = _reconstruct_realised_from_w(p_pool_test, w_test_pred, gz_np, z_np)
        oof_preds[test_mask] = test_pred

        fold_eval = evaluate_site_predictions(
            y_pa_np[test_mask],
            test_pred,
            thresholds=train_thresholds,
            species_names=species_names,
            n_calibration_bins=n_calibration_bins,
        )
        fold_summary = {
            "fold": k,
            "n_train": int(np.sum(train_mask)),
            "n_test": int(np.sum(test_mask)),
        }
        fold_summary.update(fold_eval["summary"])
        fold_rows.append(fold_summary)

    oof_eval = evaluate_site_predictions(
        y_pa_np, oof_preds, species_names=species_names, n_calibration_bins=n_calibration_bins
    )
    fold_summaries_df = pd.DataFrame(fold_rows)
    return {
        "fold_summaries": fold_summaries_df,
        "per_species_oof": oof_eval["per_species"],
        "calibration": oof_eval["calibration"],
        "oof_predictions": pd.DataFrame(oof_preds, index=site_index, columns=species_names),
        "oof_w_pred": pd.DataFrame(oof_w_pred, index=site_index, columns=w_columns),
        "fold_ids": fold_ids,
    }
