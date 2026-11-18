import warnings
import numpy as np
import pandas as pd
import torch
from bid3m.core.spatial import build_hsgp_basis


def infer_y_type(y):
    """
    Infer species response matrix type ('presence_absence' vs 'count').
    """
    if y is None:
        return "presence_absence"

    if isinstance(y, torch.Tensor):
        values = y.detach().cpu().numpy()
    elif hasattr(y, "to_numpy"):
        values = y.to_numpy()
    else:
        values = np.asarray(y)

    try:
        if pd.isna(values).any():
            raise ValueError("y contains missing values.")

        if np.isin(values, [0, 1]).all():
            return "presence_absence"
        elif (values >= 0).all():
            return "count"
        else:
            raise ValueError("y must contain either binary or count data.")
    except TypeError:
        raise ValueError("y must contain numeric (binary or count) data.")


def transform_env_features(df, preprocessing_state):
    """
    Transform environmental covariates using fitted standardisation and one-hot encoding state.
    """
    if df is None:
        return None
    if not isinstance(df, pd.DataFrame):
        return np.asarray(df)

    cont_cols = preprocessing_state.get("cont_cols", [])
    mean_cont = preprocessing_state.get("mean_cont", None)
    std_cont = preprocessing_state.get("std_cont", None)
    all_cat_cols = preprocessing_state.get("all_cat_cols", [])
    dummy_columns = preprocessing_state.get("dummy_columns", [])

    df_temp = df.copy()
    if len(cont_cols) > 0 and mean_cont is not None and std_cont is not None:
        valid_cont = [c for c in cont_cols if c in df_temp.columns]
        df_cont_std = (
            df_temp[valid_cont] - mean_cont[valid_cont]
        ) / std_cont[valid_cont]
    else:
        df_cont_std = pd.DataFrame(index=df_temp.index)

    if len(all_cat_cols) > 0:
        for col in all_cat_cols:
            if col in df_temp.columns:
                df_temp[col] = df_temp[col].astype("category")
        dummies = pd.get_dummies(
            df_temp[all_cat_cols],
            prefix=all_cat_cols,
            prefix_sep="_",
            drop_first=False,
            dtype=float,
        )
        if dummy_columns:
            dummies = dummies.reindex(columns=dummy_columns, fill_value=0.0)
        return pd.concat([df_cont_std, dummies], axis=1).to_numpy()

    if len(cont_cols) > 0 and mean_cont is not None:
        return df_cont_std.to_numpy()
    return df_temp.to_numpy()


def prepare_data(
    x_pa=None,
    y_pa=None,
    coords_pa=None,
    categorical_cols=None,
    cuda=False,
    x_po=None,
    y_po=None,
    bias_po=None,
    bg_po=None,
    x=None,
    y=None,
    po_weights=None,
    x_bias=None,
    strict_po_species=True,
):
    """
    Preprocess environmental predictors and species response matrices for PA and PO data.
    """
    x_pa = x if x_pa is None else x_pa
    y_pa = y if y_pa is None else y_pa
    bias_po = x_bias if bias_po is None else bias_po

    # Validate row dimensions and check for size mismatches
    if x_pa is not None and y_pa is not None:
        if len(x_pa) != len(y_pa):
            raise ValueError(
                f"Size mismatch in PA survey data: x_pa has {len(x_pa)} rows, but y_pa has {len(y_pa)} rows. "
                f"They must have the exact same number of rows (survey sites)."
            )

    if coords_pa is not None:
        n_coords = len(coords_pa)
        n_y_pa = len(y_pa) if y_pa is not None else None
        n_x_pa = len(x_pa) if x_pa is not None else None
        if (n_y_pa is not None and n_coords != n_y_pa) or (
            n_x_pa is not None and n_coords != n_x_pa
        ):
            raise ValueError(
                f"Size mismatch in presence-absence (PA) spatial data: y_pa has {n_y_pa if n_y_pa is not None else 'N/A'} rows, "
                f"x_pa has {n_x_pa if n_x_pa is not None else 'N/A'} rows, and coords_pa has {n_coords} rows. "
                f"All provided tables must have the exact same number of rows (survey sites)."
            )

        if isinstance(coords_pa, pd.DataFrame):
            cols_lower = [str(c).strip().lower() for c in coords_pa.columns]
            valid_pairs = [
                ("x", "y"),
                ("lon", "lat"),
                ("long", "lat"),
                ("longitude", "latitude"),
            ]
            has_valid_pair = any(
                p1 in cols_lower and p2 in cols_lower for p1, p2 in valid_pairs
            )
            if len(coords_pa.columns) != 2 or not has_valid_pair:
                raise ValueError(
                    f"Spatial data format is not correct. Invalid column headers in coords_pa. "
                    f"Spatial coordinates must have exactly 2 columns with headers ('x', 'y'), ('lon', 'lat'), or ('long', 'lat'). "
                    f"Found: {list(coords_pa.columns)}."
                )
        elif isinstance(coords_pa, (np.ndarray, torch.Tensor)):
            if coords_pa.ndim != 2 or coords_pa.shape[1] != 2:
                raise ValueError(
                    f"Spatial data format is not correct. Invalid shape for coords_pa: "
                    f"expected 2 columns for (x, y) coordinates, but found shape {coords_pa.shape}."
                )

    po_tables = {}
    if y_po is not None:
        po_tables["y_po"] = len(y_po)
    if x_po is not None:
        po_tables["x_po"] = len(x_po)
    if bias_po is not None:
        po_tables["bias_po"] = len(bias_po)
    if bg_po is not None:
        po_tables["bg_po"] = len(bg_po)

    obs_tables = {k: v for k, v in po_tables.items() if k != "bg_po"}
    if obs_tables and len(set(obs_tables.values())) > 1:
        details = ", ".join(
            [f"{name}: {count} rows" for name, count in po_tables.items()]
        )
        raise ValueError(
            f"Size mismatch in presence-only (PO) data: {details}. "
            f"y_po, x_po, and bias_po must have the exact same number of rows."
        )

    # 1. Clean and drop any non-finite / NA rows across PA survey tables simultaneously
    if x_pa is not None or y_pa is not None or coords_pa is not None:
        n_pa_rows = (
            len(x_pa)
            if x_pa is not None
            else (len(y_pa) if y_pa is not None else len(coords_pa))
        )
        pa_valid = np.ones(n_pa_rows, dtype=bool)
        na_sources_pa = []

        if x_pa is not None:
            if isinstance(x_pa, pd.DataFrame):
                x_pa_has_na = ~x_pa.notna().all(axis=1).to_numpy()
                x_pa_num = x_pa.select_dtypes(include=[np.number]).to_numpy()
                if x_pa_num.size > 0:
                    x_pa_has_na = x_pa_has_na | (~np.isfinite(x_pa_num).all(axis=1))
            else:
                x_pa_arr = np.asarray(x_pa)
                x_pa_has_na = ~np.isfinite(x_pa_arr).all(axis=1)

            if x_pa_has_na.any():
                na_sources_pa.append("x_pa (environmental predictors)")
                pa_valid = pa_valid & (~x_pa_has_na)

        if y_pa is not None:
            if isinstance(y_pa, (pd.DataFrame, pd.Series)):
                y_pa_has_na = (
                    (~y_pa.notna().all(axis=1).to_numpy())
                    if isinstance(y_pa, pd.DataFrame)
                    else (~y_pa.notna().to_numpy())
                )
                y_pa_num = y_pa.to_numpy()
                if y_pa_num.size > 0:
                    y_pa_has_na = y_pa_has_na | (
                        ~np.isfinite(y_pa_num).reshape(n_pa_rows, -1).all(axis=1)
                    )
            else:
                y_pa_arr = np.asarray(y_pa)
                y_pa_has_na = ~np.isfinite(y_pa_arr).reshape(n_pa_rows, -1).all(axis=1)

            if y_pa_has_na.any():
                na_sources_pa.append("y_pa (species matrix)")
                pa_valid = pa_valid & (~y_pa_has_na)

        if coords_pa is not None:
            if isinstance(coords_pa, pd.DataFrame):
                coords_has_na = ~coords_pa.notna().all(axis=1).to_numpy()
                coords_num = coords_pa.select_dtypes(include=[np.number]).to_numpy()
                if coords_num.size > 0:
                    coords_has_na = coords_has_na | (
                        ~np.isfinite(coords_num).all(axis=1)
                    )
            else:
                coords_arr = np.asarray(coords_pa)
                coords_has_na = ~np.isfinite(coords_arr).all(axis=1)

            if coords_has_na.any():
                na_sources_pa.append("coords_pa (spatial coordinates)")
                pa_valid = pa_valid & (~coords_has_na)

        n_pa_dropped = int((~pa_valid).sum())
        if n_pa_dropped > 0:
            warnings.warn(
                f"Found {n_pa_dropped} survey site(s) with missing (NA/NaN/Inf) values in {', '.join(na_sources_pa)}. "
                f"These sites are being ignored and removed from the PA analysis.",
                UserWarning,
                stacklevel=2,
            )
            if x_pa is not None:
                x_pa = (
                    x_pa.iloc[pa_valid].reset_index(drop=True)
                    if hasattr(x_pa, "iloc")
                    else x_pa[pa_valid]
                )
            if y_pa is not None:
                y_pa = (
                    y_pa.iloc[pa_valid].reset_index(drop=True)
                    if hasattr(y_pa, "iloc")
                    else y_pa[pa_valid]
                )
            if coords_pa is not None:
                coords_pa = (
                    coords_pa.iloc[pa_valid].reset_index(drop=True)
                    if hasattr(coords_pa, "iloc")
                    else coords_pa[pa_valid]
                )

    # 2. Clean and drop any non-finite / NA rows across PO observation tables simultaneously
    if y_po is not None or x_po is not None or bias_po is not None:
        n_po_rows = (
            len(y_po)
            if y_po is not None
            else (len(x_po) if x_po is not None else len(bias_po))
        )
        po_valid = np.ones(n_po_rows, dtype=bool)
        na_sources_po = []

        if y_po is not None:
            if isinstance(y_po, pd.DataFrame):
                sp_col = (
                    y_po["species"]
                    if "species" in y_po.columns
                    else y_po.iloc[:, 0]
                )
                y_po_has_na = ~sp_col.notna().to_numpy()
            elif isinstance(y_po, pd.Series):
                y_po_has_na = ~y_po.notna().to_numpy()
            else:
                y_po_has_na = pd.Series(y_po).isna().to_numpy()

            if y_po_has_na.any():
                na_sources_po.append("y_po (species column)")
                po_valid = po_valid & (~y_po_has_na)

        if x_po is not None:
            if isinstance(x_po, pd.DataFrame):
                x_po_has_na = ~x_po.notna().all(axis=1).to_numpy()
                po_num = x_po.select_dtypes(include=[np.number]).to_numpy()
                if po_num.size > 0:
                    x_po_has_na = x_po_has_na | (~np.isfinite(po_num).all(axis=1))
            else:
                x_arr = np.asarray(x_po)
                x_po_has_na = ~np.isfinite(x_arr).all(axis=1)

            if x_po_has_na.any():
                na_sources_po.append("x_po (environmental predictors)")
                po_valid = po_valid & (~x_po_has_na)

        if bias_po is not None:
            if isinstance(bias_po, (pd.DataFrame, pd.Series)):
                b_has_na = (
                    ~bias_po.notna().to_numpy().reshape(n_po_rows, -1).all(axis=1)
                )
                b_num = bias_po.to_numpy()
                b_has_na = b_has_na | (
                    ~np.isfinite(b_num).reshape(n_po_rows, -1).all(axis=1)
                )
            else:
                b_arr = np.asarray(bias_po)
                b_has_na = ~np.isfinite(b_arr).reshape(n_po_rows, -1).all(axis=1)

            if b_has_na.any():
                na_sources_po.append("bias_po (sampling bias)")
                po_valid = po_valid & (~b_has_na)

        n_dropped = int((~po_valid).sum())
        if n_dropped > 0:
            warnings.warn(
                f"Found {n_dropped} occurrence record(s) with missing (NA/NaN/Inf) values in {', '.join(na_sources_po)}. "
                f"These records are being ignored and removed from the PO analysis.",
                UserWarning,
                stacklevel=2,
            )
            if y_po is not None:
                y_po = (
                    y_po.iloc[po_valid].reset_index(drop=True)
                    if hasattr(y_po, "iloc")
                    else y_po[po_valid]
                )
            if x_po is not None:
                x_po = (
                    x_po.iloc[po_valid].reset_index(drop=True)
                    if hasattr(x_po, "iloc")
                    else x_po[po_valid]
                )
            if bias_po is not None:
                bias_po = (
                    bias_po.iloc[po_valid].reset_index(drop=True)
                    if hasattr(bias_po, "iloc")
                    else bias_po[po_valid]
                )

    # 3. Clean and drop any non-finite / NA rows in PO background table
    if bg_po is not None:
        if isinstance(bg_po, pd.DataFrame):
            bg_valid = bg_po.notna().all(axis=1).to_numpy()
            bg_num = bg_po.select_dtypes(include=[np.number]).to_numpy()
            if bg_num.size > 0:
                bg_valid = bg_valid & np.isfinite(bg_num).all(axis=1)
            n_bg_dropped = int((~bg_valid).sum())
            if n_bg_dropped > 0:
                warnings.warn(
                    f"Found {n_bg_dropped} background point(s) with missing (NA/NaN/Inf) values in bg_po. "
                    f"These points are being ignored and removed from the PO background analysis.",
                    UserWarning,
                    stacklevel=2,
                )
                bg_po = bg_po.iloc[bg_valid].reset_index(drop=True)
        else:
            bg_arr = np.asarray(bg_po)
            bg_valid = np.isfinite(bg_arr).all(axis=1)
            n_bg_dropped = int((~bg_valid).sum())
            if n_bg_dropped > 0:
                warnings.warn(
                    f"Found {n_bg_dropped} background point(s) with missing (NA/NaN/Inf) values in bg_po. "
                    f"These points are being ignored and removed from the PO background analysis.",
                    UserWarning,
                    stacklevel=2,
                )
                bg_po = bg_po[bg_valid]

    res = {}
    device = torch.device("cuda" if cuda and torch.cuda.is_available() else "cpu")

    # Determine species columns & site index
    y_columns = None
    site_index = None

    if y_pa is not None:
        if isinstance(y_pa, pd.DataFrame):
            y_columns = list(y_pa.columns)
            site_index = y_pa.index
        elif hasattr(y_pa, "columns"):
            y_columns = list(y_pa.columns)
    elif y_po is not None:
        if isinstance(y_po, pd.DataFrame):
            if "species" in y_po.columns:
                y_columns = sorted(list(y_po["species"].unique()))
            else:
                y_columns = list(y_po.columns)
        elif isinstance(y_po, pd.Series):
            y_columns = sorted(list(y_po.unique()))

    # Find categorical columns across all environmental tables
    if categorical_cols is None:
        categorical_cols = []
    else:
        categorical_cols = list(categorical_cols)

    env_ref = bg_po if bg_po is not None else (x_pa if x_pa is not None else x_po)
    if categorical_cols and env_ref is not None and isinstance(env_ref, pd.DataFrame):
        missing_cols = [col for col in categorical_cols if col not in env_ref.columns]
        if missing_cols:
            raise ValueError(
                f"The following specified categorical columns are not in x: {missing_cols}"
            )

    all_cat_cols = list(categorical_cols)

    if env_ref is not None and isinstance(env_ref, pd.DataFrame):
        for col in env_ref.columns:
            if col not in all_cat_cols:
                if isinstance(
                    env_ref[col].dtype, pd.CategoricalDtype
                ) or env_ref[col].dtype in [
                    "object",
                    "bool",
                    "string",
                ]:
                    all_cat_cols.append(col)

    # Standardisation references from environmental space (bg_po or x_pa or x_po)
    cont_cols = []
    mean_cont = None
    std_cont = None
    dummy_columns = []

    if env_ref is not None and isinstance(env_ref, pd.DataFrame):
        cont_cols = [col for col in env_ref.columns if col not in all_cat_cols]
        if len(cont_cols) > 0:
            mean_cont = env_ref[cont_cols].mean()
            std_cont = env_ref[cont_cols].std().replace(0, 1.0)

        if len(all_cat_cols) > 0:
            ref_temp = env_ref.copy()
            for col in all_cat_cols:
                if col in ref_temp.columns:
                    ref_temp[col] = ref_temp[col].astype("category")
            ref_dummies = pd.get_dummies(
                ref_temp[all_cat_cols],
                prefix=all_cat_cols,
                prefix_sep="_",
                drop_first=False,
                dtype=float,
            )
            dummy_columns = list(ref_dummies.columns)

    preprocessing_state = {
        "cont_cols": cont_cols,
        "mean_cont": mean_cont,
        "std_cont": std_cont,
        "all_cat_cols": all_cat_cols,
        "dummy_columns": dummy_columns,
    }
    res["preprocessing_state"] = preprocessing_state

    # 1. Process PA Environmental Predictors (x_pa)
    if x_pa is not None:
        x_pa_mat = transform_env_features(x_pa, preprocessing_state)
        res["x_pa"] = torch.tensor(x_pa_mat, dtype=torch.float32, device=device)
        res["x_columns"] = getattr(x_pa, "columns", None)
    else:
        res["x_pa"] = None
        res["x_columns"] = None

    # 2. Process PA Species Response (y_pa)
    if y_pa is not None:
        if isinstance(y_pa, pd.DataFrame):
            y_mat = y_pa.to_numpy()
        else:
            y_mat = np.asarray(y_pa)
        res["y_pa"] = torch.tensor(y_mat, dtype=torch.float32, device=device)
    else:
        res["y_pa"] = None

    res["y_columns"] = y_columns
    site_idx = getattr(y_pa, "index", None)
    res["site_index"] = (
        site_idx if site_idx is not None else getattr(x_pa, "index", None)
    )

    # 3. Process PO Environmental Predictors at Observations (x_po)
    if x_po is not None:
        x_po_mat = transform_env_features(x_po, preprocessing_state)
        res["x_po"] = torch.tensor(x_po_mat, dtype=torch.float32, device=device)
        res["x_po_index"] = getattr(x_po, "index", None)
    else:
        res["x_po"] = None
        res["x_po_index"] = None

    # 4. Process PO Background / Quadrature Points (bg_po)
    if bg_po is not None:
        bg_mat = transform_env_features(bg_po, preprocessing_state)
        res["x_bg"] = torch.tensor(bg_mat, dtype=torch.float32, device=device)
        res["bg_index"] = getattr(bg_po, "index", None)
    else:
        res["x_bg"] = None
        res["bg_index"] = None

    # 5. Process PO Observations Table (y_po)
    po_coords = None
    if y_po is not None:
        if isinstance(y_po, pd.DataFrame):
            if "species" in y_po.columns:
                sp_series = y_po["species"]
            else:
                sp_series = y_po.iloc[:, 0]

            if "x" in y_po.columns and "y" in y_po.columns:
                po_coords = y_po[["x", "y"]]
        elif isinstance(y_po, pd.Series):
            sp_series = y_po
        else:
            sp_series = pd.Series(y_po)

        if sp_series.isna().any():
            nan_count = int(sp_series.isna().sum())
            raise ValueError(
                f"Found {nan_count} missing (NaN) values in y_po species column. "
                f"All rows in y_po must contain valid species names."
            )

        if y_pa is not None and y_columns is not None:
            po_unique_species = set(sp_series.unique())
            pa_species_set = set(y_columns)

            missing_in_pa = po_unique_species - pa_species_set
            missing_in_po = pa_species_set - po_unique_species if strict_po_species else set()

            if missing_in_pa or missing_in_po:
                details = []
                if missing_in_pa:
                    details.append(
                        f"Present in y_po but missing in y_pa: {sorted(list(missing_in_pa))[:5]}"
                    )
                if missing_in_po:
                    details.append(
                        f"Present in y_pa but missing in y_po: {sorted(list(missing_in_po))[:5]}"
                    )
                raise ValueError(
                    f"Species mismatch between y_pa and y_po! The species in y_pa column names must be exactly the same as the unique species in y_po['species']. "
                    + "; ".join(details)
                )

        sp_map = {sp: i for i, sp in enumerate(y_columns)}
        sp_indices = [sp_map[sp] for sp in sp_series if sp in sp_map]
        if len(sp_indices) != len(y_po):
            raise ValueError(
                f"Size mismatch in y_po: y_po has {len(y_po)} rows, but only {len(sp_indices)} valid species records could be mapped to y_pa."
            )
        res["species_idx"] = torch.tensor(sp_indices, dtype=torch.long, device=device)
        res["po_coords"] = po_coords
        y_po_idx = getattr(y_po, "index", None)
        res["po_obs_index"] = (
            y_po_idx if y_po_idx is not None else getattr(x_po, "index", None)
        )
    else:
        res["species_idx"] = None
        res["po_coords"] = None
        res["po_obs_index"] = None

    # 6. Process PO Sampling Bias Covariate (bias_po)
    if bias_po is not None:
        if isinstance(bias_po, (pd.DataFrame, pd.Series)):
            bias_arr = bias_po.to_numpy().squeeze()
            res["bias_columns"] = getattr(bias_po, "columns", ["V"])
        else:
            bias_arr = np.asarray(bias_po).squeeze()
            res["bias_columns"] = ["V"]
        res["bias_po"] = torch.tensor(bias_arr, dtype=torch.float32, device=device)
    else:
        res["bias_po"] = None
        res["bias_columns"] = None

    # 7. Process PA Spatial Basis (coords_pa)
    if coords_pa is not None:
        Phi_pa, basis_info = build_hsgp_basis(coords_pa, device=device)
        res["Phi_pa"] = Phi_pa
        res["coords_pa"] = coords_pa
        res["hsgp_basis_info"] = basis_info
    else:
        res["Phi_pa"] = None
        res["coords_pa"] = None
        res["hsgp_basis_info"] = None

    res["x"] = res["x_pa"]
    res["y"] = res["y_pa"]

    return res
