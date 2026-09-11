import glob
import os
import numpy as np
import pandas as pd
from bid3m.core.processes import pi_zero


def compute_pi_zero_from_rasters(
    w_tif_paths,
    gamma_zero_csv,
    z_j_csv,
    out_dir,
    prefix="",
    mean_out_dir=None,
    nodata=-9999.0,
    dtype="float32",
    silent=False,
    **rasterio_kwargs,
):
    """
    Compute pi_zero disruption maps directly from W factor GeoTIFF rasters
    and exported parameter CSV files (gamma_zero and z_j).
    """
    try:
        import rasterio
    except ImportError:
        raise ImportError(
            "rasterio is required to read/write GeoTIFF rasters. "
            "Please install it via 'pip install rasterio'."
        )

    # 1. Load gamma_zero
    if isinstance(gamma_zero_csv, (pd.Series, pd.DataFrame)):
        gz = gamma_zero_csv
    else:
        gz_df = pd.read_csv(gamma_zero_csv, index_col=0)
        gz = gz_df.squeeze()

    if isinstance(gz, pd.DataFrame):
        gz = gz.iloc[:, 0]

    # 2. Load z_j
    if isinstance(z_j_csv, pd.DataFrame):
        z_df = z_j_csv
    else:
        z_df = pd.read_csv(z_j_csv, index_col=0)

    species_names = list(gz.index)
    n_species = len(species_names)

    z_df = z_df.loc[species_names]
    z_mat = z_df.to_numpy()
    gz_vec = gz.to_numpy()
    num_factors = z_mat.shape[1]

    # 3. Read W factor rasters
    if isinstance(w_tif_paths, (str, os.PathLike)):
        w_tif_paths = [w_tif_paths]
    else:
        w_tif_paths = list(w_tif_paths)

    w_rasters = []
    height = None
    width = None
    crs = None
    transform = None
    input_nodata = None

    if len(w_tif_paths) == 1 and num_factors > 1:
        with rasterio.open(w_tif_paths[0]) as src:
            if src.count != num_factors:
                raise ValueError(
                    f"Single input raster '{w_tif_paths[0]}' has {src.count} bands, "
                    f"but z_j requires {num_factors} factors."
                )
            height, width = src.height, src.width
            crs, transform = src.crs, src.transform
            input_nodata = src.nodata
            for b in range(1, num_factors + 1):
                w_rasters.append(src.read(b).astype(np.float64))
    else:
        if len(w_tif_paths) != num_factors:
            raise ValueError(
                f"Number of W factor rasters provided ({len(w_tif_paths)}) "
                f"does not match number of factor columns in z_j ({num_factors})."
            )
        for path in w_tif_paths:
            with rasterio.open(path) as src:
                if height is None:
                    height, width = src.height, src.width
                    crs, transform = src.crs, src.transform
                    input_nodata = src.nodata
                else:
                    if (src.height, src.width) != (height, width):
                        raise ValueError(
                            f"Raster '{path}' dimensions ({src.height}, {src.width}) "
                            f"do not match first raster dimensions ({height}, {width})."
                        )
                w_rasters.append(src.read(1).astype(np.float64))

    w_stack = np.stack(w_rasters, axis=0)

    nodata_mask = np.zeros((height, width), dtype=bool)
    if input_nodata is not None and not np.isnan(input_nodata):
        for w_arr in w_rasters:
            nodata_mask |= w_arr == input_nodata
    for w_arr in w_rasters:
        nodata_mask |= np.isnan(w_arr)

    abs_out_dir = os.path.abspath(out_dir)
    os.makedirs(abs_out_dir, exist_ok=True)
    out_nodata = (
        nodata
        if nodata is not None
        else (input_nodata if input_nodata is not None else -9999.0)
    )

    out_files = {}
    pi_zero_sum = np.zeros((height, width), dtype=np.float64)

    for j, sp_name in enumerate(species_names):
        if not silent:
            print(f"Predicting {sp_name} ({j + 1}/{n_species})...")
        gz_j = gz_vec[j]
        z_j = z_mat[j]

        logit = np.full((height, width), gz_j, dtype=np.float64)
        for k in range(num_factors):
            logit += w_stack[k] * z_j[k]

        pi_zero_mat_raw = 1.0 / (1.0 + np.exp(-np.clip(logit, -50.0, 50.0)))
        pi_zero_sum += pi_zero_mat_raw

        pi_zero_mat = pi_zero_mat_raw.copy()
        pi_zero_mat[nodata_mask] = out_nodata

        sanitized_name = (
            str(sp_name).replace("/", "_").replace("\\", "_").replace(":", "_")
        )
        sp_filename = (
            f"{prefix}{sanitized_name}.tif" if prefix else f"{sanitized_name}.tif"
        )
        sp_filepath = os.path.join(abs_out_dir, sp_filename)

        with rasterio.open(
            sp_filepath,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype=dtype,
            crs=crs,
            transform=transform,
            nodata=out_nodata,
            **rasterio_kwargs,
        ) as dst:
            dst.write(pi_zero_mat.astype(dtype), 1)
            dst.set_band_description(1, f"pi_zero_{sp_name}")

        out_files[str(sp_name)] = os.path.abspath(sp_filepath)

    mean_mat = pi_zero_sum / float(n_species)
    mean_mat[nodata_mask] = out_nodata

    if mean_out_dir is not None:
        target_mean_dir = os.path.abspath(mean_out_dir)
    else:
        target_mean_dir = os.path.join(abs_out_dir, "mean")

    os.makedirs(target_mean_dir, exist_ok=True)
    mean_filename = f"{prefix}mean_pi_zero.tif" if prefix else "mean_pi_zero.tif"
    mean_filepath = os.path.join(target_mean_dir, mean_filename)

    with rasterio.open(
        mean_filepath,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=out_nodata,
        **rasterio_kwargs,
    ) as dst:
        dst.write(mean_mat.astype(dtype), 1)
        dst.set_band_description(1, "mean_pi_zero")

    out_files["mean_pi_zero"] = os.path.abspath(mean_filepath)
    return out_files


def compute_pi_zero_from_csv(
    gamma_zero_csv,
    z_j_csv,
    w_i_csv,
    out_csv=None,
    out_dir=None,
    mean_out_dir=None,
    silent=False,
    **to_csv_kwargs,
):
    """
    Recreate / compute interpolated pi_zero disruption matrix directly from parameter CSV files
    or delegation to compute_pi_zero_from_rasters if raster files are supplied.
    """
    if isinstance(w_i_csv, (list, tuple)):
        output_directory = out_dir or (os.path.dirname(out_csv) if out_csv else ".")
        return compute_pi_zero_from_rasters(
            w_tif_paths=w_i_csv,
            gamma_zero_csv=gamma_zero_csv,
            z_j_csv=z_j_csv,
            out_dir=output_directory,
            mean_out_dir=mean_out_dir,
            silent=silent,
        )

    if isinstance(gamma_zero_csv, (pd.Series, pd.DataFrame)):
        gz = gamma_zero_csv
    else:
        gz_df = pd.read_csv(gamma_zero_csv, index_col=0)
        gz = gz_df.squeeze()

    if isinstance(z_j_csv, pd.DataFrame):
        z_df = z_j_csv
    else:
        z_df = pd.read_csv(z_j_csv, index_col=0)

    if isinstance(w_i_csv, pd.DataFrame):
        w_df = w_i_csv
    else:
        w_df = pd.read_csv(w_i_csv, index_col=0)

    if isinstance(gz, pd.DataFrame):
        gz = gz.iloc[:, 0]

    res_df = pi_zero(gamma_zero=gz, W=w_df, Z=z_df)

    if out_csv is not None:
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
        res_df.to_csv(out_csv, **to_csv_kwargs)

    return res_df


def compute_p_pool_from_rasters(
    x_tif_paths,
    csv_dir=None,
    out_dir=".",
    alpha_csv=None,
    beta_csv=None,
    mu_csv=None,
    tau_csv=None,
    w1_csv=None,
    b1_csv=None,
    w2_csv=None,
    b2_csv=None,
    model_type="auto",
    y_type="presence_absence",
    prefix="",
    nodata=-9999.0,
    dtype="float32",
    silent=False,
    species=None,
    block_size=1024,
    rescale=None,
    **rasterio_kwargs,
):
    """
    Compute fundamental abiotic suitability maps (P_pool) directly from environmental
    predictor GeoTIFF rasters and parameter CSV files or DataFrames using memory-efficient
    windowed block streaming.
    """
    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError:
        raise ImportError(
            "rasterio is required to read/write GeoTIFF rasters. "
            "Please install it via 'pip install rasterio'."
        )

    csv_map = {}

    if isinstance(csv_dir, dict):
        csv_map.update(csv_dir)
    elif isinstance(csv_dir, (str, os.PathLike)) and os.path.isdir(csv_dir):
        for param in ["alpha", "mu", "tau", "beta", "gamma", "w1", "b1", "w2", "b2"]:
            matches = glob.glob(os.path.join(csv_dir, f"*{param}.csv"))
            if matches:
                csv_map[param] = matches[0]

    if alpha_csv is not None:
        csv_map["alpha"] = alpha_csv
    if beta_csv is not None:
        csv_map["beta"] = beta_csv
    if mu_csv is not None:
        csv_map["mu"] = mu_csv
    if tau_csv is not None:
        csv_map["tau"] = tau_csv
    if w1_csv is not None:
        csv_map["w1"] = w1_csv
    if b1_csv is not None:
        csv_map["b1"] = b1_csv
    if w2_csv is not None:
        csv_map["w2"] = w2_csv
    if b2_csv is not None:
        csv_map["b2"] = b2_csv

    if model_type in (None, "auto"):
        if "mu" in csv_map and ("tau" in csv_map or "gamma" in csv_map):
            model_type = "gaussian"
        elif "beta" in csv_map:
            model_type = "linear"
        elif "w1" in csv_map and "w2" in csv_map:
            model_type = "bnn"
        else:
            raise ValueError(
                f"Could not auto-detect model_type from parameter CSVs. Found keys: {list(csv_map.keys())}. "
                "Please specify model_type='gaussian', 'linear', or 'bnn'."
            )

    model_type = str(model_type).lower()
    if model_type not in ("gaussian", "linear", "bnn"):
        raise ValueError(
            f"Invalid model_type '{model_type}'. Expected 'gaussian', 'linear', or 'bnn'."
        )

    def load_param(param_key, is_series=False):
        val = csv_map.get(param_key)
        if val is None:
            raise ValueError(
                f"Missing required parameter CSV for '{param_key}' in model_type '{model_type}'."
            )
        if isinstance(val, (pd.Series, pd.DataFrame)):
            res = val
        elif isinstance(val, np.ndarray):
            res = pd.Series(val) if is_series else pd.DataFrame(val)
        else:
            df = pd.read_csv(val, index_col=0)
            res = df.squeeze() if is_series else df
        if is_series and isinstance(res, pd.DataFrame):
            res = res.iloc[:, 0]
        return res

    if model_type == "gaussian":
        alpha_obj = load_param("alpha", is_series=True)
        mu_df = load_param("mu", is_series=False)
        tau_key = "tau" if "tau" in csv_map else "gamma"
        tau_df = load_param(tau_key, is_series=False)

        species_names = list(alpha_obj.index)
        mu_df = mu_df.loc[:, species_names]
        tau_df = tau_df.loc[:, species_names]
        x_env_names = list(mu_df.index)

        alpha_vec = alpha_obj.to_numpy().astype(np.float32)
        mu_mat = mu_df.to_numpy().astype(np.float32)
        tau_mat = tau_df.to_numpy().astype(np.float32)

    elif model_type == "linear":
        alpha_obj = load_param("alpha", is_series=True)
        beta_df = load_param("beta", is_series=False)

        species_names = list(alpha_obj.index)
        beta_df = beta_df.loc[:, species_names]
        x_env_names = list(beta_df.index)

        alpha_vec = alpha_obj.to_numpy().astype(np.float32)
        beta_mat = beta_df.to_numpy().astype(np.float32)

    elif model_type == "bnn":
        w1_df = load_param("w1", is_series=False)
        b1_obj = load_param("b1", is_series=True)
        w2_df = load_param("w2", is_series=False)
        b2_obj = load_param("b2", is_series=True)

        species_names = list(b2_obj.index)
        x_env_names = list(w1_df.index)

        w1_mat = w1_df.to_numpy().astype(np.float32)
        b1_vec = b1_obj.to_numpy().astype(np.float32)
        w2_mat = w2_df.to_numpy().astype(np.float32)
        b2_vec = b2_obj.to_numpy().astype(np.float32)

    n_env = len(x_env_names)

    # Filter target species
    target_species = species_names
    if species is not None:
        if isinstance(species, (str, int)):
            target_species = [species]
        else:
            target_species = list(species)
        for sp in target_species:
            if sp not in species_names:
                raise ValueError(
                    f"Requested species '{sp}' is not in model species: {species_names}"
                )

    species_indices = {sp: species_names.index(sp) for sp in target_species}

    if isinstance(x_tif_paths, (str, os.PathLike)):
        x_tif_paths = [x_tif_paths]
    else:
        x_tif_paths = list(x_tif_paths)

    src_list = []
    is_multiband = False
    try:
        if len(x_tif_paths) == 1 and n_env > 1:
            src = rasterio.open(x_tif_paths[0])
            src_list.append(src)
            is_multiband = True
            if src.count != n_env:
                raise ValueError(
                    f"Single input raster '{x_tif_paths[0]}' has {src.count} bands, "
                    f"but model requires {n_env} environmental predictors ({x_env_names})."
                )
            height, width = src.height, src.width
            crs, transform = src.crs, src.transform
            input_nodata = src.nodata
        else:
            if len(x_tif_paths) != n_env:
                raise ValueError(
                    f"Number of input rasters ({len(x_tif_paths)}) does not match "
                    f"number of environmental predictors ({n_env}): {x_env_names}."
                )
            height = None
            width = None
            crs = None
            transform = None
            input_nodata = None
            for path in x_tif_paths:
                src = rasterio.open(path)
                src_list.append(src)
                if height is None:
                    height, width = src.height, src.width
                    crs, transform = src.crs, src.transform
                    input_nodata = src.nodata
                else:
                    if (src.height, src.width) != (height, width):
                        raise ValueError(
                            f"Raster '{path}' dimensions ({src.height}, {src.width}) "
                            f"do not match first raster dimensions ({height}, {width})."
                        )

        abs_out_dir = os.path.abspath(out_dir)
        os.makedirs(abs_out_dir, exist_ok=True)
        out_nodata = (
            nodata
            if nodata is not None
            else (input_nodata if input_nodata is not None else -9999.0)
        )

        block_size = int(block_size) if block_size is not None else 1024
        block_size = max(1, min(block_size, height))
        num_blocks = (height + block_size - 1) // block_size

        out_files = {}
        for s_idx, sp_name in enumerate(target_species):
            if not silent:
                print(
                    f"Predicting {sp_name} ({s_idx + 1}/{len(target_species)})...",
                    flush=True,
                )

            j = species_indices[sp_name]
            sanitized_name = (
                str(sp_name).replace("/", "_").replace("\\", "_").replace(":", "_")
            )
            sp_filename = (
                f"{prefix}{sanitized_name}.tif" if prefix else f"{sanitized_name}.tif"
            )
            sp_filepath = os.path.join(abs_out_dir, sp_filename)

            if model_type == "linear":
                alpha_j = alpha_vec[j]
                beta_j = beta_mat[:, j]
            elif model_type == "gaussian":
                alpha_j = alpha_vec[j]
                mu_j = mu_mat[:, j]
                tau_j = tau_mat[:, j]
            elif model_type == "bnn":
                w2_j = w2_mat[:, j]
                b2_j = b2_vec[j]

            with rasterio.open(
                sp_filepath,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=1,
                dtype=dtype,
                crs=crs,
                transform=transform,
                nodata=out_nodata,
                **rasterio_kwargs,
            ) as dst:
                dst.set_band_description(1, f"p_pool_{sp_name}")

                for block_idx, row_start in enumerate(range(0, height, block_size)):
                    row_height = min(block_size, height - row_start)
                    window = Window(
                        col_off=0, row_off=row_start, width=width, height=row_height
                    )

                    chunk = np.empty((n_env, row_height, width), dtype=np.float32)
                    if is_multiband:
                        src_list[0].read(window=window, out=chunk)
                    else:
                        for m, s in enumerate(src_list):
                            s.read(1, window=window, out=chunk[m])

                    nodata_mask = np.zeros((row_height, width), dtype=bool)
                    if input_nodata is not None and not np.isnan(input_nodata):
                        for m in range(n_env):
                            nodata_mask |= chunk[m] == input_nodata
                    for m in range(n_env):
                        nodata_mask |= np.isnan(chunk[m])

                    if model_type == "linear":
                        eta = np.full((row_height, width), alpha_j, dtype=np.float32)
                        for m in range(n_env):
                            eta += chunk[m] * beta_j[m]

                    elif model_type == "gaussian":
                        if rescale == "nsi":
                            eta = np.zeros((row_height, width), dtype=np.float32)
                        else:
                            eta = np.full(
                                (row_height, width), alpha_j, dtype=np.float32
                            )
                        for m in range(n_env):
                            diff = chunk[m] - mu_j[m]
                            eta -= tau_j[m] * (diff**2)

                    elif model_type == "bnn":
                        X_flat = chunk.reshape(n_env, -1).T
                        hidden_flat = np.tanh(X_flat @ w1_mat + b1_vec)
                        eta = (hidden_flat @ w2_j + b2_j).reshape(row_height, width)

                    if rescale == "nsi":
                        if model_type != "gaussian":
                            raise ValueError(
                                "rescale='nsi' is only supported for model_type='gaussian'"
                            )
                        p_pool_mat = np.exp(np.clip(eta, -50.0, 50.0))
                    elif y_type == "presence_absence":
                        p_pool_mat = 1.0 - np.exp(-np.exp(np.clip(eta, -50.0, 50.0)))
                    else:
                        p_pool_mat = np.exp(np.clip(eta, -50.0, 50.0))

                    p_pool_mat[nodata_mask] = out_nodata
                    dst.write(p_pool_mat.astype(dtype), 1, window=window)

                    if (
                        not silent
                        and num_blocks > 5
                        and (
                            (block_idx + 1) % max(1, num_blocks // 5) == 0
                            or block_idx + 1 == num_blocks
                        )
                    ):
                        pct = (block_idx + 1) * 100 // num_blocks
                        print(
                            f"  {sp_name}: {pct}% complete (block {block_idx + 1}/{num_blocks})",
                            flush=True,
                        )

            out_files[str(sp_name)] = os.path.abspath(sp_filepath)

    finally:
        for src in src_list:
            src.close()

    return out_files


def export_pi_zero_to_raster(
    pi_zero_input,
    out_path,
    height,
    width,
    epsg,
    bounds=None,
    transform=None,
    nodata=-9999.0,
    dtype="float32",
    summary=None,
    prefix="",
    single_file=False,
    **rasterio_kwargs,
):
    """
    Convert interpolated pi_zero disruption values to individual single-band GeoTIFF (.tif) rasters
    (one raster file per species) using rasterio.
    """
    try:
        import rasterio
        from rasterio.crs import CRS
        from rasterio.transform import from_bounds, Affine
    except ImportError:
        raise ImportError(
            "rasterio is required to export rasters to GeoTIFF (.tif). "
            "Please install it via 'pip install rasterio'."
        )

    height = int(height)
    width = int(width)
    expected_sites = height * width

    species_names = None
    if isinstance(pi_zero_input, str):
        df = pd.read_csv(pi_zero_input, index_col=0)
        species_names = list(df.columns)
        pi_data = df.to_numpy()
    elif isinstance(pi_zero_input, pd.DataFrame):
        species_names = list(pi_zero_input.columns)
        pi_data = pi_zero_input.to_numpy()
    elif isinstance(pi_zero_input, pd.Series):
        species_names = [pi_zero_input.name or "species_1"]
        pi_data = pi_zero_input.to_numpy()[:, None]
    else:
        pi_data = np.asarray(pi_zero_input)

    if pi_data.ndim == 1:
        pi_data = pi_data[:, None]

    n_sites, n_species = pi_data.shape
    if n_sites != expected_sites:
        raise ValueError(
            f"Number of site rows ({n_sites}) in pi_zero_input does not match height * width "
            f"({height} * {width} = {expected_sites})."
        )

    if species_names is None or len(species_names) != n_species:
        species_names = [f"species_{j+1}" for j in range(n_species)]

    if isinstance(epsg, int):
        crs = CRS.from_epsg(epsg)
    elif isinstance(epsg, str):
        if epsg.isdigit():
            crs = CRS.from_epsg(int(epsg))
        else:
            crs = CRS.from_string(epsg)
    else:
        crs = epsg

    if transform is None:
        if bounds is not None:
            min_x, min_y, max_x, max_y = bounds
            transform = from_bounds(min_x, min_y, max_x, max_y, width, height)
        else:
            transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, float(height))

    out_path_str = str(out_path)
    if out_path_str.lower().endswith(".tif") or out_path_str.lower().endswith(".tiff"):
        base_dir = os.path.dirname(out_path_str) or "."
        file_stem = os.path.splitext(os.path.basename(out_path_str))[0]
    else:
        base_dir = out_path_str
        file_stem = ""

    os.makedirs(os.path.abspath(base_dir), exist_ok=True)

    if summary in ("mean", "site_hostility"):
        mean_data = pi_data.mean(axis=1).reshape(height, width)
        filename = (
            f"{file_stem}_mean_pi_zero.tif"
            if file_stem
            else f"{prefix}mean_pi_zero.tif"
        )
        out_file = os.path.join(base_dir, filename)

        with rasterio.open(
            out_file,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype=dtype,
            crs=crs,
            transform=transform,
            nodata=nodata,
            **rasterio_kwargs,
        ) as dst:
            dst.write(mean_data.astype(dtype), 1)
            dst.set_band_description(1, "mean_pi_zero")

        return os.path.abspath(out_file)

    if single_file:
        filename = (
            out_path_str
            if out_path_str.lower().endswith(".tif")
            else os.path.join(base_dir, f"{prefix}pi_zero_multiband.tif")
        )
        bands_data = pi_data.T.reshape(n_species, height, width)

        with rasterio.open(
            filename,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=n_species,
            dtype=dtype,
            crs=crs,
            transform=transform,
            nodata=nodata,
            **rasterio_kwargs,
        ) as dst:
            for b_idx in range(n_species):
                dst.write(bands_data[b_idx].astype(dtype), b_idx + 1)
                dst.set_band_description(b_idx + 1, str(species_names[b_idx]))

        return os.path.abspath(filename)

    out_files = {}
    bands_data = pi_data.T.reshape(n_species, height, width)

    for j, sp_name in enumerate(species_names):
        sanitized_name = (
            str(sp_name).replace("/", "_").replace("\\", "_").replace(":", "_")
        )
        if file_stem:
            sp_filename = (
                f"{file_stem}_{prefix}{sanitized_name}.tif"
                if prefix
                else f"{file_stem}_{sanitized_name}.tif"
            )
        else:
            sp_filename = (
                f"{prefix}{sanitized_name}.tif" if prefix else f"{sanitized_name}.tif"
            )

        sp_filepath = os.path.join(base_dir, sp_filename)

        with rasterio.open(
            sp_filepath,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype=dtype,
            crs=crs,
            transform=transform,
            nodata=nodata,
            **rasterio_kwargs,
        ) as dst:
            dst.write(bands_data[j].astype(dtype), 1)
            dst.set_band_description(1, str(sp_name))

        out_files[str(sp_name)] = os.path.abspath(sp_filepath)

    return out_files


pi_zero_to_raster = export_pi_zero_to_raster
pi_zero_to_geotiff = export_pi_zero_to_raster
pi_zero_from_csv = compute_pi_zero_from_csv
recreate_pi_zero = compute_pi_zero_from_csv
