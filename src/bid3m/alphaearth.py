"""Google Earth Engine extraction helper for AlphaEarth satellite embeddings."""

import os
import time
import numpy as np
import pandas as pd


def export_alphaearth_features(
    coords,
    out_path="alphaearth_features.csv",
    input_epsg=3035,
    year=2023,
    ee_project=None,
    scale=30,
    chunk_size=500,
    x_col="x",
    y_col="y",
    max_retries=4,
):
    """Sample 64-band AlphaEarth embeddings via Google Earth Engine and save to CSV.

    Reprojects ``coords`` from ``input_epsg`` to ``EPSG:4326``, samples
    ``GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`` for ``year`` in resumable chunks,
    writes ``out_path`` (if provided), and returns the resulting DataFrame.
    """
    try:
        import ee
    except ImportError as exc:
        raise ImportError(
            "earthengine-api is required for export_alphaearth_features(). "
            "Install it with `pip install earthengine-api`."
        ) from exc

    if isinstance(coords, pd.DataFrame):
        if x_col in coords.columns and y_col in coords.columns:
            xs = coords[x_col].to_numpy(dtype=np.float64)
            ys = coords[y_col].to_numpy(dtype=np.float64)
        elif "lon" in coords.columns and "lat" in coords.columns:
            xs = coords["lon"].to_numpy(dtype=np.float64)
            ys = coords["lat"].to_numpy(dtype=np.float64)
        else:
            xs = coords.iloc[:, 0].to_numpy(dtype=np.float64)
            ys = coords.iloc[:, 1].to_numpy(dtype=np.float64)
        site_index = coords.index.to_numpy()
    else:
        arr = np.asarray(coords, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"Expected coords with shape (N, 2), got {arr.shape}.")
        xs, ys = arr[:, 0], arr[:, 1]
        site_index = np.arange(len(xs))

    if input_epsg is not None and str(input_epsg).upper() not in ("4326", "EPSG:4326"):
        try:
            from pyproj import Transformer
        except ImportError as exc:
            raise ImportError(
                "pyproj is required to reproject coordinates from "
                f"{input_epsg} to EPSG:4326. Install it with `pip install pyproj`."
            ) from exc
        transformer = Transformer.from_crs(input_epsg, "EPSG:4326", always_xy=True)
        lon, lat = transformer.transform(xs, ys)
    else:
        lon, lat = xs, ys

    bands = [f"A{i:02d}" for i in range(64)]
    key_strs = [str(idx) for idx in site_index]

    existing_map = {}
    if out_path is not None and os.path.exists(out_path):
        prev_df = pd.read_csv(out_path)
        if "site_index" in prev_df.columns and all(b in prev_df.columns for b in bands):
            for _, row in prev_df.iterrows():
                existing_map[str(row["site_index"])] = [row[b] for b in bands]

    pending_indices = [i for i, k in enumerate(key_strs) if k not in existing_map]
    if pending_indices:
        if ee_project:
            ee.Initialize(project=ee_project)
        else:
            ee.Initialize()

        start_date = f"{int(year)}-01-01"
        end_date = f"{int(year) + 1}-01-01"
        image = (
            ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
            .filterDate(start_date, end_date)
            .mosaic()
            .select(bands)
        )

        if out_path is not None:
            parent = os.path.dirname(os.path.abspath(out_path))
            if parent:
                os.makedirs(parent, exist_ok=True)

        for start in range(0, len(pending_indices), chunk_size):
            batch_idx = pending_indices[start : start + chunk_size]
            features = [
                ee.Feature(
                    ee.Geometry.Point([float(lon[i]), float(lat[i])]),
                    {"site_index": key_strs[i]},
                )
                for i in batch_idx
            ]
            fc = ee.FeatureCollection(features)

            info = None
            last_err = None
            for attempt in range(max_retries):
                try:
                    info = image.sampleRegions(
                        collection=fc, scale=scale, geometries=False
                    ).getInfo()
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(2**attempt)
            if info is None:
                raise RuntimeError(
                    f"Earth Engine sampling failed for chunk starting at {start}."
                ) from last_err

            for feat in info.get("features", []):
                props = feat.get("properties", {})
                k_str = str(props.get("site_index"))
                existing_map[k_str] = [props.get(b, np.nan) for b in bands]

            if out_path is not None:
                partial_rows = [
                    [site_index[i], *existing_map[key_strs[i]]]
                    for i in range(len(site_index))
                    if key_strs[i] in existing_map
                ]
                pd.DataFrame(partial_rows, columns=["site_index", *bands]).to_csv(
                    out_path, index=False
                )

    ordered_rows = [
        [site_index[i], *existing_map.get(key_strs[i], [np.nan] * len(bands))]
        for i in range(len(site_index))
    ]
    out_df = pd.DataFrame(ordered_rows, columns=["site_index", *bands])
    if out_path is not None:
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        out_df.to_csv(out_path, index=False)
    return out_df
