import torch
from .model import (
    compute_bid3m,
    compute_pi_zero_from_csv,
    compute_pi_zero_from_rasters,
    compute_p_pool_from_rasters,
    pi_zero_from_csv,
    recreate_pi_zero,
    export_pi_zero_to_raster,
    pi_zero_to_raster,
    pi_zero_to_geotiff,
    BID3M,
    p_pool,
    pi_zero,
    parse_pa_po_weight,
)

# Print CUDA availability on import
if torch.cuda.is_available():
    print(f"bid3m: CUDA is available. GPU: {torch.cuda.get_device_name(0)}")
else:
    print("bid3m: CUDA is not available. Using CPU.")

# Lazy loading of demo datasets
_cached_datasets = {}


def __getattr__(name):
    if name in ("env", "survey"):
        if name not in _cached_datasets:
            import importlib.resources
            import pandas as pd

            ref = importlib.resources.files("bid3m").joinpath(
                f"data/{name}.csv"
            )
            with importlib.resources.as_file(ref) as path:
                _cached_datasets[name] = pd.read_csv(path)
        return _cached_datasets[name]
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__():
    return sorted(
        list(globals().keys())
        + [
            "env",
            "survey",
            "p_pool",
            "pi_zero",
            "BID3M",
            "compute_bid3m",
            "compute_pi_zero_from_csv",
            "compute_pi_zero_from_rasters",
            "compute_p_pool_from_rasters",
            "pi_zero_from_csv",
            "recreate_pi_zero",
            "export_pi_zero_to_raster",
            "pi_zero_to_raster",
            "pi_zero_to_geotiff",
            "parse_pa_po_weight",
        ]
    )


__all__ = [
    "BID3M",
    "compute_bid3m",
    "compute_pi_zero_from_csv",
    "compute_pi_zero_from_rasters",
    "compute_p_pool_from_rasters",
    "pi_zero_from_csv",
    "recreate_pi_zero",
    "export_pi_zero_to_raster",
    "pi_zero_to_raster",
    "pi_zero_to_geotiff",
    "p_pool",
    "pi_zero",
    "parse_pa_po_weight",
    "env",
    "survey",
]
