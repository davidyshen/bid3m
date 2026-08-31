import torch
from .model import (
    compute_degradation_zib,
    compute_pi_zero_from_csv,
    compute_pi_zero_from_rasters,
    compute_p_pool_from_rasters,
    pi_zero_from_csv,
    recreate_pi_zero,
    export_pi_zero_to_raster,
    pi_zero_to_raster,
    pi_zero_to_geotiff,
    DegZIB,
    DegradationZIB,
    p_pool,
    pi_zero,
)

# Print CUDA availability on import
if torch.cuda.is_available():
    print(f"degradation-zib: CUDA is available. GPU: {torch.cuda.get_device_name(0)}")
else:
    print("degradation-zib: CUDA is not available. Using CPU.")

# Lazy loading of datasets
_cached_datasets = {}


def __getattr__(name):
    if name in ("env", "survey"):
        if name not in _cached_datasets:
            import importlib.resources
            import pandas as pd

            ref = importlib.resources.files("degradation_zib").joinpath(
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
            "DegZIB",
            "compute_pi_zero_from_csv",
            "compute_pi_zero_from_rasters",
            "compute_p_pool_from_rasters",
            "pi_zero_from_csv",
            "recreate_pi_zero",
            "export_pi_zero_to_raster",
            "pi_zero_to_raster",
            "pi_zero_to_geotiff",
        ]
    )


__all__ = [
    "compute_degradation_zib",
    "compute_pi_zero_from_csv",
    "compute_pi_zero_from_rasters",
    "compute_p_pool_from_rasters",
    "pi_zero_from_csv",
    "recreate_pi_zero",
    "export_pi_zero_to_raster",
    "pi_zero_to_raster",
    "pi_zero_to_geotiff",
    "DegZIB",
    "DegradationZIB",
    "p_pool",
    "pi_zero",
    "env",
    "survey",
]

