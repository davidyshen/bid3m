"""
BID3M: Backward Compatibility Model Module

This module re-exports all public and internal BID3M functions and classes from their
modular subpackages (bid3m.core, bid3m.models, bid3m.inference, bid3m.data, bid3m.predict, bid3m.api).
"""

from bid3m.core.processes import p_pool, pi_zero, observation_dist
from bid3m.core.spatial import build_hsgp_basis
from bid3m.core.weights import parse_pa_po_weight
from bid3m.models.linear import linear_model
from bid3m.models.gaussian import gaussian
from bid3m.models.bnn import bnn_model
from bid3m.inference.svi import fit_svi
from bid3m.inference.mcmc import fit_mcmc
from bid3m.data.prepare import infer_y_type, prepare_data
from bid3m.data.raster import (
    compute_pi_zero_from_rasters,
    compute_pi_zero_from_csv,
    compute_p_pool_from_rasters,
    export_pi_zero_to_raster,
    pi_zero_to_raster,
    pi_zero_to_geotiff,
    pi_zero_from_csv,
    recreate_pi_zero,
)
from bid3m.predict import compute_predictions
from bid3m.api import BID3M, compute_bid3m
from bid3m.evaluate import evaluate_site_predictions, make_spatial_blocks, spatial_block_cv

__all__ = [
    "p_pool",
    "pi_zero",
    "observation_dist",
    "build_hsgp_basis",
    "parse_pa_po_weight",
    "linear_model",
    "gaussian",
    "bnn_model",
    "fit_svi",
    "fit_mcmc",
    "infer_y_type",
    "prepare_data",
    "compute_predictions",
    "BID3M",
    "compute_bid3m",
    "evaluate_site_predictions",
    "make_spatial_blocks",
    "spatial_block_cv",
    "compute_pi_zero_from_rasters",
    "compute_pi_zero_from_csv",
    "compute_p_pool_from_rasters",
    "export_pi_zero_to_raster",
    "pi_zero_to_raster",
    "pi_zero_to_geotiff",
    "pi_zero_from_csv",
    "recreate_pi_zero",
]
