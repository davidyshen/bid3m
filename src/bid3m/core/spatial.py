import numpy as np
import pandas as pd
import torch


def _extract_coords_array(coords):
    """Extract an (N, 2) float64 numpy array from DataFrame, Tensor, or array-like."""
    if isinstance(coords, pd.DataFrame):
        cols_lower = [str(c).strip().lower() for c in coords.columns]
        if "x" in cols_lower and "y" in cols_lower:
            x_col = coords.columns[cols_lower.index("x")]
            y_col = coords.columns[cols_lower.index("y")]
        elif "lon" in cols_lower and "lat" in cols_lower:
            x_col = coords.columns[cols_lower.index("lon")]
            y_col = coords.columns[cols_lower.index("lat")]
        elif "long" in cols_lower and "lat" in cols_lower:
            x_col = coords.columns[cols_lower.index("long")]
            y_col = coords.columns[cols_lower.index("lat")]
        elif "longitude" in cols_lower and "latitude" in cols_lower:
            x_col = coords.columns[cols_lower.index("longitude")]
            y_col = coords.columns[cols_lower.index("latitude")]
        else:
            x_col, y_col = coords.columns[0], coords.columns[1]
        coords_arr = coords[[x_col, y_col]].to_numpy(dtype=np.float64)
    elif isinstance(coords, torch.Tensor):
        coords_arr = coords.detach().cpu().numpy().astype(np.float64)
    else:
        coords_arr = np.asarray(coords, dtype=np.float64)

    if coords_arr.ndim != 2 or coords_arr.shape[1] != 2:
        raise ValueError(
            f"Spatial coordinates must have exactly 2 columns, but found shape {coords_arr.shape}."
        )
    return coords_arr


def _compute_hsgp_phi(
    coords_arr, m1, m2, x_center, y_center, L1, L2, device=None, dtype=torch.float32
):
    """Evaluate 2D Laplace-Beltrami sine basis functions given domain parameters."""
    x_centered = coords_arr[:, 0] - x_center
    y_centered = coords_arr[:, 1] - y_center
    norm_const = 1.0 / np.sqrt(L1 * L2)

    basis_cols = []
    for i1 in range(1, m1 + 1):
        phi_x = np.sin(i1 * np.pi * (x_centered + L1) / (2.0 * L1))
        for i2 in range(1, m2 + 1):
            phi_y = np.sin(i2 * np.pi * (y_centered + L2) / (2.0 * L2))
            basis_cols.append(norm_const * phi_x * phi_y)

    Phi_np = np.stack(basis_cols, axis=1).astype(np.float32)
    return torch.tensor(Phi_np, dtype=dtype, device=device)


def build_hsgp_basis(coords, m1=8, m2=8, c=1.2, device=None, dtype=torch.float32):
    """
    Construct 2D Hilbert Space Gaussian Process (HSGP) Laplace-Beltrami orthonormal basis
    matrix Phi for spatial coordinates.

    Args:
        coords: (N, 2) array, tensor, or DataFrame containing (x, y) or (lon, lat) coordinates.
        m1 (int): Number of basis functions along dimension 1 (default: 8).
        m2 (int): Number of basis functions along dimension 2 (default: 8).
        c (float): Boundary inflation factor > 1.0 (default: 1.2).
        device: PyTorch device.
        dtype: PyTorch dtype (default: torch.float32).

    Returns:
        Phi: torch.Tensor of shape (N, m1 * m2) containing orthonormal basis values.
        basis_info: dict containing domain bounds (L1, L2), coordinate centers, and metadata.
    """
    coords_arr = _extract_coords_array(coords)
    x = coords_arr[:, 0]
    y = coords_arr[:, 1]

    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_min, y_max = float(np.min(y)), float(np.max(y))

    x_center = (x_min + x_max) / 2.0
    y_center = (y_min + y_max) / 2.0

    L1 = max((x_max - x_min) / 2.0 * c, 1e-5)
    L2 = max((y_max - y_min) / 2.0 * c, 1e-5)

    Phi_tensor = _compute_hsgp_phi(
        coords_arr,
        m1=m1,
        m2=m2,
        x_center=x_center,
        y_center=y_center,
        L1=L1,
        L2=L2,
        device=device,
        dtype=dtype,
    )

    basis_info = {
        "m1": m1,
        "m2": m2,
        "c": c,
        "num_basis": m1 * m2,
        "x_center": x_center,
        "y_center": y_center,
        "L1": L1,
        "L2": L2,
    }

    return Phi_tensor, basis_info


def evaluate_hsgp_basis(coords, basis_info, device=None, dtype=torch.float32):
    """
    Evaluate the 2D HSGP orthonormal basis at new spatial coordinates using
    domain bounds (x_center, y_center, L1, L2, m1, m2) from a fitted model.
    """
    coords_arr = _extract_coords_array(coords)
    return _compute_hsgp_phi(
        coords_arr,
        m1=int(basis_info["m1"]),
        m2=int(basis_info["m2"]),
        x_center=float(basis_info["x_center"]),
        y_center=float(basis_info["y_center"]),
        L1=float(basis_info["L1"]),
        L2=float(basis_info["L2"]),
        device=device,
        dtype=dtype,
    )
