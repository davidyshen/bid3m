"""
BID3M: Bayesian Integrated Dark Diversity Distribution Model

This module implements the integrated distribution model combining a Zero-Inflated Bernoulli (ZIB) model
(using Presence-Absence data) with an Inhomogeneous Poisson Point Process (PPP) model (using Presence-Only data)
using Bayesian Probabilistic Matrix Factorisation in Pyro/PyTorch.

Mathematical Formulation:
-------------------------
1. Shared Environmental Suitability Function f(X, theta_j):
   - Linear:   f(X_i, beta_j) = X_i * beta_j
   - Gaussian: f(X_i, mu_j, tau_j) = - sum_m tau_mj * (X_im - mu_mj)^2
   - BNN:      f(X_i, w1, b1, w2, b2) = tanh(X_i * w1 + b1) * w2_j + b2_j

2. Process 1 (Fundamental Abiotic Suitability, P_pool):
   cloglog(P_pool,ij) = alpha_pa,j + f(X_pa,i, theta_j)
   P_pool,ij = 1 - exp(-exp(eta_pa,ij))

3. Process 2 (Disruption Gate, pi_zero):
   logit(pi_zero,ij) = gamma_zero,j + w_i^T * z_j
   pi_zero,ij = 1 / (1 + exp(-logit_pi_zero,ij))

4. Process 3 (Realised Occurrence, P_realised):
   P_realised,ij = P_pool,ij * (1 - pi_zero,ij)
   Likelihood: Y_pa,ij ~ Bernoulli(P_realised,ij)

5. Process 4 (Inhomogeneous Poisson Point Process for PO Data):
   log(lambda_po,kj) = alpha_po,j + f(X_po,k, theta_j) [+ X_bias,k * beta_bias,j]
   Likelihood: Y_po,kj ~ Poisson(a_k * lambda_po,kj)

6. Joint Likelihood:
   log p(Y_pa, Y_po | theta, ...) = log p(Y_pa | theta, alpha_pa, gamma_zero, W, Z) + log p(Y_po | theta, alpha_po, beta_bias)
"""

import torch
import pyro
import pyro.distributions as dist
import numpy as np
import pandas as pd
import os
import warnings


def p_pool(
    eta_pool=None,
    alpha=None,
    X=None,
    beta=None,
    mu=None,
    tau=None,
    w1=None,
    b1=None,
    w2=None,
    b2=None,
    model_type="linear",
    y_type="presence_absence",
    gamma=None,
):
    """
    Calculate fundamental abiotic suitability probability or Poisson rate (P_pool).

    Process 1 (Fundamental Abiotic Suitability):
        Models fundamental niche using measured abiotic variables (X) via an asymmetric
        Complementary Log-Log (`cloglog`) link function for binary presence/absence data:
            P_pool,ij = 1 - exp(-exp(eta_pool,ij))
        or an exponential link function for count data:
            lambda_pool,ij = exp(eta_pool,ij)

    Supports three built-in abiotic response functions for eta_pool:
      1. "linear": Linear response on cloglog scale:
            eta_pool,ij = alpha_j + X_i * beta_j
      2. "gaussian": Quadratic Gaussian unimodal response with optima (mu) and precision/width (tau):
            eta_pool,ij = alpha_j - sum_m(tau_mj * (X_im - mu_mj)^2)
      3. "bnn": Non-linear Bayesian Neural Network response:
            eta_pool,ij = tanh(X_i * w1 + b1) * w2 + b2

    Or any custom non-linear abiotic response predictor via precomputed `eta_pool`:
        p_pool(eta_pool=custom_eta, y_type="presence_absence")

    Args:
        eta_pool (torch.Tensor, numpy.ndarray, or pandas.DataFrame, optional): Precomputed linear
            predictor matrix of shape (n_sites, n_species) or 3D posterior sample tensor.
        alpha (torch.Tensor, numpy.ndarray, or pandas.Series, optional): Baseline species suitability
            intercepts of shape (n_species,).
        X (torch.Tensor, numpy.ndarray, or pandas.DataFrame, optional): Environmental predictor matrix
            of shape (n_sites, n_env).
        beta (torch.Tensor, numpy.ndarray, or pandas.DataFrame, optional): Species environmental slopes
            for linear model of shape (n_env, n_species).
        mu (torch.Tensor, numpy.ndarray, or pandas.DataFrame, optional): Species environmental optima
            for Gaussian model of shape (n_env, n_species).
        tau (torch.Tensor, numpy.ndarray, or pandas.DataFrame, optional): Species niche precision / inverse width
            for Gaussian model of shape (n_env, n_species).
        w1 (torch.Tensor or numpy.ndarray, optional): BNN layer 1 weight matrix of shape (n_env, hidden_size).
        b1 (torch.Tensor or numpy.ndarray, optional): BNN layer 1 bias vector of shape (hidden_size,).
        w2 (torch.Tensor or numpy.ndarray, optional): BNN layer 2 weight matrix of shape (hidden_size, n_species).
        b2 (torch.Tensor, numpy.ndarray, or pandas.Series, optional): BNN layer 2 bias vector of shape (n_species,).
        model_type (str, optional): Response model function type ("linear", "gaussian", or "bnn"). Defaults to "linear".
        y_type (str, optional): Target response data type ("presence_absence" or "count"). Defaults to "presence_absence".
        gamma (torch.Tensor or numpy.ndarray, optional): Legacy alias for Gaussian precision parameter `tau`.

    Returns:
        torch.Tensor, numpy.ndarray, or pandas.DataFrame: Fundamental abiotic suitability probabilities (0.0 to 1.0)
        or Poisson rates lambda_pool. Output shape matches inputs (n_sites, n_species) or 3D sample array.

    Raises:
        ValueError: If neither `eta_pool` nor (`X` and parameter sets) are provided, or if parameters for the
            chosen `model_type` are missing, or if an invalid `y_type` or `model_type` is specified.
    """
    if tau is None and gamma is not None:
        tau = gamma

    site_index = None
    species_columns = None

    if isinstance(X, pd.DataFrame):
        site_index = X.index
    elif isinstance(eta_pool, pd.DataFrame):
        site_index = eta_pool.index
        species_columns = eta_pool.columns

    if isinstance(beta, pd.DataFrame):
        species_columns = beta.columns
    elif isinstance(alpha, pd.Series):
        species_columns = alpha.index
    elif isinstance(b2, pd.Series):
        species_columns = b2.index

    if eta_pool is None:
        if X is None:
            raise ValueError("Must provide either eta_pool or X and model parameters.")

        if isinstance(X, (pd.DataFrame, pd.Series)):
            X_val = X.to_numpy()
        else:
            X_val = X

        if model_type == "linear":
            if alpha is None or beta is None:
                raise ValueError("linear model requires alpha and beta.")
            alpha_val = alpha.to_numpy() if hasattr(alpha, "to_numpy") else alpha
            beta_val = beta.to_numpy() if hasattr(beta, "to_numpy") else beta

            if isinstance(X_val, torch.Tensor) and isinstance(beta_val, torch.Tensor):
                alpha_s = alpha_val.squeeze(1) if alpha_val.dim() == 3 else alpha_val
                beta_s = beta_val.squeeze(1) if beta_val.dim() == 4 else beta_val
                if X_val.dim() == 2 and beta_s.dim() == 3:
                    eta_pool = alpha_s[:, None, :] + torch.einsum(
                        "ij,sjk->sik", X_val, beta_s
                    )
                else:
                    eta_pool = alpha_s + torch.matmul(X_val, beta_s)
            else:
                alpha_arr = np.asarray(alpha_val)
                beta_arr = np.asarray(beta_val)
                alpha_s = (
                    np.squeeze(alpha_arr, axis=1) if alpha_arr.ndim == 3 else alpha_arr
                )
                beta_s = (
                    np.squeeze(beta_arr, axis=1) if beta_arr.ndim == 4 else beta_arr
                )
                if X_val.ndim == 2 and beta_s.ndim == 3:
                    eta_pool = alpha_s[:, None, :] + np.einsum(
                        "ij,sjk->sik", X_val, beta_s
                    )
                else:
                    eta_pool = alpha_s + np.dot(X_val, beta_s)

        elif model_type == "gaussian":
            if alpha is None or mu is None or tau is None:
                raise ValueError("gaussian model requires alpha, mu, and tau.")
            alpha_val = alpha.to_numpy() if hasattr(alpha, "to_numpy") else alpha
            mu_val = mu.to_numpy() if hasattr(mu, "to_numpy") else mu
            tau_val = tau.to_numpy() if hasattr(tau, "to_numpy") else tau

            if isinstance(X_val, torch.Tensor) and isinstance(mu_val, torch.Tensor):
                alpha_s = alpha_val.squeeze(1) if alpha_val.dim() == 3 else alpha_val
                mu_s = mu_val.squeeze(1) if mu_val.dim() == 4 else mu_val
                tau_s = tau_val.squeeze(1) if tau_val.dim() == 4 else tau_val

                if X_val.dim() == 2 and mu_s.dim() == 3:
                    diff = X_val[None, :, :, None] - mu_s[:, None, :, :]
                    env_effect = -torch.sum(tau_s[:, None, :, :] * diff**2, dim=2)
                    eta_pool = alpha_s[:, None, :] + env_effect
                else:
                    diff = X_val[..., None] - mu_s[..., None, :, :]
                    env_effect = -torch.sum(tau_s[..., None, :, :] * diff**2, dim=-2)
                    eta_pool = alpha_s + env_effect
            else:
                alpha_arr = np.asarray(alpha_val)
                mu_arr = np.asarray(mu_val)
                tau_arr = np.asarray(tau_val)
                alpha_s = (
                    np.squeeze(alpha_arr, axis=1) if alpha_arr.ndim == 3 else alpha_arr
                )
                mu_s = np.squeeze(mu_arr, axis=1) if mu_arr.ndim == 4 else mu_arr
                tau_s = np.squeeze(tau_arr, axis=1) if tau_arr.ndim == 4 else tau_arr

                if X_val.ndim == 2 and mu_s.ndim == 3:
                    diff = X_val[None, :, :, None] - mu_s[:, None, :, :]
                    env_effect = -np.sum(tau_s[:, None, :, :] * diff**2, axis=2)
                    eta_pool = alpha_s[:, None, :] + env_effect
                else:
                    diff = X_val[..., None] - mu_s[..., None, :, :]
                    env_effect = -np.sum(tau_s[..., None, :, :] * diff**2, axis=-2)
                    eta_pool = alpha_s + env_effect

        elif model_type == "bnn":
            if w1 is None or b1 is None or w2 is None or b2 is None:
                raise ValueError("bnn model requires w1, b1, w2, and b2.")
            w1_val = w1.to_numpy() if hasattr(w1, "to_numpy") else w1
            b1_val = b1.to_numpy() if hasattr(b1, "to_numpy") else b1
            w2_val = w2.to_numpy() if hasattr(w2, "to_numpy") else w2
            b2_val = b2.to_numpy() if hasattr(b2, "to_numpy") else b2

            if isinstance(X_val, torch.Tensor) and isinstance(w1_val, torch.Tensor):
                w1_s = w1_val.squeeze(1) if w1_val.dim() == 4 else w1_val
                b1_s = b1_val.squeeze(1) if b1_val.dim() == 3 else b1_val
                w2_s = w2_val.squeeze(1) if w2_val.dim() == 4 else w2_val
                b2_s = b2_val.squeeze(1) if b2_val.dim() == 3 else b2_val

                if X_val.dim() == 2 and w1_s.dim() == 3:
                    hidden = torch.tanh(
                        torch.einsum("ij,sjh->sih", X_val, w1_s) + b1_s[:, None, :]
                    )
                    eta_pool = (
                        torch.einsum("sih,shk->sik", hidden, w2_s) + b2_s[:, None, :]
                    )
                else:
                    hidden = torch.tanh(X_val @ w1_s + b1_s)
                    eta_pool = hidden @ w2_s + b2_s
            else:
                w1_arr = np.asarray(w1_val)
                b1_arr = np.asarray(b1_val)
                w2_arr = np.asarray(w2_val)
                b2_arr = np.asarray(b2_val)
                w1_s = np.squeeze(w1_arr, axis=1) if w1_arr.ndim == 4 else w1_arr
                b1_s = np.squeeze(b1_arr, axis=1) if b1_arr.ndim == 3 else b1_arr
                w2_s = np.squeeze(w2_arr, axis=1) if w2_arr.ndim == 4 else w2_arr
                b2_s = np.squeeze(b2_arr, axis=1) if b2_arr.ndim == 3 else b2_arr

                if X_val.ndim == 2 and w1_s.ndim == 3:
                    hidden = np.tanh(
                        np.einsum("ij,sjh->sih", X_val, w1_s) + b1_s[:, None, :]
                    )
                    eta_pool = (
                        np.einsum("sih,shk->sik", hidden, w2_s) + b2_s[:, None, :]
                    )
                else:
                    hidden = np.tanh(np.dot(X_val, w1_s) + b1_s)
                    eta_pool = np.dot(hidden, w2_s) + b2_s
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    if hasattr(eta_pool, "to_numpy"):
        eta_pool = eta_pool.to_numpy()

    if y_type == "presence_absence":
        if isinstance(eta_pool, torch.Tensor):
            eta_clamped = torch.clamp(eta_pool, max=15.0)
            res = -torch.expm1(-torch.exp(eta_clamped))
            res = torch.clamp(res, min=1e-7, max=1.0 - 1e-7)
        else:
            eta_clamped = np.minimum(eta_pool, 15.0)
            res = 1.0 - np.exp(-np.exp(eta_clamped))
    elif y_type == "count":
        if isinstance(eta_pool, torch.Tensor):
            res = torch.exp(torch.clamp(eta_pool, -20.0, 20.0))
        else:
            res = np.exp(np.clip(eta_pool, -20.0, 20.0))
    else:
        raise ValueError("y_type must be 'presence_absence' or 'count'")

    if (
        (site_index is not None or species_columns is not None)
        and isinstance(res, np.ndarray)
        and res.ndim == 2
    ):
        return pd.DataFrame(res, index=site_index, columns=species_columns)

    return res


def pi_zero(logit_pi_zero=None, gamma_zero=None, W=None, Z=None):
    """
    Calculate anthropogenic disruption gate / exclusion probability (pi_zero).

    Process 2 (Disruption Gate, pi_zero):
        logit_pi_zero,ij = gamma_zero,j + w_i^T * z_j
        pi_zero,ij = 1 / (1 + exp(-logit_pi_zero,ij))

    Args:
        logit_pi_zero (torch.Tensor, numpy.ndarray, or pandas.DataFrame, optional): Precomputed logit hostilities.
        gamma_zero (torch.Tensor, numpy.ndarray, or pandas.Series, optional): Species baseline hostility intercepts.
        W (torch.Tensor, numpy.ndarray, or pandas.DataFrame, optional): Site latent disruption scores.
        Z (torch.Tensor, numpy.ndarray, or pandas.DataFrame, optional): Species disruption factor loadings.

    Returns:
        torch.Tensor, numpy.ndarray, or pandas.DataFrame: Disruption gate probabilities (0.0 to 1.0).
    """
    w_index = None
    z_index = None
    if isinstance(W, pd.DataFrame):
        w_index = W.index
    if isinstance(Z, pd.DataFrame):
        z_index = Z.index

    if hasattr(gamma_zero, "to_numpy"):
        gamma_zero = gamma_zero.to_numpy()
    if hasattr(W, "to_numpy"):
        W = W.to_numpy()
    if hasattr(Z, "to_numpy"):
        Z = Z.to_numpy()

    if logit_pi_zero is None:
        if gamma_zero is None:
            raise ValueError("Must provide either logit_pi_zero or gamma_zero.")

        if isinstance(gamma_zero, torch.Tensor):
            gamma_s = gamma_zero.squeeze(1) if gamma_zero.dim() == 3 else gamma_zero
            logit_pi_zero = gamma_s if gamma_s.dim() != 2 else gamma_s[:, None, :]
        else:
            gamma_arr = np.asarray(gamma_zero)
            logit_pi_zero = gamma_arr if gamma_arr.ndim == 2 else gamma_arr[None, :]

        if W is not None and Z is not None:
            if isinstance(W, torch.Tensor) and isinstance(Z, torch.Tensor):
                W_s = W.squeeze(1) if W.dim() == 4 else W
                Z_s = Z.squeeze(1) if Z.dim() == 4 else Z

                if W_s.dim() == 3 and Z_s.dim() == 3:
                    logit_pi_zero = logit_pi_zero + torch.einsum(
                        "sik,sjk->sij", W_s, Z_s
                    )
                elif W_s.dim() == 1:
                    logit_pi_zero = logit_pi_zero + torch.matmul(
                        W_s, Z_s.transpose(-1, -2)
                    )
                elif W_s.dim() == 2:
                    logit_pi_zero = logit_pi_zero + torch.matmul(
                        W_s, Z_s.transpose(-1, -2)
                    )
                else:
                    logit_pi_zero = logit_pi_zero + torch.einsum(
                        "...ik,...jk->...ij", W_s, Z_s
                    )
            else:
                W_arr = np.asarray(W)
                Z_arr = np.asarray(Z)
                if W_arr.ndim == 3 and Z_arr.ndim == 3:
                    logit_pi_zero = logit_pi_zero + np.einsum(
                        "sik,sjk->sij", W_arr, Z_arr
                    )
                elif W_arr.ndim == 2 and Z_arr.ndim == 2:
                    logit_pi_zero = logit_pi_zero + np.dot(W_arr, Z_arr.T)
                else:
                    logit_pi_zero = logit_pi_zero + np.dot(W_arr, Z_arr.T)

    if isinstance(logit_pi_zero, torch.Tensor):
        clamped = torch.clamp(logit_pi_zero, min=-15.0, max=15.0)
        res = torch.sigmoid(clamped)
    else:
        clamped = np.clip(logit_pi_zero, -15.0, 15.0)
        res = 1.0 / (1.0 + np.exp(-clamped))

    if (
        (w_index is not None or z_index is not None)
        and isinstance(res, np.ndarray)
        and res.ndim == 2
    ):
        return pd.DataFrame(res, index=w_index, columns=z_index)

    return res


def observation_dist(eta_pool, logit_pi_zero=None, y_type="presence_absence"):
    """
    Construct Pyro observation likelihood distribution given abiotic predictor eta_pool
    and disruption gate logit_pi_zero.

    Process 3 (Realised Occurrence):
        Calculates P_realised,ij = P_pool,ij * (1 - pi_zero,ij).
    """
    probs_pool = p_pool(eta_pool=eta_pool, y_type=y_type)

    if y_type == "presence_absence":
        if logit_pi_zero is not None:
            pz = pi_zero(logit_pi_zero=logit_pi_zero)
            probs = probs_pool * (1.0 - pz)
            probs = torch.clamp(probs, min=1e-7, max=1.0 - 1e-7)
        else:
            probs = probs_pool
        return dist.Bernoulli(probs=probs)

    elif y_type == "count":
        if logit_pi_zero is not None:
            pz = pi_zero(logit_pi_zero=logit_pi_zero)
            return dist.ZeroInflatedPoisson(gate=pz, rate=probs_pool)
        else:
            return dist.Poisson(rate=probs_pool)
    else:
        raise ValueError("y_type must be 'presence_absence' or 'count'")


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

    x = coords_arr[:, 0]
    y = coords_arr[:, 1]

    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_min, y_max = float(np.min(y)), float(np.max(y))

    x_center = (x_min + x_max) / 2.0
    y_center = (y_min + y_max) / 2.0

    L1 = max((x_max - x_min) / 2.0 * c, 1e-5)
    L2 = max((y_max - y_min) / 2.0 * c, 1e-5)

    x_centered = x - x_center
    y_centered = y - y_center

    norm_const = 1.0 / np.sqrt(L1 * L2)

    basis_cols = []
    for i1 in range(1, m1 + 1):
        phi_x = np.sin(i1 * np.pi * (x_centered + L1) / (2.0 * L1))
        for i2 in range(1, m2 + 1):
            phi_y = np.sin(i2 * np.pi * (y_centered + L2) / (2.0 * L2))
            basis_cols.append(norm_const * phi_x * phi_y)

    Phi_np = np.stack(basis_cols, axis=1).astype(np.float32)
    Phi_tensor = torch.tensor(Phi_np, dtype=dtype, device=device)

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


def linear_model(
    X_pa=None,
    Y_pa=None,
    num_factors=1,
    y_type="presence_absence",
    batch_size=None,
    X_po=None,
    species_idx=None,
    bias_po=None,
    X_bg=None,
    Phi_pa=None,
    X=None,
    Y=None,
    **kwargs,
):
    """
    Joint Linear Response model combining Zero-Inflated Bernoulli (ZIB) for PA data
    and Inhomogeneous Poisson Point Process (PPP) for PO data.

    PA Process: P_realised,ij = cloglog^-1(alpha_pa,j + X_pa,i * beta_j) * (1 - logit^-1(gamma_0,j + w_i^T * z_j))
    PO Process: log lambda_j(x) = alpha_po,j + x * beta_j [+ V * beta_bias,j]
    """
    X_pa = X if X_pa is None else X_pa
    Y_pa = Y if Y_pa is None else Y_pa
    num_factors = int(num_factors)
    if batch_size is not None:
        batch_size = int(batch_size)

    device = X_pa.device if X_pa is not None else (X_po.device if X_po is not None else X_bg.device)

    if Y_pa is not None:
        n_species = Y_pa.shape[1]
    elif species_idx is not None:
        n_species = int(species_idx.max().item() + 1)
    else:
        raise ValueError("Must provide either Y_pa (PA data) or species_idx (PO data).")

    n_env = X_pa.shape[1] if X_pa is not None else (X_po.shape[1] if X_po is not None else X_bg.shape[1])

    # Shared abiotic slope parameters beta_mj ~ Normal(0, 1)
    beta = pyro.sample(
        "beta",
        dist.Normal(
            torch.zeros(n_env, n_species, device=device),
            torch.ones(n_env, n_species, device=device),
        ).to_event(2),
    )

    # Component 1: Zero-Inflated Bernoulli (ZIB) for Presence-Absence Data
    if Y_pa is not None and X_pa is not None:
        n_sites = Y_pa.shape[0]

        alpha = pyro.sample(
            "alpha",
            dist.Normal(
                torch.zeros(n_species, device=device),
                torch.ones(n_species, device=device),
            ).to_event(1),
        )

        gamma_zero = pyro.sample(
            "gamma_zero",
            dist.Normal(
                torch.zeros(n_species, device=device),
                torch.ones(n_species, device=device),
            ).to_event(1),
        )

        Z = None
        if num_factors > 0:
            Z = pyro.sample(
                "Z",
                dist.Normal(
                    torch.zeros(n_species, num_factors, device=device),
                    torch.ones(n_species, num_factors, device=device),
                ).to_event(2),
            )

        B_spatial = None
        if num_factors > 0 and Phi_pa is not None:
            num_basis = Phi_pa.shape[1]
            B_spatial = pyro.sample(
                "B_spatial",
                dist.Normal(
                    torch.zeros(num_factors, num_basis, device=device),
                    torch.ones(num_factors, num_basis, device=device),
                ).to_event(2),
            )

        with pyro.plate("sites", n_sites, subsample_size=batch_size) as ind:
            X_batch = X_pa[ind]
            Y_batch = Y_pa[ind]
            eta_pool_batch = alpha + torch.matmul(X_batch, beta)

            if num_factors > 0:
                if Phi_pa is not None:
                    Phi_batch = Phi_pa[ind]
                    W_batch = torch.matmul(Phi_batch, B_spatial.transpose(-1, -2))
                else:
                    W_batch = pyro.sample(
                        "W",
                        dist.Normal(
                            torch.zeros(num_factors, device=device),
                            torch.ones(num_factors, device=device),
                        ).to_event(1),
                    )
                logit_pi_zero_batch = gamma_zero + torch.matmul(
                    W_batch, Z.transpose(-1, -2)
                )
            else:
                logit_pi_zero_batch = gamma_zero

            pyro.sample(
                "obs",
                observation_dist(eta_pool_batch, logit_pi_zero_batch, y_type).to_event(
                    1
                ),
                obs=Y_batch,
            )

    # Component 2: Inhomogeneous Poisson Point Process (PPP) for Presence-Only Data
    if X_po is not None and species_idx is not None and X_bg is not None:
        alpha_po = pyro.sample(
            "alpha_po",
            dist.Normal(
                torch.zeros(n_species, device=device),
                torch.ones(n_species, device=device),
            ).to_event(1),
        )

        beta_bias = None
        if bias_po is not None:
            if bias_po.dim() == 1:
                beta_bias = pyro.sample(
                    "beta_bias",
                    dist.Normal(
                        torch.zeros(n_species, device=device),
                        torch.ones(n_species, device=device),
                    ).to_event(1),
                )
            else:
                n_bias = bias_po.shape[1]
                beta_bias = pyro.sample(
                    "beta_bias",
                    dist.Normal(
                        torch.zeros(n_bias, n_species, device=device),
                        torch.ones(n_bias, n_species, device=device),
                    ).to_event(2),
                )

        # 1. Observation log-intensity: sum_{m in Obs} log lambda_j(X_po[m])
        alpha_po_obs = alpha_po[species_idx]
        beta_obs = beta[:, species_idx]
        env_effect_obs = torch.sum(X_po * beta_obs.t(), dim=-1)

        if bias_po is not None:
            if bias_po.dim() == 1:
                bias_effect = bias_po * beta_bias[species_idx]
            else:
                beta_bias_obs = beta_bias[:, species_idx]
                bias_effect = torch.sum(bias_po * beta_bias_obs.t(), dim=-1)
        else:
            bias_effect = 0.0

        log_lambda_obs = alpha_po_obs + env_effect_obs + bias_effect
        log_lambda_obs = torch.clamp(log_lambda_obs, -20.0, 20.0)
        pyro.factor("po_obs_ll", log_lambda_obs.sum())

        # 2. Background quadrature integral over environmental space
        env_effect_bg = torch.matmul(X_bg, beta)
        log_lambda_bg = alpha_po[None, :] + env_effect_bg
        rate_bg = torch.exp(torch.clamp(log_lambda_bg, -20.0, 20.0))
        integral_bg = rate_bg.mean(dim=0)
        pyro.factor("po_bg_ll", -integral_bg.sum())


def gaussian(
    X_pa=None,
    Y_pa=None,
    num_factors=1,
    y_type="presence_absence",
    batch_size=None,
    X_po=None,
    species_idx=None,
    bias_po=None,
    X_bg=None,
    Phi_pa=None,
    X=None,
    Y=None,
    **kwargs,
):
    """
    Joint Quadratic Gaussian niche response model combining ZIB (PA) and PPP (PO) likelihoods.

    PA Process: P_realised,ij = cloglog^-1(alpha_pa,j - sum_m tau_mj * (X_pa,im - mu_mj)^2) * (1 - logit^-1(gamma_0,j + w_i^T * z_j))
    PO Process: log lambda_j(x) = alpha_po,j - sum_m tau_mj * (x_m - mu_mj)^2 [+ V * beta_bias,j]
    """
    X_pa = X if X_pa is None else X_pa
    Y_pa = Y if Y_pa is None else Y_pa
    num_factors = int(num_factors)
    if batch_size is not None:
        batch_size = int(batch_size)

    device = X_pa.device if X_pa is not None else (X_po.device if X_po is not None else X_bg.device)

    if Y_pa is not None:
        n_species = Y_pa.shape[1]
    elif species_idx is not None:
        n_species = int(species_idx.max().item() + 1)
    else:
        raise ValueError("Must provide either Y_pa (PA data) or species_idx (PO data).")

    n_env = X_pa.shape[1] if X_pa is not None else (X_po.shape[1] if X_po is not None else X_bg.shape[1])

    # Shared Gaussian niche parameters
    mu = pyro.sample(
        "mu",
        dist.Normal(
            torch.zeros(n_env, n_species, device=device),
            torch.ones(n_env, n_species, device=device),
        ).to_event(2),
    )

    tau = pyro.sample(
        "tau",
        dist.LogNormal(
            torch.zeros(n_env, n_species, device=device),
            torch.ones(n_env, n_species, device=device),
        ).to_event(2),
    )

    # Component 1: Zero-Inflated Bernoulli (ZIB) for PA Data
    if Y_pa is not None and X_pa is not None:
        n_sites = Y_pa.shape[0]

        alpha = pyro.sample(
            "alpha",
            dist.Normal(
                torch.zeros(n_species, device=device),
                torch.ones(n_species, device=device),
            ).to_event(1),
        )

        gamma_zero = pyro.sample(
            "gamma_zero",
            dist.Normal(
                torch.zeros(n_species, device=device),
                torch.ones(n_species, device=device),
            ).to_event(1),
        )

        Z = None
        if num_factors > 0:
            Z = pyro.sample(
                "Z",
                dist.Normal(
                    torch.zeros(n_species, num_factors, device=device),
                    torch.ones(n_species, num_factors, device=device),
                ).to_event(2),
            )

        B_spatial = None
        if num_factors > 0 and Phi_pa is not None:
            num_basis = Phi_pa.shape[1]
            B_spatial = pyro.sample(
                "B_spatial",
                dist.Normal(
                    torch.zeros(num_factors, num_basis, device=device),
                    torch.ones(num_factors, num_basis, device=device),
                ).to_event(2),
            )

        with pyro.plate("sites", n_sites, subsample_size=batch_size) as ind:
            X_batch = X_pa[ind]
            Y_batch = Y_pa[ind]

            diff = X_batch[..., None] - mu[..., None, :, :]
            env_effect = -torch.sum(tau[..., None, :, :] * diff**2, dim=-2)
            eta_pool_batch = alpha + env_effect

            if num_factors > 0:
                if Phi_pa is not None:
                    Phi_batch = Phi_pa[ind]
                    W_batch = torch.matmul(Phi_batch, B_spatial.transpose(-1, -2))
                else:
                    W_batch = pyro.sample(
                        "W",
                        dist.Normal(
                            torch.zeros(num_factors, device=device),
                            torch.ones(num_factors, device=device),
                        ).to_event(1),
                    )
                logit_pi_zero_batch = gamma_zero + torch.matmul(
                    W_batch, Z.transpose(-1, -2)
                )
            else:
                logit_pi_zero_batch = gamma_zero

            pyro.sample(
                "obs",
                observation_dist(eta_pool_batch, logit_pi_zero_batch, y_type).to_event(
                    1
                ),
                obs=Y_batch,
            )

    # Component 2: Inhomogeneous Poisson Point Process (PPP) for PO Data
    if X_po is not None and species_idx is not None and X_bg is not None:
        alpha_po = pyro.sample(
            "alpha_po",
            dist.Normal(
                torch.zeros(n_species, device=device),
                torch.ones(n_species, device=device),
            ).to_event(1),
        )

        beta_bias = None
        if bias_po is not None:
            if bias_po.dim() == 1:
                beta_bias = pyro.sample(
                    "beta_bias",
                    dist.Normal(
                        torch.zeros(n_species, device=device),
                        torch.ones(n_species, device=device),
                    ).to_event(1),
                )
            else:
                n_bias = bias_po.shape[1]
                beta_bias = pyro.sample(
                    "beta_bias",
                    dist.Normal(
                        torch.zeros(n_bias, n_species, device=device),
                        torch.ones(n_bias, n_species, device=device),
                    ).to_event(2),
                )

        # 1. Observation log-intensity
        mu_obs = mu[:, species_idx].t()  # (n_obs, n_env)
        tau_obs = tau[:, species_idx].t()  # (n_obs, n_env)
        diff_obs = X_po - mu_obs
        env_effect_obs = -torch.sum(tau_obs * diff_obs**2, dim=-1)  # (n_obs,)
        alpha_po_obs = alpha_po[species_idx]

        if bias_po is not None:
            if bias_po.dim() == 1:
                bias_effect = bias_po * beta_bias[species_idx]
            else:
                beta_bias_obs = beta_bias[:, species_idx]
                bias_effect = torch.sum(bias_po * beta_bias_obs.t(), dim=-1)
        else:
            bias_effect = 0.0

        log_lambda_obs = alpha_po_obs + env_effect_obs + bias_effect
        log_lambda_obs = torch.clamp(log_lambda_obs, -20.0, 20.0)
        pyro.factor("po_obs_ll", log_lambda_obs.sum())

        # 2. Background quadrature integral over environmental space
        diff_bg = X_bg[:, :, None] - mu[None, :, :]  # (n_bg, n_env, n_species)
        env_effect_bg = -torch.sum(tau[None, :, :] * diff_bg**2, dim=1)  # (n_bg, n_species)
        log_lambda_bg = alpha_po[None, :] + env_effect_bg
        rate_bg = torch.exp(torch.clamp(log_lambda_bg, -20.0, 20.0))
        integral_bg = rate_bg.mean(dim=0)
        pyro.factor("po_bg_ll", -integral_bg.sum())


def bnn_model(
    X_pa=None,
    Y_pa=None,
    num_factors=1,
    y_type="presence_absence",
    hidden_size=10,
    batch_size=None,
    X_po=None,
    species_idx=None,
    bias_po=None,
    X_bg=None,
    Phi_pa=None,
    X=None,
    Y=None,
    **kwargs,
):
    """
    Joint Bayesian Neural Network response model combining ZIB (PA) and PPP (PO) likelihoods.

    PA Process: P_realised,ij = cloglog^-1(alpha_pa,j + tanh(X_pa,i * w1 + b1) * w2 + b2) * (1 - logit^-1(gamma_0,j + w_i^T * z_j))
    PO Process: log lambda_j(x) = alpha_po,j + tanh(x * w1 + b1) * w2 + b2 [+ V * beta_bias,j]
    """
    X_pa = X if X_pa is None else X_pa
    Y_pa = Y if Y_pa is None else Y_pa
    num_factors = int(num_factors)
    hidden_size = int(hidden_size)
    if batch_size is not None:
        batch_size = int(batch_size)

    device = X_pa.device if X_pa is not None else (X_po.device if X_po is not None else X_bg.device)

    if Y_pa is not None:
        n_species = Y_pa.shape[1]
    elif species_idx is not None:
        n_species = int(species_idx.max().item() + 1)
    else:
        raise ValueError("Must provide either Y_pa (PA data) or species_idx (PO data).")

    n_env = X_pa.shape[1] if X_pa is not None else (X_po.shape[1] if X_po is not None else X_bg.shape[1])

    # Shared BNN architecture weights & biases
    w1 = pyro.sample(
        "w1",
        dist.Normal(
            torch.zeros(n_env, hidden_size, device=device),
            torch.ones(n_env, hidden_size, device=device),
        ).to_event(2),
    )

    b1 = pyro.sample(
        "b1",
        dist.Normal(
            torch.zeros(hidden_size, device=device),
            torch.ones(hidden_size, device=device),
        ).to_event(1),
    )

    w2 = pyro.sample(
        "w2",
        dist.Normal(
            torch.zeros(hidden_size, n_species, device=device),
            torch.ones(hidden_size, n_species, device=device),
        ).to_event(2),
    )

    b2 = pyro.sample(
        "b2",
        dist.Normal(
            torch.zeros(n_species, device=device),
            torch.ones(n_species, device=device),
        ).to_event(1),
    )

    # Component 1: Zero-Inflated Bernoulli (ZIB) for PA Data
    if Y_pa is not None and X_pa is not None:
        n_sites = Y_pa.shape[0]

        gamma_zero = pyro.sample(
            "gamma_zero",
            dist.Normal(
                torch.zeros(n_species, device=device),
                torch.ones(n_species, device=device),
            ).to_event(1),
        )

        Z = None
        if num_factors > 0:
            Z = pyro.sample(
                "Z",
                dist.Normal(
                    torch.zeros(n_species, num_factors, device=device),
                    torch.ones(n_species, num_factors, device=device),
                ).to_event(2),
            )

        B_spatial = None
        if num_factors > 0 and Phi_pa is not None:
            num_basis = Phi_pa.shape[1]
            B_spatial = pyro.sample(
                "B_spatial",
                dist.Normal(
                    torch.zeros(num_factors, num_basis, device=device),
                    torch.ones(num_factors, num_basis, device=device),
                ).to_event(2),
            )

        with pyro.plate("sites", n_sites, subsample_size=batch_size) as ind:
            X_batch = X_pa[ind]
            Y_batch = Y_pa[ind]

            hidden = torch.tanh(X_batch @ w1 + b1)
            eta_pool_batch = hidden @ w2 + b2

            if num_factors > 0:
                if Phi_pa is not None:
                    Phi_batch = Phi_pa[ind]
                    W_batch = torch.matmul(Phi_batch, B_spatial.transpose(-1, -2))
                else:
                    W_batch = pyro.sample(
                        "W",
                        dist.Normal(
                            torch.zeros(num_factors, device=device),
                            torch.ones(num_factors, device=device),
                        ).to_event(1),
                    )
                logit_pi_zero_batch = gamma_zero + torch.matmul(
                    W_batch, Z.transpose(-1, -2)
                )
            else:
                logit_pi_zero_batch = gamma_zero

            pyro.sample(
                "obs",
                observation_dist(eta_pool_batch, logit_pi_zero_batch, y_type).to_event(
                    1
                ),
                obs=Y_batch,
            )

    # Component 2: Inhomogeneous Poisson Point Process (PPP) for PO Data
    if X_po is not None and species_idx is not None and X_bg is not None:
        alpha_po = pyro.sample(
            "alpha_po",
            dist.Normal(
                torch.zeros(n_species, device=device),
                torch.ones(n_species, device=device),
            ).to_event(1),
        )

        beta_bias = None
        if bias_po is not None:
            if bias_po.dim() == 1:
                beta_bias = pyro.sample(
                    "beta_bias",
                    dist.Normal(
                        torch.zeros(n_species, device=device),
                        torch.ones(n_species, device=device),
                    ).to_event(1),
                )
            else:
                n_bias = bias_po.shape[1]
                beta_bias = pyro.sample(
                    "beta_bias",
                    dist.Normal(
                        torch.zeros(n_bias, n_species, device=device),
                        torch.ones(n_bias, n_species, device=device),
                    ).to_event(2),
                )

        # 1. Observation log-intensity
        alpha_po_obs = alpha_po[species_idx]
        hidden_obs = torch.tanh(torch.matmul(X_po, w1) + b1)
        w2_obs = w2[:, species_idx].t()
        b2_obs = b2[species_idx]
        env_effect_obs = torch.sum(hidden_obs * w2_obs, dim=-1) + b2_obs

        if bias_po is not None:
            if bias_po.dim() == 1:
                bias_effect = bias_po * beta_bias[species_idx]
            else:
                beta_bias_obs = beta_bias[:, species_idx]
                bias_effect = torch.sum(bias_po * beta_bias_obs.t(), dim=-1)
        else:
            bias_effect = 0.0

        log_lambda_obs = alpha_po_obs + env_effect_obs + bias_effect
        log_lambda_obs = torch.clamp(log_lambda_obs, -20.0, 20.0)
        pyro.factor("po_obs_ll", log_lambda_obs.sum())

        # 2. Background quadrature integral over environmental space
        hidden_bg = torch.tanh(torch.matmul(X_bg, w1) + b1)
        env_effect_bg = torch.matmul(hidden_bg, w2) + b2
        log_lambda_bg = alpha_po[None, :] + env_effect_bg
        rate_bg = torch.exp(torch.clamp(log_lambda_bg, -20.0, 20.0))
        integral_bg = rate_bg.mean(dim=0)
        pyro.factor("po_bg_ll", -integral_bg.sum())


def fit_svi(
    model,
    X_pa=None,
    Y_pa=None,
    num_factors=1,
    y_type="presence_absence",
    lr=0.01,
    num_iterations=2500,
    num_samples=1000,
    cuda=False,
    batch_size=None,
    X_po=None,
    species_idx=None,
    bias_po=None,
    X_bg=None,
    Phi_pa=None,
    x=None,
    y=None,
    **kwargs,
):
    """
    Fit the BID3M model using Stochastic Variational Inference (SVI).

    Inference Workflow:
      1. Define AutoNormal variational guide over latent parameters with support for PA and PO data.
      2. Configure Adam optimizer and Trace_ELBO loss.
      3. Run optimization loop over specified SVI iterations.
      4. Assess convergence via relative ELBO loss change.
      5. Draw posterior draws using Pyro Predictive.
    """
    from pyro.infer import SVI, Trace_ELBO, Predictive
    from pyro.infer.autoguide import AutoNormal
    from pyro.optim import Adam

    X_pa = x if X_pa is None else X_pa
    Y_pa = y if Y_pa is None else Y_pa

    num_factors = int(num_factors)
    num_iterations = int(num_iterations)
    num_samples = int(num_samples)
    if batch_size is not None:
        batch_size = int(batch_size)

    def create_plates(*args, **p_kwargs):
        plates = []
        y_data = (
            args[1]
            if len(args) > 1
            else p_kwargs.get("Y_pa", p_kwargs.get("Y", p_kwargs.get("y", None)))
        )
        if y_data is not None:
            n_sites = y_data.shape[0]
            bs = p_kwargs.get("batch_size", None)
            plates.append(pyro.plate("sites", n_sites, subsample_size=bs))
        return plates

    pyro.clear_param_store()
    guide = AutoNormal(model, create_plates=create_plates)

    optimizer = Adam({"lr": lr})
    svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

    losses = []
    for i in range(num_iterations):
        loss = svi.step(
            X_pa=X_pa,
            Y_pa=Y_pa,
            num_factors=num_factors,
            y_type=y_type,
            batch_size=batch_size,
            X_po=X_po,
            species_idx=species_idx,
            bias_po=bias_po,
            X_bg=X_bg,
            Phi_pa=Phi_pa,
            **kwargs,
        )
        losses.append(loss)
        if i % 500 == 0:
            print(f"Iteration {i} - Loss: {loss:.2f}")

    first = np.mean(losses[-200:-100]) if len(losses) >= 200 else np.mean(losses)
    last = np.mean(losses[-100:]) if len(losses) >= 100 else np.mean(losses)
    relative_change = abs(last - first) / abs(first) if first != 0 else 0
    if relative_change < 0.01:
        print("SVI converged successfully.")
    else:
        print("SVI may not have converged.")

    predictive = Predictive(
        guide,
        num_samples=num_samples,
    )

    samples = predictive(
        X_pa=X_pa,
        Y_pa=Y_pa,
        num_factors=num_factors,
        y_type=y_type,
        batch_size=None,
        X_po=X_po,
        species_idx=species_idx,
        bias_po=bias_po,
        X_bg=X_bg,
        Phi_pa=Phi_pa,
        **kwargs,
    )

    if "B_spatial" in samples and Phi_pa is not None:
        samples["W"] = torch.matmul(Phi_pa, samples["B_spatial"].transpose(-1, -2))

    return {
        "method": "svi",
        "guide": guide,
        "losses": losses,
        "samples": samples,
    }


def fit_mcmc(
    model,
    X_pa=None,
    Y_pa=None,
    num_factors=1,
    y_type="presence_absence",
    num_samples=1000,
    warmup_steps=500,
    num_chains=1,
    batch_size=None,
    X_po=None,
    species_idx=None,
    bias_po=None,
    X_bg=None,
    Phi_pa=None,
    x=None,
    y=None,
    **kwargs,
):
    """
    Fit the BID3M model using Markov Chain Monte Carlo (MCMC) with No-U-Turn Sampler (NUTS).
    """
    from pyro.infer import MCMC, NUTS

    X_pa = x if X_pa is None else X_pa
    Y_pa = y if Y_pa is None else Y_pa

    num_factors = int(num_factors)
    num_samples = int(num_samples)
    warmup_steps = int(warmup_steps)
    num_chains = int(num_chains)
    if batch_size is not None:
        raise ValueError(
            "MCMC does not support mini-batching. Please use SVI (method='svi') or set batch_size=None."
        )
    pyro.clear_param_store()

    kernel = NUTS(model)

    mcmc = MCMC(
        kernel,
        num_samples=num_samples,
        warmup_steps=warmup_steps,
        num_chains=num_chains,
    )

    mcmc.run(
        X_pa=X_pa,
        Y_pa=Y_pa,
        num_factors=num_factors,
        y_type=y_type,
        X_po=X_po,
        species_idx=species_idx,
        bias_po=bias_po,
        X_bg=X_bg,
        Phi_pa=Phi_pa,
        **kwargs,
    )

    samples = mcmc.get_samples()
    if "B_spatial" in samples and Phi_pa is not None:
        samples["W"] = torch.matmul(Phi_pa, samples["B_spatial"].transpose(-1, -2))

    return {
        "method": "mcmc",
        "mcmc": mcmc,
        "samples": samples,
    }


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
        if (n_y_pa is not None and n_coords != n_y_pa) or (n_x_pa is not None and n_coords != n_x_pa):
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
        details = ", ".join([f"{name}: {count} rows" for name, count in po_tables.items()])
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
                x_pa_has_na = (~x_pa.notna().all(axis=1).to_numpy())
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
                coords_has_na = (~coords_pa.notna().all(axis=1).to_numpy())
                coords_num = coords_pa.select_dtypes(include=[np.number]).to_numpy()
                if coords_num.size > 0:
                    coords_has_na = coords_has_na | (~np.isfinite(coords_num).all(axis=1))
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
                b_has_na = ~bias_po.notna().to_numpy().reshape(n_po_rows, -1).all(axis=1)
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
                if isinstance(env_ref[col].dtype, pd.CategoricalDtype) or env_ref[col].dtype in [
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

    def _transform_env(df):
        if df is None:
            return None
        if not isinstance(df, pd.DataFrame):
            return np.asarray(df)
        df_temp = df.copy()
        if len(cont_cols) > 0 and mean_cont is not None and std_cont is not None:
            valid_cont = [c for c in cont_cols if c in df_temp.columns]
            df_cont_std = (df_temp[valid_cont] - mean_cont[valid_cont]) / std_cont[valid_cont]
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
        else:
            if len(cont_cols) > 0 and mean_cont is not None:
                return df_cont_std.to_numpy()
            return df_temp.to_numpy()

    # 1. Process PA Environmental Predictors (x_pa)
    if x_pa is not None:
        x_pa_mat = _transform_env(x_pa)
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
    res["site_index"] = site_idx if site_idx is not None else getattr(x_pa, "index", None)

    # 3. Process PO Environmental Predictors at Observations (x_po)
    if x_po is not None:
        x_po_mat = _transform_env(x_po)
        res["x_po"] = torch.tensor(x_po_mat, dtype=torch.float32, device=device)
        res["x_po_index"] = getattr(x_po, "index", None)
    else:
        res["x_po"] = None
        res["x_po_index"] = None

    # 4. Process PO Background / Quadrature Points (bg_po)
    if bg_po is not None:
        bg_mat = _transform_env(bg_po)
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
            missing_in_po = pa_species_set - po_unique_species

            if missing_in_pa or missing_in_po:
                details = []
                if missing_in_pa:
                    details.append(f"Present in y_po but missing in y_pa: {sorted(list(missing_in_pa))[:5]}")
                if missing_in_po:
                    details.append(f"Present in y_pa but missing in y_po: {sorted(list(missing_in_po))[:5]}")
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
        res["po_obs_index"] = y_po_idx if y_po_idx is not None else getattr(x_po, "index", None)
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


def compute_predictions(
    samples,
    x,
    model_type="gaussian",
    include_latent=None,
    y_type="presence_absence",
    return_nsi=False,
    component=None,
):
    """
    Generate species probability or count prediction tensors given posterior samples.
    """
    if return_nsi and model_type != "gaussian":
        raise ValueError("nsi is not allowed for non-gaussian models")

    tau_sample = samples.get("tau", samples.get("gamma"))

    if return_nsi:
        mu = samples["mu"].squeeze(1) if samples["mu"].dim() == 4 else samples["mu"]
        tau = tau_sample.squeeze(1) if tau_sample.dim() == 4 else tau_sample
        diff = x[None, :, :, None] - mu[:, None, :, :]
        env_effect = -torch.sum(tau[:, None, :, :] * diff**2, dim=2)
        return torch.exp(env_effect)

    p_pool_pred = p_pool(
        alpha=samples.get("alpha"),
        beta=samples.get("beta"),
        mu=samples.get("mu"),
        tau=tau_sample,
        w1=samples.get("w1"),
        b1=samples.get("b1"),
        w2=samples.get("w2"),
        b2=samples.get("b2"),
        X=x,
        model_type=model_type,
        y_type=y_type,
    )

    if component is None:
        if include_latent is False:
            component = "pool"
        else:
            component = "distribution"

    if component == "pool":
        return p_pool_pred

    W = samples.get("W")
    Z = samples.get("Z")
    gamma_zero = samples.get("gamma_zero")

    if gamma_zero is not None:
        pi_zero_pred = pi_zero(
            gamma_zero=gamma_zero,
            W=W,
            Z=Z,
        )
    else:
        pi_zero_pred = torch.zeros_like(p_pool_pred)

    if component == "disruption":
        return pi_zero_pred

    p_realised = p_pool_pred * (1.0 - pi_zero_pred)
    if y_type == "presence_absence":
        p_realised = torch.clamp(p_realised, min=1e-7, max=1.0 - 1e-7)

    if component in ("distribution", "realised"):
        return p_realised

    if component == "dark":
        p_dark = p_pool_pred * pi_zero_pred
        if y_type == "presence_absence":
            p_dark = torch.clamp(p_dark, min=1e-7, max=1.0 - 1e-7)
        return p_dark

    raise ValueError(f"Unknown component: {component}")


class BID3M:
    """
    Bayesian Integrated Dark Diversity Distribution Model (BID3M).

    Integrates a Zero-Inflated Bernoulli (ZIB) model on Presence-Absence (PA) data
    with an Inhomogeneous Poisson Point Process (PPP) model on Presence-Only (PO) data
    using joint likelihood:
        - Process 1 (Abiotic Suitability): cloglog(P_pool) = alpha_pa + f(X, theta)
        - Process 2 (Disruption Gate):      logit(pi_zero) = gamma_zero + W @ Z.T
        - Process 3 (Realised Occurrence): P_realised = P_pool * (1 - pi_zero)
        - Process 4 (PO Intensity):        log(lambda_po) = alpha_po + f(X_po, theta) [+ V * beta_bias]

    Args:
        y_pa (pandas.DataFrame or numpy.ndarray, optional): Species presence/absence matrix (n_sites, n_species).
        x_pa (pandas.DataFrame or numpy.ndarray, optional): Environmental predictor matrix at PA sites (n_sites, n_env).
        y_po (pandas.DataFrame or pandas.Series, optional): PO observations table (n_obs, columns: x, y, species).
        x_po (pandas.DataFrame or numpy.ndarray, optional): Environmental covariates at PO observation points (n_obs, n_env).
        bias_po (pandas.DataFrame, Series, or numpy.ndarray, optional): Observer / sampling effort bias term V (n_obs, 1).
        bg_po (pandas.DataFrame or numpy.ndarray, optional): Background / quadrature sample points (n_bg, n_env).
        model_type (str, optional): Abiotic response model type ("gaussian", "linear", or "bnn"). Defaults to "gaussian".
        num_factors (int, optional): Number of latent disruption factors. Defaults to 1.
        method (str, optional): Inference method ("svi" or "mcmc"). Defaults to "svi".
        cuda (bool, optional): Whether to use GPU acceleration. Defaults to False.
        categorical_cols (list of str, optional): Categorical column names. Defaults to None.
        batch_size (int, optional): SVI mini-batch size for PA survey sites. Defaults to None.
        **kwargs: Additional model parameters (e.g. `num_iterations`, `num_samples`, `lr`, `hidden_size`).
    """

    def __init__(
        self,
        y_pa=None,
        x_pa=None,
        coords_pa=None,
        y_po=None,
        x_po=None,
        bias_po=None,
        bg_po=None,
        model_type="gaussian",
        num_factors=1,
        method="svi",
        cuda=False,
        categorical_cols=None,
        batch_size=None,
        y=None,
        x=None,
        po_weights=None,
        x_bias=None,
        **kwargs,
    ):
        self.model_type = model_type
        self.num_factors = int(num_factors)
        self.method = method
        self.cuda = cuda

        for key in [
            "hidden_size",
            "num_iterations",
            "num_samples",
            "warmup_steps",
            "num_chains",
        ]:
            if key in kwargs and kwargs[key] is not None:
                kwargs[key] = int(kwargs[key])

        self.init_kwargs = kwargs
        self.is_fitted = False
        self.fit_result = None
        self.y_type = None

        self.y_pa_train = None
        self.x_pa_train_tensor = None
        self.species_idx_train = None
        self.x_po_train_tensor = None
        self.bias_po_train_tensor = None
        self.x_bg_train_tensor = None

        self.coords_pa = None
        self.Phi_pa = None
        self.hsgp_basis_info = None

        self.po_coords = None
        self.po_obs_index = None
        self.y_columns = None
        self.site_index = None
        self.x_columns = None
        self.bias_columns = None

        if (y_pa is not None) or (y is not None) or (y_po is not None):
            self.fit(
                y_pa=y_pa,
                x_pa=x_pa,
                coords_pa=coords_pa,
                y_po=y_po,
                x_po=x_po,
                bias_po=bias_po,
                bg_po=bg_po,
                categorical_cols=categorical_cols,
                batch_size=batch_size,
                y=y,
                x=x,
                po_weights=po_weights,
                x_bias=x_bias,
                **kwargs,
            )

    @property
    def is_joint(self):
        """Returns True if model was fitted with both PA and PO data."""
        return (self.y_pa_train is not None) and (self.species_idx_train is not None)

    @property
    def is_spatial(self):
        """Returns True if model was fitted with spatial coordinates coords_pa."""
        return self.Phi_pa is not None

    def fit(
        self,
        y_pa=None,
        x_pa=None,
        coords_pa=None,
        y_po=None,
        x_po=None,
        bias_po=None,
        bg_po=None,
        categorical_cols=None,
        batch_size=None,
        y=None,
        x=None,
        po_weights=None,
        x_bias=None,
        **kwargs,
    ):
        """
        Fit the BID3M model using SVI or MCMC.
        """
        fit_kwargs = {**self.init_kwargs, **kwargs}
        effective_y = y_pa if y_pa is not None else y
        self.y_type = infer_y_type(effective_y) if effective_y is not None else "presence_absence"

        if batch_size is not None:
            batch_size = int(batch_size)

        prepared = prepare_data(
            x_pa=x_pa,
            y_pa=y_pa,
            coords_pa=coords_pa,
            categorical_cols=categorical_cols,
            cuda=self.cuda,
            x_po=x_po,
            y_po=y_po,
            bias_po=bias_po,
            bg_po=bg_po,
            x=x,
            y=y,
            po_weights=po_weights,
            x_bias=x_bias,
        )

        self.y_pa_train = prepared["y_pa"]
        self.x_pa_train_tensor = prepared["x_pa"]
        self.y_train = prepared["y_pa"]
        self.x_train_tensor = prepared["x_pa"]
        self.species_idx_train = prepared["species_idx"]
        self.x_po_train_tensor = prepared["x_po"]
        self.bias_po_train_tensor = prepared["bias_po"]
        self.x_bg_train_tensor = prepared["x_bg"]

        self.coords_pa = prepared.get("coords_pa", None)
        self.Phi_pa = prepared.get("Phi_pa", None)
        self.hsgp_basis_info = prepared.get("hsgp_basis_info", None)

        self.po_coords = prepared.get("po_coords", None)
        self.po_obs_index = prepared.get("po_obs_index", None)
        self.y_columns = prepared["y_columns"]
        self.site_index = prepared["site_index"]
        self.x_columns = prepared["x_columns"]
        self.bias_columns = prepared["bias_columns"]

        if self.model_type == "linear":
            pyro_model = linear_model
        elif self.model_type == "gaussian":
            pyro_model = gaussian
        elif self.model_type == "bnn":
            pyro_model = bnn_model
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

        if self.method == "svi":
            self.fit_result = fit_svi(
                pyro_model,
                X_pa=self.x_pa_train_tensor,
                Y_pa=self.y_pa_train,
                num_factors=self.num_factors,
                y_type=self.y_type,
                cuda=self.cuda,
                batch_size=batch_size,
                X_po=self.x_po_train_tensor,
                species_idx=self.species_idx_train,
                bias_po=self.bias_po_train_tensor,
                X_bg=self.x_bg_train_tensor,
                Phi_pa=self.Phi_pa,
                **fit_kwargs,
            )
        elif self.method == "mcmc":
            self.fit_result = fit_mcmc(
                pyro_model,
                X_pa=self.x_pa_train_tensor,
                Y_pa=self.y_pa_train,
                num_factors=self.num_factors,
                y_type=self.y_type,
                batch_size=batch_size,
                X_po=self.x_po_train_tensor,
                species_idx=self.species_idx_train,
                bias_po=self.bias_po_train_tensor,
                X_bg=self.x_bg_train_tensor,
                Phi_pa=self.Phi_pa,
                **fit_kwargs,
            )
        else:
            raise ValueError(f"Unknown method: {self.method}")

        self.is_fitted = True
        return self

    def _predict(
        self,
        component="distribution",
        pred_batch_size=None,
        return_means=True,
        rescale=None,
        x=None,
    ):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")

        if pred_batch_size is not None:
            pred_batch_size = int(pred_batch_size)

        if rescale is not None:
            if str(rescale).lower() == "nsi" and self.model_type != "gaussian":
                raise ValueError("nsi is not allowed for non-gaussian models")
            if str(rescale).lower() not in ("normalise", "normalize", "nsi"):
                raise ValueError(
                    f"Unknown rescale option '{rescale}'. Supported options: 'normalise', 'nsi', or None."
                )

        x_tensor = self.x_train_tensor if x is None else x
        if x_tensor is None and self.x_po_train_tensor is not None:
            x_tensor = self.x_po_train_tensor

        if isinstance(x_tensor, pd.DataFrame):
            x_tensor = torch.tensor(
                x_tensor.to_numpy(), dtype=torch.float32, device=self.x_train_tensor.device
            )

        samples = self.fit_result["samples"]
        n_sites = x_tensor.shape[0]

        if pred_batch_size is not None and pred_batch_size < n_sites:
            preds_list = []
            for start in range(0, n_sites, pred_batch_size):
                end = min(start + pred_batch_size, n_sites)
                x_chunk = x_tensor[start:end]

                samples_chunk = samples.copy()
                if "W" in samples and samples["W"] is not None:
                    samples_chunk["W"] = samples["W"][:, start:end, :]

                chunk_pred = compute_predictions(
                    samples=samples_chunk,
                    x=x_chunk,
                    model_type=self.model_type,
                    y_type=self.y_type,
                    return_nsi=(rescale == "nsi"),
                    component=component,
                )
                preds_list.append(chunk_pred)

            pred_tensor = torch.cat(preds_list, dim=1)
        else:
            pred_tensor = compute_predictions(
                samples=samples,
                x=x_tensor,
                model_type=self.model_type,
                y_type=self.y_type,
                return_nsi=(rescale == "nsi"),
                component=component,
            )

        pred_np = pred_tensor.detach().cpu().numpy()

        if return_means:
            mean_vals = pred_np.mean(axis=0)
            if rescale in ("normalise", "normalize"):
                max_vals = mean_vals.max(axis=0, keepdims=True)
                max_vals = np.where(max_vals == 0, 1.0, max_vals)
                mean_vals = mean_vals / max_vals
            if self.site_index is not None and len(self.site_index) == n_sites:
                return pd.DataFrame(
                    mean_vals, index=self.site_index, columns=self.y_columns
                )
            return pd.DataFrame(mean_vals, columns=self.y_columns)

        if rescale in ("normalise", "normalize"):
            max_vals = pred_np.max(axis=1, keepdims=True)
            max_vals = np.where(max_vals == 0, 1.0, max_vals)
            pred_np = pred_np / max_vals

        return pred_np

    def distribution(self, pred_batch_size=None, return_means=True):
        return self._predict(
            component="distribution",
            pred_batch_size=pred_batch_size,
            return_means=return_means,
        )

    def realised(self, pred_batch_size=None, return_means=True):
        return self._predict(
            component="realised",
            pred_batch_size=pred_batch_size,
            return_means=return_means,
        )

    def pi(self, pred_batch_size=None, return_means=True):
        return self._predict(
            component="disruption",
            pred_batch_size=pred_batch_size,
            return_means=return_means,
        )

    def pool(self, pred_batch_size=None, return_means=True, rescale=None):
        return self._predict(
            component="pool",
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            rescale=rescale,
        )

    def dark(self, pred_batch_size=None, return_means=True, rescale=None):
        if rescale == "nsi":
            p_nsi = self.pool(
                pred_batch_size=pred_batch_size,
                return_means=return_means,
                rescale="nsi",
            )
            pi_val = self.pi(
                pred_batch_size=pred_batch_size,
                return_means=return_means,
            )
            return p_nsi * pi_val

        return self._predict(
            component="dark",
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            rescale=rescale,
        )

    def potential_diversity(
        self, pred_batch_size=None, return_means=True, rescale=None
    ):
        p_pool_vals = self.pool(
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            rescale=rescale,
        )
        if return_means:
            return p_pool_vals.sum(axis=1).rename("potential_diversity")
        return p_pool_vals.sum(axis=-1)

    def realised_diversity(self, pred_batch_size=None, return_means=True):
        p_real_vals = self.realised(
            pred_batch_size=pred_batch_size,
            return_means=return_means,
        )
        if return_means:
            return p_real_vals.sum(axis=1).rename("realised_diversity")
        return p_real_vals.sum(axis=-1)

    def dark_diversity_site(
        self, pred_batch_size=None, return_means=True, rescale=None
    ):
        p_dark_vals = self.dark(
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            rescale=rescale,
        )
        if return_means:
            return p_dark_vals.sum(axis=1).rename("dark_diversity")
        return p_dark_vals.sum(axis=-1)

    def degradation_index(
        self, pred_batch_size=None, return_means=True, rescale=None
    ):
        if return_means:
            p_dark = self.dark_diversity_site(
                pred_batch_size=pred_batch_size, return_means=True, rescale=rescale
            )
            p_pot = self.potential_diversity(
                pred_batch_size=pred_batch_size, return_means=True, rescale=rescale
            )
            return (p_dark / p_pot.replace(0, np.nan)).fillna(0.0).rename(
                "degradation_index"
            )

        dark_draws = self.dark_diversity_site(
            pred_batch_size=pred_batch_size, return_means=False, rescale=rescale
        )
        pot_draws = self.potential_diversity(
            pred_batch_size=pred_batch_size, return_means=False, rescale=rescale
        )
        pot_safe = np.where(pot_draws == 0, 1e-12, pot_draws)
        return dark_draws / pot_safe

    def mean_pi_zero(self, pred_batch_size=None, return_means=True):
        pi_vals = self.pi(
            pred_batch_size=pred_batch_size,
            return_means=return_means,
        )
        if return_means:
            return pi_vals.mean(axis=1).rename("mean_pi_zero")
        return pi_vals.mean(axis=-1)

    def cci(self, pred_batch_size=None, return_means=True, rescale=None):
        if return_means:
            real_div = self.realised_diversity(
                pred_batch_size=pred_batch_size, return_means=True
            )
            dark_div = self.dark_diversity_site(
                pred_batch_size=pred_batch_size, return_means=True, rescale=rescale
            )
            return np.log((real_div + 1.0) / (dark_div + 1.0)).rename("cci")

        real_div_draws = self.realised_diversity(
            pred_batch_size=pred_batch_size, return_means=False
        )
        dark_div_draws = self.dark_diversity_site(
            pred_batch_size=pred_batch_size, return_means=False, rescale=rescale
        )
        return np.log((real_div_draws + 1.0) / (dark_div_draws + 1.0))

    def derived_metrics(
        self, pred_batch_size=None, return_means=True, rescale=None
    ):
        if return_means:
            pot_div = self.potential_diversity(
                pred_batch_size=pred_batch_size, return_means=True, rescale=rescale
            )
            real_div = self.realised_diversity(
                pred_batch_size=pred_batch_size, return_means=True
            )
            dark_div = self.dark_diversity_site(
                pred_batch_size=pred_batch_size, return_means=True, rescale=rescale
            )
            deg_idx = self.degradation_index(
                pred_batch_size=pred_batch_size, return_means=True, rescale=rescale
            )
            mean_pi = self.mean_pi_zero(
                pred_batch_size=pred_batch_size, return_means=True
            )
            cci_val = self.cci(
                pred_batch_size=pred_batch_size, return_means=True, rescale=rescale
            )

            return pd.DataFrame(
                {
                    "potential_diversity": pot_div,
                    "realised_diversity": real_div,
                    "dark_diversity": dark_div,
                    "degradation_index": deg_idx,
                    "mean_pi_zero": mean_pi,
                    "cci": cci_val,
                },
                index=self.site_index,
            )

        return {
            "potential_diversity": self.potential_diversity(
                pred_batch_size=pred_batch_size, return_means=False, rescale=rescale
            ),
            "realised_diversity": self.realised_diversity(
                pred_batch_size=pred_batch_size, return_means=False
            ),
            "dark_diversity": self.dark_diversity_site(
                pred_batch_size=pred_batch_size, return_means=False, rescale=rescale
            ),
            "degradation_index": self.degradation_index(
                pred_batch_size=pred_batch_size, return_means=False, rescale=rescale
            ),
            "mean_pi_zero": self.mean_pi_zero(
                pred_batch_size=pred_batch_size, return_means=False
            ),
            "cci": self.cci(
                pred_batch_size=pred_batch_size, return_means=False, rescale=rescale
            ),
        }

    def po_intensity(
        self,
        x=None,
        bias=None,
        pred_batch_size=None,
        return_means=True,
    ):
        """
        Calculate predicted Poisson intensity rate lambda(s) from posterior parameter samples.

        Args:
            x (pandas.DataFrame or torch.Tensor, optional): Environmental covariates. Defaults to training bg_po / x_po.
            bias (pandas.DataFrame, Series, or torch.Tensor, optional): Sampling bias covariate V. Defaults to None.
            pred_batch_size (int, optional): Mini-batch evaluation chunk size.
            return_means (bool, optional): If True, returns posterior means DataFrame.

        Returns:
            pandas.DataFrame or numpy.ndarray: Predicted Poisson rate lambda(s).
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")

        samples = self.fit_result["samples"]
        if "alpha_po" not in samples:
            raise RuntimeError(
                "Model was not fitted with presence-only data (y_po is None)."
            )

        x_tensor = (
            self.x_bg_train_tensor
            if x is None and self.x_bg_train_tensor is not None
            else (self.x_po_train_tensor if x is None else x)
        )
        if isinstance(x_tensor, pd.DataFrame):
            x_tensor = torch.tensor(
                x_tensor.to_numpy(), dtype=torch.float32, device=samples["alpha_po"].device
            )

        alpha_po_s = samples["alpha_po"].squeeze()
        if alpha_po_s.dim() == 1:
            alpha_po_s = alpha_po_s[None, :]  # (n_samples, n_species)
        n_sites = x_tensor.shape[0]

        # Compute shared abiotic effect f(X, theta) -> (n_samples, n_sites, n_species)
        if self.model_type == "linear":
            beta_s = samples["beta"].squeeze()
            if beta_s.dim() == 2:
                beta_s = beta_s[None, :, :]
            env_effect = torch.einsum("ij,sjk->sik", x_tensor, beta_s)
        elif self.model_type == "gaussian":
            mu_s = samples["mu"].squeeze()
            tau = samples.get("tau", samples.get("gamma"))
            tau_s = tau.squeeze()
            if mu_s.dim() == 2:
                mu_s = mu_s[None, :, :]
                tau_s = tau_s[None, :, :]
            diff = x_tensor[None, :, :, None] - mu_s[:, None, :, :]
            env_effect = -torch.sum(tau_s[:, None, :, :] * diff**2, dim=2)
        elif self.model_type == "bnn":
            w1_s = samples["w1"].squeeze()
            b1_s = samples["b1"].squeeze()
            w2_s = samples["w2"].squeeze()
            b2_s = samples["b2"].squeeze()
            if w1_s.dim() == 2:
                w1_s = w1_s[None, :, :]
                b1_s = b1_s[None, :]
                w2_s = w2_s[None, :, :]
                b2_s = b2_s[None, :]
            hidden = torch.tanh(
                torch.einsum("ij,sjh->sih", x_tensor, w1_s) + b1_s[:, None, :]
            )
            env_effect = torch.einsum("sih,shk->sik", hidden, w2_s) + b2_s[:, None, :]
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

        log_lambda = alpha_po_s[:, None, :] + env_effect

        if bias is not None and "beta_bias" in samples:
            if isinstance(bias, (pd.DataFrame, pd.Series)):
                bias_tensor = torch.tensor(
                    bias.to_numpy().squeeze(),
                    dtype=torch.float32,
                    device=samples["alpha_po"].device,
                )
            else:
                bias_tensor = torch.tensor(
                    np.asarray(bias).squeeze(),
                    dtype=torch.float32,
                    device=samples["alpha_po"].device,
                )
            beta_b = samples["beta_bias"].squeeze()
            if beta_b.dim() == 1:
                beta_b = beta_b[None, :]
            if bias_tensor.dim() == 1:
                bias_effect = bias_tensor[None, :, None] * beta_b[:, None, :]
            else:
                bias_effect = torch.einsum("ij,sjk->sik", bias_tensor, beta_b)
            log_lambda = log_lambda + bias_effect

        rate_po = torch.exp(torch.clamp(log_lambda, -20.0, 20.0))
        rate_np = rate_po.detach().cpu().numpy()

        if return_means:
            mean_rate = rate_np.mean(axis=0)
            site_idx = getattr(x, "index", None)
            if site_idx is not None and len(site_idx) == n_sites:
                return pd.DataFrame(mean_rate, index=site_idx, columns=self.y_columns)
            return pd.DataFrame(mean_rate, columns=self.y_columns)

        return rate_np

    def samples(self):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        return self.fit_result["samples"]

    def alpha(self, return_means=True):
        return self.alpha_pa(return_means=return_means)

    def alpha_pa(self, return_means=True):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        if "alpha" not in self.fit_result["samples"]:
            raise RuntimeError("Model does not contain PA alpha parameter.")
        raw = self.fit_result["samples"]["alpha"].detach().cpu().numpy()
        if return_means:
            return pd.Series(
                raw.mean(axis=0).squeeze(),
                index=self.y_columns,
                name="alpha_pa",
            )
        return raw

    def alpha_po(self, return_means=True):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        if "alpha_po" not in self.fit_result["samples"]:
            raise RuntimeError("Model does not contain PO alpha_po parameter.")
        raw = self.fit_result["samples"]["alpha_po"].detach().cpu().numpy()
        if return_means:
            return pd.Series(
                raw.mean(axis=0).squeeze(),
                index=self.y_columns,
                name="alpha_po",
            )
        return raw

    def beta(self, return_means=True):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        if "beta" not in self.fit_result["samples"]:
            raise RuntimeError("Model does not contain linear beta parameters.")
        raw = self.fit_result["samples"]["beta"].detach().cpu().numpy()
        if return_means:
            mean_mat = raw.mean(axis=0).squeeze()
            if mean_mat.ndim == 1:
                mean_mat = mean_mat.reshape(-1, len(self.y_columns))
            return pd.DataFrame(
                mean_mat, index=self.x_columns, columns=self.y_columns
            )
        return raw

    def beta_bias(self, return_means=True):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        if "beta_bias" not in self.fit_result["samples"]:
            raise RuntimeError("Model does not contain beta_bias parameters.")
        raw = self.fit_result["samples"]["beta_bias"].detach().cpu().numpy()
        if return_means:
            mean_mat = raw.mean(axis=0).squeeze()
            if mean_mat.ndim == 1:
                mean_mat = mean_mat.reshape(-1, len(self.y_columns))
            return pd.DataFrame(
                mean_mat, index=self.bias_columns, columns=self.y_columns
            )
        return raw

    def mu(self, return_means=True):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        if "mu" not in self.fit_result["samples"]:
            raise RuntimeError("Model does not contain gaussian mu parameters.")
        raw = self.fit_result["samples"]["mu"].detach().cpu().numpy()
        if return_means:
            mean_mat = raw.mean(axis=0).squeeze()
            if mean_mat.ndim == 1:
                mean_mat = mean_mat.reshape(-1, len(self.y_columns))
            return pd.DataFrame(
                mean_mat, index=self.x_columns, columns=self.y_columns
            )
        return raw

    def tau(self, return_means=True):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        samples = self.fit_result["samples"]
        tau_key = "tau" if "tau" in samples else "gamma"
        if tau_key not in samples:
            raise RuntimeError("Model does not contain gaussian tau parameters.")
        raw = samples[tau_key].detach().cpu().numpy()
        if return_means:
            mean_mat = raw.mean(axis=0).squeeze()
            if mean_mat.ndim == 1:
                mean_mat = mean_mat.reshape(-1, len(self.y_columns))
            return pd.DataFrame(
                mean_mat, index=self.x_columns, columns=self.y_columns
            )
        return raw

    def w1(self, return_means=True):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        raw = self.fit_result["samples"]["w1"].detach().cpu().numpy()
        if return_means:
            mean_mat = raw.mean(axis=0).squeeze()
            return pd.DataFrame(mean_mat, index=self.x_columns)
        return raw

    def b1(self, return_means=True):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        raw = self.fit_result["samples"]["b1"].detach().cpu().numpy()
        if return_means:
            mean_vec = raw.mean(axis=0).squeeze()
            return pd.Series(mean_vec)
        return raw

    def w2(self, return_means=True):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        raw = self.fit_result["samples"]["w2"].detach().cpu().numpy()
        if return_means:
            mean_mat = raw.mean(axis=0).squeeze()
            return pd.DataFrame(mean_mat, columns=self.y_columns)
        return raw

    def b2(self, return_means=True):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        raw = self.fit_result["samples"]["b2"].detach().cpu().numpy()
        if return_means:
            return pd.Series(
                raw.mean(axis=0).squeeze(), index=self.y_columns, name="b2"
            )
        return raw

    def abiotic_parameters(self, return_means=True):
        if self.model_type == "linear":
            return {
                "alpha": self.alpha(return_means=return_means),
                "beta": self.beta(return_means=return_means),
            }
        elif self.model_type == "gaussian":
            return {
                "alpha": self.alpha(return_means=return_means),
                "mu": self.mu(return_means=return_means),
                "tau": self.tau(return_means=return_means),
            }
        elif self.model_type == "bnn":
            return {
                "w1": self.w1(return_means=return_means),
                "b1": self.b1(return_means=return_means),
                "w2": self.w2(return_means=return_means),
                "b2": self.b2(return_means=return_means),
            }
        return {}

    def p_pool_parameters(self, return_means=True):
        return self.abiotic_parameters(return_means=return_means)

    def gamma_zero(self, return_means=True):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        if "gamma_zero" not in self.fit_result["samples"]:
            raise RuntimeError("Model does not contain gamma_zero disruption parameters.")
        raw = self.fit_result["samples"]["gamma_zero"].detach().cpu().numpy()
        if return_means:
            return pd.Series(
                raw.mean(axis=0).squeeze(),
                index=self.y_columns,
                name="gamma_zero",
            )
        return raw

    def w(self, return_means=True):
        return self.w_i(return_means=return_means)

    def w_i(self, return_means=True):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        if "W" not in self.fit_result["samples"]:
            raise RuntimeError("Model does not contain W disruption scores.")
        raw = self.fit_result["samples"]["W"].detach().cpu().numpy()
        if return_means:
            mean_mat = raw.mean(axis=0).squeeze()
            if mean_mat.ndim == 1:
                mean_mat = mean_mat.reshape(-1, self.num_factors)
            return pd.DataFrame(
                mean_mat,
                index=self.site_index,
                columns=[f"w_{k+1}" for k in range(self.num_factors)],
            )
        return raw

    def z(self, return_means=True):
        return self.z_j(return_means=return_means)

    def z_j(self, return_means=True):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        if "Z" not in self.fit_result["samples"]:
            raise RuntimeError("Model does not contain Z disruption loadings.")
        raw = self.fit_result["samples"]["Z"].detach().cpu().numpy()
        if return_means:
            mean_mat = raw.mean(axis=0).squeeze()
            if mean_mat.ndim == 1:
                mean_mat = mean_mat.reshape(-1, self.num_factors)
            return pd.DataFrame(
                mean_mat,
                index=self.y_columns,
                columns=[f"z_{k+1}" for k in range(self.num_factors)],
            )
        return raw

    def disruption_parameters(self, return_means=True):
        return {
            "gamma_zero": self.gamma_zero(return_means=return_means),
            "w_i": self.w_i(return_means=return_means),
            "z_j": self.z_j(return_means=return_means),
        }

    def pi_export(
        self, dir_path=".", prefix="", return_means=True, **to_csv_kwargs
    ):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")

        os.makedirs(os.path.abspath(dir_path), exist_ok=True)
        paths = {}

        gz = self.gamma_zero(return_means=return_means)
        gz_path = os.path.join(dir_path, f"{prefix}gamma_zero.csv")
        gz.to_csv(gz_path, **to_csv_kwargs)
        paths["gamma_zero"] = os.path.abspath(gz_path)

        if self.num_factors > 0:
            w_df = self.w_i(return_means=return_means)
            w_path = os.path.join(dir_path, f"{prefix}w_i.csv")
            w_df.to_csv(w_path, **to_csv_kwargs)
            paths["w_i"] = os.path.abspath(w_path)

            z_df = self.z_j(return_means=return_means)
            z_path = os.path.join(dir_path, f"{prefix}z_j.csv")
            z_df.to_csv(z_path, **to_csv_kwargs)
            paths["z_j"] = os.path.abspath(z_path)

        print(
            f"pi_export: Successfully exported disruption parameters to '{os.path.abspath(dir_path)}'."
        )
        return paths

    disruption_export = pi_export

    def p_pool_export(
        self, dir_path=".", prefix="", return_means=True, **to_csv_kwargs
    ):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")

        os.makedirs(os.path.abspath(dir_path), exist_ok=True)
        paths = {}

        if self.model_type == "linear":
            alpha_obj = self.alpha(return_means=return_means)
            alpha_path = os.path.join(dir_path, f"{prefix}alpha.csv")
            alpha_obj.to_csv(alpha_path, **to_csv_kwargs)
            paths["alpha"] = os.path.abspath(alpha_path)

            beta_df = self.beta(return_means=return_means)
            beta_path = os.path.join(dir_path, f"{prefix}beta.csv")
            beta_df.to_csv(beta_path, **to_csv_kwargs)
            paths["beta"] = os.path.abspath(beta_path)

        elif self.model_type == "gaussian":
            alpha_obj = self.alpha(return_means=return_means)
            alpha_path = os.path.join(dir_path, f"{prefix}alpha.csv")
            alpha_obj.to_csv(alpha_path, **to_csv_kwargs)
            paths["alpha"] = os.path.abspath(alpha_path)

            mu_df = self.mu(return_means=return_means)
            mu_path = os.path.join(dir_path, f"{prefix}mu.csv")
            mu_df.to_csv(mu_path, **to_csv_kwargs)
            paths["mu"] = os.path.abspath(mu_path)

            tau_df = self.tau(return_means=return_means)
            tau_path = os.path.join(dir_path, f"{prefix}tau.csv")
            tau_df.to_csv(tau_path, **to_csv_kwargs)
            paths["tau"] = os.path.abspath(tau_path)

        elif self.model_type == "bnn":
            w1_mat = self.w1(return_means=return_means)
            w1_path = os.path.join(dir_path, f"{prefix}w1.csv")
            pd.DataFrame(w1_mat, index=self.x_columns).to_csv(
                w1_path, **to_csv_kwargs
            )
            paths["w1"] = os.path.abspath(w1_path)

            b1_vec = self.b1(return_means=return_means)
            b1_path = os.path.join(dir_path, f"{prefix}b1.csv")
            pd.Series(b1_vec).to_csv(b1_path, **to_csv_kwargs)
            paths["b1"] = os.path.abspath(b1_path)

            w2_mat = self.w2(return_means=return_means)
            w2_path = os.path.join(dir_path, f"{prefix}w2.csv")
            pd.DataFrame(w2_mat, columns=self.y_columns).to_csv(
                w2_path, **to_csv_kwargs
            )
            paths["w2"] = os.path.abspath(w2_path)

            b2_obj = self.b2(return_means=return_means)
            b2_path = os.path.join(dir_path, f"{prefix}b2.csv")
            b2_obj.to_csv(b2_path, **to_csv_kwargs)
            paths["b2"] = os.path.abspath(b2_path)

        print(
            f"p_pool_export: Successfully exported p_pool ({self.model_type}) parameters to '{os.path.abspath(dir_path)}'."
        )
        return paths

    def compute_p_pool_from_rasters(
        self,
        x_tif_paths,
        out_dir=".",
        species=None,
        block_size=1024,
        return_means=True,
        **kwargs,
    ):
        """
        Compute fundamental abiotic suitability rasters (P_pool) directly from environmental
        GeoTIFF files using this fitted model's parameters in streaming windowed blocks.
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        params = self.abiotic_parameters(return_means=return_means)
        return compute_p_pool_from_rasters(
            x_tif_paths=x_tif_paths,
            csv_dir=params,
            out_dir=out_dir,
            model_type=self.model_type,
            y_type=self.y_type,
            species=species,
            block_size=block_size,
            **kwargs,
        )



def compute_bid3m(
    y_pa=None,
    x_pa=None,
    y_po=None,
    x_po=None,
    bias_po=None,
    bg_po=None,
    model_type="gaussian",
    num_factors=1,
    method="svi",
    cuda=False,
    include_latent=True,
    return_means=True,
    batch_size=None,
    pred_batch_size=None,
    categorical_cols=None,
    rescale=None,
    y=None,
    x=None,
    po_weights=None,
    x_bias=None,
    **kwargs,
):
    """
    Convenience functional wrapper to fit a BID3M model and return species occurrence
    or fundamental pool predictions.
    """
    num_factors = int(num_factors)
    if batch_size is not None:
        batch_size = int(batch_size)
    if pred_batch_size is not None:
        pred_batch_size = int(pred_batch_size)

    for key in [
        "hidden_size",
        "num_iterations",
        "num_samples",
        "warmup_steps",
        "num_chains",
    ]:
        if key in kwargs and kwargs[key] is not None:
            kwargs[key] = int(kwargs[key])

    model = BID3M(
        model_type=model_type,
        num_factors=num_factors,
        method=method,
        cuda=cuda,
        **kwargs,
    )

    model.fit(
        y_pa=y_pa,
        x_pa=x_pa,
        y_po=y_po,
        x_po=x_po,
        bias_po=bias_po,
        bg_po=bg_po,
        categorical_cols=categorical_cols,
        batch_size=batch_size,
        y=y,
        x=x,
        po_weights=po_weights,
        x_bias=x_bias,
    )

    if include_latent:
        return model.distribution(
            pred_batch_size=pred_batch_size,
            return_means=return_means,
        )
    else:
        return model.pool(
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            rescale=rescale,
        )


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

    import glob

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
                    window = Window(col_off=0, row_off=row_start, width=width, height=row_height)

                    chunk = np.empty((n_env, row_height, width), dtype=np.float32)
                    if is_multiband:
                        src_list[0].read(window=window, out=chunk)
                    else:
                        for m, s in enumerate(src_list):
                            s.read(1, window=window, out=chunk[m])

                    nodata_mask = np.zeros((row_height, width), dtype=bool)
                    if input_nodata is not None and not np.isnan(input_nodata):
                        for m in range(n_env):
                            nodata_mask |= (chunk[m] == input_nodata)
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
                            eta = np.full((row_height, width), alpha_j, dtype=np.float32)
                        for m in range(n_env):
                            diff = chunk[m] - mu_j[m]
                            eta -= tau_j[m] * (diff**2)

                    elif model_type == "bnn":
                        X_flat = chunk.reshape(n_env, -1).T
                        hidden_flat = np.tanh(X_flat @ w1_mat + b1_vec)
                        eta = (hidden_flat @ w2_j + b2_j).reshape(row_height, width)

                    if rescale == "nsi":
                        if model_type != "gaussian":
                            raise ValueError("rescale='nsi' is only supported for model_type='gaussian'")
                        p_pool_mat = np.exp(np.clip(eta, -50.0, 50.0))
                    elif y_type == "presence_absence":
                        p_pool_mat = 1.0 - np.exp(-np.exp(np.clip(eta, -50.0, 50.0)))
                    else:
                        p_pool_mat = np.exp(np.clip(eta, -50.0, 50.0))

                    p_pool_mat[nodata_mask] = out_nodata
                    dst.write(p_pool_mat.astype(dtype), 1, window=window)

                    if not silent and num_blocks > 5 and ((block_idx + 1) % max(1, num_blocks // 5) == 0 or block_idx + 1 == num_blocks):
                        pct = (block_idx + 1) * 100 // num_blocks
                        print(f"  {sp_name}: {pct}% complete (block {block_idx + 1}/{num_blocks})", flush=True)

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
