"""
Degradation-ZIB: Zero-Inflated Bernoulli Joint Species Distribution Model (ZIB-JSDM)

This module implements the ZIB-JSDM using Bayesian Probabilistic Matrix Factorisation in Pyro/PyTorch.
The model disentangles fundamental abiotic suitability (Process 1) from anthropogenic disruption and hostility (Process 2)
to calculate realized species occurrence (Process 3) and derive key habitat degradation metrics:
- Disruption Severity / Site Hostility (mean_pi_zero)
- Potential Diversity (sum P_pool)
- Realised Diversity (sum P_realised)
- Dark Diversity (sum P_dark = P_pool * pi_zero)
- Community Completeness Index (CCI)
- Degradation Index (Dark Diversity / Potential Diversity)

Mathematical Formulation:
-------------------------
1. Process 1 (Fundamental Abiotic Suitability, P_pool):
   Models abiotic niche via asymmetric Complementary Log-Log (cloglog) link function:
       P_pool,ij = 1 - exp(-exp(eta_pool,ij))

   Response options for eta_pool,ij:
   - Linear:   eta_pool,ij = alpha_j + X_i * beta_j
   - Gaussian: eta_pool,ij = alpha_j - sum_m tau_mj * (X_im - mu_mj)^2
   - BNN:      eta_pool,ij = tanh(X_i * w1 + b1) * w2 + b2

2. Process 2 (Disruption Gate, pi_zero):
   Models anthropogenic exclusion using logistic link function:
       pi_zero,ij = 1 / (1 + exp(-(gamma_zero,j + w_i^T * z_j)))
   where gamma_zero,j is species baseline hostility, w_i is site disruption vector, and z_j is species sensitivity loading.

3. Process 3 (Realised Occurrence, P_realised):
       P_realised,ij = P_pool,ij * (1 - pi_zero,ij)
   The disruption gate pi_zero acts as an absolute mathematical veto over abiotic suitability.
"""

import torch
import pyro
import pyro.distributions as dist
import numpy as np
import pandas as pd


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
    # Step 1: Alias handling for Gaussian precision parameter (tau vs gamma)
    if tau is None and gamma is not None:
        tau = gamma

    # Step 2: Extract Pandas metadata (site indices and species column labels) for preserving DataFrame outputs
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

    # Step 3: Compute the linear predictor matrix eta_pool if not explicitly provided
    if eta_pool is None:
        if X is None:
            raise ValueError("Must provide either eta_pool or X and model parameters.")

        # Convert Pandas environmental predictors X to raw numpy array or keep as Tensor
        if isinstance(X, (pd.DataFrame, pd.Series)):
            X_val = X.to_numpy()
        else:
            X_val = X

        # --- Option A: Linear Response Model ---
        # Mathematical equation: eta_pool,ij = alpha_j + X_i * beta_j
        if model_type == "linear":
            if alpha is None or beta is None:
                raise ValueError("linear model requires alpha and beta.")
            alpha_val = alpha.to_numpy() if hasattr(alpha, "to_numpy") else alpha
            beta_val = beta.to_numpy() if hasattr(beta, "to_numpy") else beta

            # Execute tensor operations supporting both point estimates and posterior sample arrays
            if isinstance(X_val, torch.Tensor) and isinstance(beta_val, torch.Tensor):
                alpha_s = alpha_val.squeeze(1) if alpha_val.dim() == 3 else alpha_val
                beta_s = beta_val.squeeze(1) if beta_val.dim() == 4 else beta_val
                if X_val.dim() == 2 and beta_s.dim() == 3:  # 3D posterior draws: (samples, n_env, n_species)
                    eta_pool = alpha_s[:, None, :] + torch.einsum(
                        "ij,sjk->sik", X_val, beta_s
                    )
                else:  # 2D point estimate matrix multiplication: (n_sites, n_env) @ (n_env, n_species)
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

        # --- Option B: Quadratic Gaussian Unimodal Response Model ---
        # Mathematical equation: eta_pool,ij = alpha_j - sum_m(tau_mj * (X_im - mu_mj)^2)
        # where mu represents environmental optima and tau represents niche precision/strength (> 0)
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

                if X_val.dim() == 2 and mu_s.dim() == 3:  # 3D posterior draws broadcast
                    diff = X_val[None, :, :, None] - mu_s[:, None, :, :]
                    env_effect = -torch.sum(tau_s[:, None, :, :] * diff**2, dim=2)
                    eta_pool = alpha_s[:, None, :] + env_effect
                else:  # Point estimates broadcasting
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

        # --- Option C: Bayesian Neural Network Response Model ---
        # Mathematical equation: eta_pool,ij = tanh(X_i * w1 + b1) * w2 + b2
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

    # Step 4: Apply the biological link function to derive P_pool probabilities or Poisson rates
    if y_type == "presence_absence":
        # Asymmetric Complementary Log-Log link function:
        # P_pool,ij = 1 - exp(-exp(eta_pool,ij))
        # Note: eta_pool is clamped to 15.0 for numerical precision and avoiding exp() overflow
        if isinstance(eta_pool, torch.Tensor):
            eta_clamped = torch.clamp(eta_pool, max=15.0)
            res = -torch.expm1(-torch.exp(eta_clamped))
            res = torch.clamp(res, min=1e-7, max=1.0 - 1e-7)
        else:
            eta_clamped = np.minimum(eta_pool, 15.0)
            res = 1.0 - np.exp(-np.exp(eta_clamped))
    elif y_type == "count":
        # Exponential link function for Poisson rate: lambda_pool,ij = exp(eta_pool,ij)
        if isinstance(eta_pool, torch.Tensor):
            res = torch.exp(torch.clamp(eta_pool, -20.0, 20.0))
        else:
            res = np.exp(np.clip(eta_pool, -20.0, 20.0))
    else:
        raise ValueError("y_type must be 'presence_absence' or 'count'")

    # Step 5: Wrap result into pandas DataFrame if original inputs possessed index and column metadata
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
        Models anthropogenic exclusion and site hostility using species baseline hostility (gamma_zero,j),
        latent site disruption vector (w_i), and species sensitivity loadings (z_j) via a logistic link function:
            logit_pi_zero,ij = gamma_zero,j + w_i^T * z_j
            pi_zero,ij = 1 / (1 + exp(-logit_pi_zero,ij))

    Can be called either with precomputed `logit_pi_zero`:
        pi_zero(logit_pi_zero)

    Or with intercept gamma_zero and optional latent factors W and Z:
        pi_zero(gamma_zero=gamma_zero, W=W, Z=Z)

    Args:
        logit_pi_zero (torch.Tensor, numpy.ndarray, or pandas.DataFrame, optional): Precomputed logit hostilities
            of shape (n_sites, n_species) or 3D sample array (samples, n_sites, n_species).
        gamma_zero (torch.Tensor, numpy.ndarray, or pandas.Series, optional): Species baseline hostility intercepts
            of shape (n_species,).
        W (torch.Tensor, numpy.ndarray, or pandas.DataFrame, optional): Site latent disruption scores
            of shape (n_sites, num_factors).
        Z (torch.Tensor, numpy.ndarray, or pandas.DataFrame, optional): Species disruption factor loadings
            of shape (n_species, num_factors).

    Returns:
        torch.Tensor, numpy.ndarray, or pandas.DataFrame: Disruption gate probabilities (0.0 to 1.0) representing
        raw site hostility or human exclusion gate scores. Output shape: (n_sites, n_species) or 3D sample array.

    Raises:
        ValueError: If neither `logit_pi_zero` nor `gamma_zero` is provided.
    """
    # Step 1: Extract Pandas index metadata (site index from W and species columns from Z)
    w_index = None
    z_index = None
    if isinstance(W, pd.DataFrame):
        w_index = W.index
    if isinstance(Z, pd.DataFrame):
        z_index = Z.index

    # Step 2: Standardise Pandas inputs to numpy arrays or torch tensors
    if hasattr(gamma_zero, "to_numpy"):
        gamma_zero = gamma_zero.to_numpy()
    if hasattr(W, "to_numpy"):
        W = W.to_numpy()
    if hasattr(Z, "to_numpy"):
        Z = Z.to_numpy()

    # Step 3: Compute the disruption logit: logit_pi_zero = gamma_zero + W @ Z.T
    if logit_pi_zero is None:
        if gamma_zero is None:
            raise ValueError("Must provide either logit_pi_zero or gamma_zero.")

        # Reshape baseline hostility intercept gamma_zero for proper 2D/3D broadcasting
        if isinstance(gamma_zero, torch.Tensor):
            gamma_s = gamma_zero.squeeze(1) if gamma_zero.dim() == 3 else gamma_zero
            logit_pi_zero = gamma_s if gamma_s.dim() != 2 else gamma_s[:, None, :]
        else:
            gamma_arr = np.asarray(gamma_zero)
            logit_pi_zero = gamma_arr if gamma_arr.ndim == 2 else gamma_arr[None, :]

        # Add latent site-species disruption matrix product: w_i^T * z_j
        if W is not None and Z is not None:
            if isinstance(W, torch.Tensor) and isinstance(Z, torch.Tensor):
                W_s = W.squeeze(1) if W.dim() == 4 else W
                Z_s = Z.squeeze(1) if Z.dim() == 4 else Z

                if (
                    W_s.dim() == 3 and Z_s.dim() == 3
                ):  # 3D posterior samples: W[samples, sites, factors], Z[samples, species, factors]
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

    # Step 4: Apply logistic link function (sigmoid) with clamping to [-15, 15] for numerical stability
    if isinstance(logit_pi_zero, torch.Tensor):
        clamped = torch.clamp(logit_pi_zero, min=-15.0, max=15.0)
        res = torch.sigmoid(clamped)
    else:
        clamped = np.clip(logit_pi_zero, -15.0, 15.0)
        res = 1.0 / (1.0 + np.exp(-clamped))

    # Step 5: Format as Pandas DataFrame if site and species labels exist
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
        The disruption gate pi_zero acts as an absolute mathematical veto over abiotic suitability.

    Args:
        eta_pool (torch.Tensor): Linear predictor tensor for fundamental abiotic suitability.
        logit_pi_zero (torch.Tensor, optional): Logit tensor for anthropogenic disruption gate.
        y_type (str, optional): Observation response type ("presence_absence" or "count"). Defaults to "presence_absence".

    Returns:
        pyro.distributions.Distribution: Pyro distribution object (Bernoulli, Poisson, or ZeroInflatedPoisson).

    Raises:
        ValueError: If `y_type` is not 'presence_absence' or 'count'.
    """
    # 1. Compute fundamental abiotic suitability P_pool
    probs_pool = p_pool(eta_pool=eta_pool, y_type=y_type)

    if y_type == "presence_absence":
        if logit_pi_zero is not None:
            # 2. Compute disruption probability pi_zero and couple with P_pool:
            # P_realised = P_pool * (1 - pi_zero)
            pz = pi_zero(logit_pi_zero=logit_pi_zero)
            probs = probs_pool * (1.0 - pz)
            probs = torch.clamp(probs, min=1e-7, max=1.0 - 1e-7)
        else:
            probs = probs_pool
        return dist.Bernoulli(probs=probs)

    elif y_type == "count":
        if logit_pi_zero is not None:
            # For count data: Zero-Inflated Poisson likelihood with gate = pi_zero, rate = lambda_pool
            pz = pi_zero(logit_pi_zero=logit_pi_zero)
            return dist.ZeroInflatedPoisson(gate=pz, rate=probs_pool)
        else:
            return dist.Poisson(rate=probs_pool)
    else:
        raise ValueError("y_type must be 'presence_absence' or 'count'")


def linear_model(X, Y, num_factors, y_type="presence_absence", batch_size=None):
    """
    Linear response model on the cloglog scale with latent disruption gate.

    Process 1: eta_pool,ij = alpha_j + X_i * beta_j
    Process 2: logit_pi_zero,ij = gamma_zero,j + w_i^T * z_j
    Likelihood: P_realised,ij = P_pool,ij * (1 - pi_zero,ij)

    Args:
        X (torch.Tensor): Processed environmental feature tensor of shape (n_sites, n_env).
        Y (torch.Tensor): Observed species presence/absence or count tensor of shape (n_sites, n_species).
        num_factors (int): Number of latent disruption factors (w_i * z_j matrix factorisation).
        y_type (str, optional): Data likelihood type ("presence_absence" or "count"). Defaults to "presence_absence".
        batch_size (int, optional): Mini-batch size for site subsampling plate. Defaults to None.
    """
    num_factors = int(num_factors)
    if batch_size is not None:
        batch_size = int(batch_size)

    device = X.device
    n_sites, n_species = Y.shape
    n_env = X.shape[1]

    # Step 1: Sample abiotic baseline suitability prior alpha_j ~ Normal(0, 1) per species
    alpha = pyro.sample(
        "alpha",
        dist.Normal(
            torch.zeros(n_species, device=device),
            torch.ones(n_species, device=device),
        ).to_event(1),
    )

    # Step 2: Sample abiotic slope prior beta_mj ~ Normal(0, 1) per environmental feature and species
    beta = pyro.sample(
        "beta",
        dist.Normal(
            torch.zeros(n_env, n_species, device=device),
            torch.ones(n_env, n_species, device=device),
        ).to_event(2),
    )

    # Step 3: Sample baseline species hostility prior gamma_zero,j ~ Normal(0, 1) per species
    gamma_zero = pyro.sample(
        "gamma_zero",
        dist.Normal(
            torch.zeros(n_species, device=device),
            torch.ones(n_species, device=device),
        ).to_event(1),
    )

    # Step 4: Sample species disruption factor loadings Z_jk ~ Normal(0, 1) for num_factors
    Z = None
    if num_factors > 0:
        Z = pyro.sample(
            "Z",
            dist.Normal(
                torch.zeros(n_species, num_factors, device=device),
                torch.ones(n_species, num_factors, device=device),
            ).to_event(2),
        )

    # Step 5: Declare site plate with optional mini-batching
    with pyro.plate("sites", n_sites, subsample_size=batch_size) as ind:
        X_batch = X[ind]
        Y_batch = Y[ind]

        # Step 6: Compute linear environmental response eta_pool,ij = alpha_j + X_i * beta_j
        eta_pool_batch = alpha + torch.matmul(X_batch, beta)

        # Step 7: Sample latent site disruption vector w_ik ~ Normal(0, 1) per site
        if num_factors > 0:
            W_batch = pyro.sample(
                "W",
                dist.Normal(
                    torch.zeros(num_factors, device=device),
                    torch.ones(num_factors, device=device),
                ).to_event(1),
            )
            # Step 8: Compute disruption logit: logit_pi_zero = gamma_zero + w_i * Z^T
            logit_pi_zero_batch = gamma_zero + torch.matmul(
                W_batch, Z.transpose(-1, -2)
            )
        else:
            logit_pi_zero_batch = gamma_zero

        # Step 9: Condition observed presence/absence matrix Y on the ZIB likelihood distribution
        pyro.sample(
            "obs",
            observation_dist(eta_pool_batch, logit_pi_zero_batch, y_type).to_event(1),
            obs=Y_batch,
        )


def gaussian(X, Y, num_factors, y_type="presence_absence", batch_size=None):
    """
    Quadratic Gaussian niche response model with latent disruption gate.

    Process 1: eta_pool,ij = alpha_j - sum_m tau_mj * (X_im - mu_mj)^2
               where mu represents environmental optima and tau represents niche precision (> 0)
    Process 2: logit_pi_zero,ij = gamma_zero,j + w_i^T * z_j
    Likelihood: P_realised,ij = P_pool,ij * (1 - pi_zero,ij)

    Args:
        X (torch.Tensor): Processed environmental feature tensor of shape (n_sites, n_env).
        Y (torch.Tensor): Observed species presence/absence or count tensor of shape (n_sites, n_species).
        num_factors (int): Number of latent disruption factors (w_i * z_j matrix factorisation).
        y_type (str, optional): Data likelihood type ("presence_absence" or "count"). Defaults to "presence_absence".
        batch_size (int, optional): Mini-batch size for site subsampling plate. Defaults to None.
    """
    num_factors = int(num_factors)
    if batch_size is not None:
        batch_size = int(batch_size)

    device = X.device
    n_sites, n_species = Y.shape
    n_env = X.shape[1]

    # Step 1: Sample baseline max suitability prior alpha_j ~ Normal(0, 1) per species
    alpha = pyro.sample(
        "alpha",
        dist.Normal(
            torch.zeros(n_species, device=device),
            torch.ones(n_species, device=device),
        ).to_event(1),
    )

    # Step 2: Sample species-specific environmental optimum mu_mj ~ Normal(0, 1)
    mu = pyro.sample(
        "mu",
        dist.Normal(
            torch.zeros(n_env, n_species, device=device),
            torch.ones(n_env, n_species, device=device),
        ).to_event(2),
    )

    # Step 3: Sample positive niche precision / inverse width tau_mj ~ LogNormal(0, 1)
    tau = pyro.sample(
        "tau",
        dist.LogNormal(
            torch.zeros(n_env, n_species, device=device),
            torch.ones(n_env, n_species, device=device),
        ).to_event(2),
    )

    # Step 4: Sample baseline species hostility prior gamma_zero,j ~ Normal(0, 1)
    gamma_zero = pyro.sample(
        "gamma_zero",
        dist.Normal(
            torch.zeros(n_species, device=device),
            torch.ones(n_species, device=device),
        ).to_event(1),
    )

    # Step 5: Sample species disruption factor loadings Z_jk ~ Normal(0, 1)
    Z = None
    if num_factors > 0:
        Z = pyro.sample(
            "Z",
            dist.Normal(
                torch.zeros(n_species, num_factors, device=device),
                torch.ones(n_species, num_factors, device=device),
            ).to_event(2),
        )

    # Step 6: Site plate for mini-batching or full site evaluation
    with pyro.plate("sites", n_sites, subsample_size=batch_size) as ind:
        X_batch = X[ind]
        Y_batch = Y[ind]

        # Step 7: Compute quadratic Gaussian environmental effect: - sum_m tau_mj * (X_im - mu_mj)^2
        diff = X_batch[..., None] - mu[..., None, :, :]
        env_effect = -torch.sum(tau[..., None, :, :] * diff**2, dim=-2)

        # Fundamental linear predictor
        eta_pool_batch = alpha + env_effect

        # Step 8: Sample site disruption scores w_ik ~ Normal(0, 1)
        if num_factors > 0:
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

        # Step 9: Condition observed matrix Y on observation likelihood
        pyro.sample(
            "obs",
            observation_dist(eta_pool_batch, logit_pi_zero_batch, y_type).to_event(1),
            obs=Y_batch,
        )


def bnn_model(
    X, Y, num_factors=1, y_type="presence_absence", hidden_size=10, batch_size=None
):
    """
    Bayesian Neural Network response model with latent disruption gate.

    Process 1: eta_pool,ij = tanh(X_i * w1 + b1) * w2 + b2
    Process 2: logit_pi_zero,ij = gamma_zero,j + w_i^T * z_j
    Likelihood: P_realised,ij = P_pool,ij * (1 - pi_zero,ij)

    Args:
        X (torch.Tensor): Processed environmental feature tensor of shape (n_sites, n_env).
        Y (torch.Tensor): Observed species presence/absence or count tensor of shape (n_sites, n_species).
        num_factors (int, optional): Number of latent disruption factors. Defaults to 1.
        y_type (str, optional): Data likelihood type ("presence_absence" or "count"). Defaults to "presence_absence".
        hidden_size (int, optional): Number of hidden units in BNN layer 1. Defaults to 10.
        batch_size (int, optional): Mini-batch size for site subsampling plate. Defaults to None.
    """
    num_factors = int(num_factors)
    hidden_size = int(hidden_size)
    if batch_size is not None:
        batch_size = int(batch_size)

    device = X.device
    n_sites, n_species = Y.shape
    n_env = X.shape[1]

    # Step 1: Sample BNN input layer weights w1 ~ Normal(0, 1) and bias b1 ~ Normal(0, 1)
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

    # Step 2: Sample BNN hidden output weights w2 ~ Normal(0, 1) and species bias b2 ~ Normal(0, 1)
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

    # Step 3: Sample disruption parameters (baseline hostility gamma_zero and loadings Z)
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

    # Step 4: Site plate for mini-batching or full site evaluation
    with pyro.plate("sites", n_sites, subsample_size=batch_size) as ind:
        X_batch = X[ind]
        Y_batch = Y[ind]

        # Step 5: BNN Forward pass: hidden = tanh(X * w1 + b1), eta_pool = hidden * w2 + b2
        hidden = torch.tanh(X_batch @ w1 + b1)
        eta_pool_batch = hidden @ w2 + b2

        # Step 6: Sample latent site disruption vector W_batch
        if num_factors > 0:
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

        # Step 7: Condition observed matrix Y on ZIB observation distribution
        pyro.sample(
            "obs",
            observation_dist(eta_pool_batch, logit_pi_zero_batch, y_type).to_event(1),
            obs=Y_batch,
        )


def fit_svi(
    model,
    y,
    x,
    num_factors,
    y_type,
    lr=0.01,
    num_iterations=2500,
    num_samples=1000,
    cuda=False,
    batch_size=None,
    **kwargs,
):
    """
    Fit the ZIB-JSDM model using Stochastic Variational Inference (SVI).

    Inference Workflow:
      1. Define AutoNormal variational guide over latent parameters.
      2. Configure Adam optimizer and Trace_ELBO loss.
      3. Run optimization loop over specified SVI iterations.
      4. Assess convergence via relative ELBO loss change.
      5. Draw posterior draws using Pyro Predictive.

    Args:
        model (callable): Pyro generative model function (linear_model, gaussian, or bnn_model).
        y (torch.Tensor): Species response matrix tensor of shape (n_sites, n_species).
        x (torch.Tensor): Environmental predictor tensor of shape (n_sites, n_env).
        num_factors (int): Number of latent disruption factors.
        y_type (str): Response type ("presence_absence" or "count").
        lr (float, optional): Learning rate for Adam optimizer. Defaults to 0.01.
        num_iterations (int, optional): Number of SVI optimization iterations. Defaults to 2500.
        num_samples (int, optional): Number of posterior parameter draws to sample. Defaults to 1000.
        cuda (bool, optional): Whether to use GPU execution. Defaults to False.
        batch_size (int, optional): Mini-batch size for SVI site subsampling. Defaults to None.
        **kwargs: Extra keyword arguments passed to the model function.

    Returns:
        dict: Fitting results dictionary containing:
            - "method": Inference method string ("svi").
            - "guide": Trained Pyro AutoNormal guide.
            - "losses": List of ELBO loss values per iteration.
            - "samples": Dictionary of posterior parameter sample tensors (num_samples draws).
    """
    from pyro.infer import SVI, Trace_ELBO, Predictive
    from pyro.infer.autoguide import AutoNormal
    from pyro.optim import Adam

    num_factors = int(num_factors)
    num_iterations = int(num_iterations)
    num_samples = int(num_samples)
    if batch_size is not None:
        batch_size = int(batch_size)

    # Step 1: Plate factory for handling site mini-batches in AutoNormal guide
    def create_plates(*args, **kwargs):
        y_data = args[1]
        n_sites = y_data.shape[0]
        batch_size_val = kwargs.get("batch_size", None)
        return pyro.plate("sites", n_sites, subsample_size=batch_size_val)

    # Step 2: Clear parameter store and build mean-field AutoNormal guide
    pyro.clear_param_store()
    guide = AutoNormal(model, create_plates=create_plates)

    # Step 3: Set up Adam optimizer and ELBO objective function
    optimizer = Adam({"lr": lr})
    svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

    # Step 4: Run SVI optimization step loop
    losses = []
    for i in range(num_iterations):
        loss = svi.step(x, y, num_factors, y_type, batch_size=batch_size, **kwargs)
        losses.append(loss)
        if i % 500 == 0:
            print(f"Iteration {i} - Loss: {loss:.2f}")

    # Step 5: Evaluate ELBO loss convergence ratio between final iterations
    first = np.mean(losses[-200:-100]) if len(losses) >= 200 else np.mean(losses)
    last = np.mean(losses[-100:]) if len(losses) >= 100 else np.mean(losses)
    relative_change = abs(last - first) / abs(first) if first != 0 else 0
    if relative_change < 0.01:
        print("SVI converged successfully.")
    else:
        print("SVI may not have converged.")

    # Step 6: Generate posterior parameter samples (default: 1000 draws) using Predictive
    predictive = Predictive(
        guide,
        num_samples=num_samples,
    )

    samples = predictive(x, y, num_factors, y_type, batch_size=None, **kwargs)

    return {
        "method": "svi",
        "guide": guide,
        "losses": losses,
        "samples": samples,
    }


def fit_mcmc(
    model,
    y,
    x,
    num_factors,
    y_type,
    num_samples=1000,
    warmup_steps=500,
    num_chains=1,
    batch_size=None,
    **kwargs,
):
    """
    Fit the ZIB-JSDM model using Markov Chain Monte Carlo (MCMC) with No-U-Turn Sampler (NUTS).

    Args:
        model (callable): Pyro generative model function (linear_model or gaussian).
        y (torch.Tensor): Species response matrix tensor of shape (n_sites, n_species).
        x (torch.Tensor): Environmental predictor tensor of shape (n_sites, n_env).
        num_factors (int): Number of latent disruption factors.
        y_type (str): Response type ("presence_absence" or "count").
        num_samples (int, optional): Number of posterior MCMC samples to collect. Defaults to 1000.
        warmup_steps (int, optional): Number of burn-in/warmup steps. Defaults to 500.
        num_chains (int, optional): Number of parallel MCMC chains. Defaults to 1.
        batch_size (int, optional): Mini-batch size (Must be None; MCMC does not support batching).
        **kwargs: Extra keyword arguments passed to model function.

    Returns:
        dict: Fitting results dictionary containing:
            - "method": Inference method string ("mcmc").
            - "mcmc": Fitted Pyro MCMC object.
            - "samples": Dictionary of posterior sample tensors.

    Raises:
        ValueError: If `batch_size` is specified (MCMC does not support mini-batching).
    """
    from pyro.infer import MCMC, NUTS

    num_factors = int(num_factors)
    num_samples = int(num_samples)
    warmup_steps = int(warmup_steps)
    num_chains = int(num_chains)
    if batch_size is not None:
        raise ValueError(
            "MCMC does not support mini-batching. Please use SVI (method='svi') or set batch_size=None."
        )
    pyro.clear_param_store()

    # Step 1: Initialize NUTS kernel
    kernel = NUTS(model)

    # Step 2: Configure MCMC sampler chains and warmup steps
    mcmc = MCMC(
        kernel,
        num_samples=num_samples,
        warmup_steps=warmup_steps,
        num_chains=num_chains,
    )

    # Step 3: Execute MCMC sampling
    mcmc.run(x, y, num_factors, y_type)

    return {
        "method": "mcmc",
        "mcmc": mcmc,
        "samples": mcmc.get_samples(),
    }


def infer_y_type(y):
    """
    Infer species response matrix type ('presence_absence' vs 'count').

    Args:
        y (torch.Tensor, numpy.ndarray, or pandas.DataFrame): Raw species response matrix.

    Returns:
        str: Detected response type ("presence_absence" or "count").

    Raises:
        ValueError: If `y` contains missing values (NaN) or negative/non-numeric values.
    """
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


def prepare_data(x, y, categorical_cols=None, cuda=False):
    """
    Preprocess environmental predictors x and species response matrix y.

    Args:
        x (pandas.DataFrame): Raw environmental predictor matrix (n_sites x n_features).
        y (pandas.DataFrame): Raw species response matrix (n_sites x n_species).
        categorical_cols (list of str, optional): List of column names in `x` to treat as categorical.
        cuda (bool, optional): Whether to transfer output tensors to GPU. Defaults to False.

    Returns:
        dict: Preprocessed data dictionary containing:
            - "x": Standardized environmental predictor tensor.
            - "y": Species response tensor.
            - "x_columns": Index of environmental feature column names after dummy encoding.
            - "y_columns": Index of species column names.
            - "site_index": Index of site names/IDs.

    Raises:
        ValueError: If specified categorical columns are missing from `x`.
    """
    y_columns = y.columns
    site_index = y.index

    if categorical_cols is None:
        categorical_cols = []
    else:
        categorical_cols = list(categorical_cols)

    missing_cols = [col for col in categorical_cols if col not in x.columns]
    if missing_cols:
        raise ValueError(
            f"The following specified categorical columns are not in x: {missing_cols}"
        )

    auto_cat_cols = []
    for col in x.columns:
        if col not in categorical_cols:
            if isinstance(x[col].dtype, pd.CategoricalDtype) or x[col].dtype in [
                "object",
                "bool",
                "string",
            ]:
                auto_cat_cols.append(col)

    all_cat_cols = categorical_cols + auto_cat_cols

    # Process categorical variables using get_dummies and z-score standardise continuous predictors
    if len(all_cat_cols) > 0:
        x_temp = x.copy()
        for col in all_cat_cols:
            x_temp[col] = x_temp[col].astype("category")

        cont_cols = [col for col in x.columns if col not in all_cat_cols]

        if len(cont_cols) > 0:
            x_cont = x_temp[cont_cols]
            x_std = x_cont.std().replace(0, 1.0)
            x_cont_std = (x_cont - x_cont.mean()) / x_std
        else:
            x_cont_std = pd.DataFrame(index=site_index)

        x_dummies = pd.get_dummies(
            x_temp[all_cat_cols],
            prefix=all_cat_cols,
            prefix_sep="_",
            drop_first=False,
            dtype=float,
        )

        x_processed = pd.concat([x_cont_std, x_dummies], axis=1)
    else:
        x_std = x.std().replace(0, 1.0)
        x_processed = (x - x.mean()) / x_std

    x_columns = x_processed.columns

    # Convert processed data to PyTorch Tensors and send to CPU or GPU device
    x_tensor = torch.tensor(
        x_processed.to_numpy(),
        dtype=torch.float32,
    )

    y_tensor = torch.tensor(
        y.to_numpy(),
        dtype=torch.float32,
    )

    device = torch.device("cuda" if cuda and torch.cuda.is_available() else "cpu")
    x_tensor = x_tensor.to(device)
    y_tensor = y_tensor.to(device)

    return {
        "x": x_tensor,
        "y": y_tensor,
        "x_columns": x_columns,
        "y_columns": y_columns,
        "site_index": site_index,
    }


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

    Args:
        samples (dict): Dictionary of posterior parameter sample tensors.
        x (torch.Tensor): Processed environmental predictor tensor.
        model_type (str, optional): Response model type ("linear", "gaussian", or "bnn"). Defaults to "gaussian".
        include_latent (bool, optional): Legacy parameter; if False sets component to "pool".
        y_type (str, optional): Response data type ("presence_absence" or "count"). Defaults to "presence_absence".
        return_nsi (bool, optional): If True, computes raw Niche Suitability Index (gaussian only). Defaults to False.
        component (str, optional): Model component to evaluate ("pool", "disruption", "realised", "distribution", or "dark").

    Returns:
        torch.Tensor: Evaluated component prediction tensor across posterior samples.

    Raises:
        ValueError: If `return_nsi` is requested for non-gaussian model or unknown component specified.
    """
    if return_nsi and model_type != "gaussian":
        raise ValueError("nsi is not allowed for non-gaussian models")

    tau_sample = samples.get("tau", samples.get("gamma"))

    # Optional NSI (Niche Suitability Index) computation
    if return_nsi:
        mu = samples["mu"].squeeze(1)
        tau = tau_sample.squeeze(1)
        diff = x[None, :, :, None] - mu[:, None, :, :]
        env_effect = -torch.sum(tau[:, None, :, :] * diff**2, dim=2)
        return torch.exp(env_effect)

    # 1. Compute Process 1: Fundamental abiotic suitability P_pool across posterior draws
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

    # 2. Compute Process 2: Disruption gate pi_zero = 1 / (1 + exp(-(gamma_zero + W @ Z.T)))
    W = samples.get("W")
    Z = samples.get("Z")
    pi_zero_pred = pi_zero(
        gamma_zero=samples["gamma_zero"],
        W=W,
        Z=Z,
    )

    if component == "disruption":
        return pi_zero_pred

    # 3. Compute Process 3: Realised occurrence probability P_realised = P_pool * (1 - pi_zero)
    p_realised = p_pool_pred * (1.0 - pi_zero_pred)
    if y_type == "presence_absence":
        p_realised = torch.clamp(p_realised, min=1e-7, max=1.0 - 1e-7)

    if component in ("distribution", "realised"):
        return p_realised

    # 4. Compute Dark Diversity matrix: P_dark = P_pool * pi_zero
    if component == "dark":
        p_dark = p_pool_pred * pi_zero_pred
        if y_type == "presence_absence":
            p_dark = torch.clamp(p_dark, min=1e-7, max=1.0 - 1e-7)
        return p_dark

    raise ValueError(f"Unknown component: {component}")
    if return_nsi and model_type != "gaussian":
        raise ValueError("nsi is not allowed for non-gaussian models")

    tau_sample = samples.get("tau", samples.get("gamma"))

    # Optional NSI (Niche Suitability Index) computation
    if return_nsi:
        mu = samples["mu"].squeeze(1)
        tau = tau_sample.squeeze(1)
        diff = x[None, :, :, None] - mu[:, None, :, :]
        env_effect = -torch.sum(tau[:, None, :, :] * diff**2, dim=2)
        return torch.exp(env_effect)

    # 1. Compute Process 1: Fundamental abiotic suitability P_pool across posterior draws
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

    # 2. Compute Process 2: Disruption gate pi_zero = 1 / (1 + exp(-(gamma_zero + W @ Z.T)))
    W = samples.get("W")
    Z = samples.get("Z")
    pi_zero_pred = pi_zero(
        gamma_zero=samples["gamma_zero"],
        W=W,
        Z=Z,
    )

    if component == "disruption":
        return pi_zero_pred

    # 3. Compute Process 3: Realised occurrence probability P_realised = P_pool * (1 - pi_zero)
    p_realised = p_pool_pred * (1.0 - pi_zero_pred)
    if y_type == "presence_absence":
        p_realised = torch.clamp(p_realised, min=1e-7, max=1.0 - 1e-7)

    if component in ("distribution", "realised"):
        return p_realised

    # 4. Compute Dark Diversity matrix: P_dark = P_pool * pi_zero
    if component == "dark":
        p_dark = p_pool_pred * pi_zero_pred
        if y_type == "presence_absence":
            p_dark = torch.clamp(p_dark, min=1e-7, max=1.0 - 1e-7)
        return p_dark

    raise ValueError(f"Unknown component: {component}")


class DegZIB:
    """
    Object-oriented API for DegZIB (Zero-Inflated Bernoulli Joint Species Distribution Model).

    Fits Process 1 (Abiotic Suitability P_pool) and Process 2 (Disruption Gate pi_zero)
    to disentangle fundamental niche from human disruption:
        P_realised = P_pool * (1 - pi_zero)

    Args:
        y (pandas.DataFrame or numpy.ndarray, optional): Species presence/absence or count matrix (n_sites, n_species).
        x (pandas.DataFrame or numpy.ndarray, optional): Environmental predictor matrix (n_sites, n_env).
        model_type (str, optional): Abiotic response model type ("gaussian", "linear", or "bnn"). Defaults to "gaussian".
        num_factors (int, optional): Number of latent disruption factors. Defaults to 1.
        method (str, optional): Inference method ("svi" or "mcmc"). Defaults to "svi".
        cuda (bool, optional): Whether to use GPU acceleration. Defaults to False.
        categorical_cols (list of str, optional): Categorical column names in `x`. Defaults to None.
        batch_size (int, optional): SVI mini-batch size for large datasets. Defaults to None.
        **kwargs: Additional model parameters (e.g. `num_iterations`, `num_samples`, `lr`, `hidden_size`).

    Attributes:
        model_type (str): Ecological response model type ("linear", "gaussian", "bnn").
        num_factors (int): Number of latent factors for species residual covariance.
        method (str): Inference method ("svi" or "mcmc").
        cuda (bool): Whether GPU acceleration is enabled.
        is_fitted (bool): True if model training has completed.
        fit_result (dict): Inference output dictionary containing guide, losses, and samples.
        y_type (str): Detected species response type ("presence_absence" or "count").
        y_columns (pandas.Index): Species names/labels.
        site_index (pandas.Index): Site names/labels.
    """

    def __init__(
        self,
        y=None,
        x=None,
        model_type="gaussian",
        num_factors=1,
        method="svi",
        cuda=False,
        categorical_cols=None,
        batch_size=None,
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

        self.y_train = None
        self.x_train_tensor = None
        self.y_train_tensor = None
        self.x_columns = None
        self.y_columns = None
        self.site_index = None

        # Automatically trigger model fitting if datasets y and x are passed to constructor
        if y is not None and x is not None:
            self.fit(
                y=y,
                x=x,
                categorical_cols=categorical_cols,
                batch_size=batch_size,
                **kwargs,
            )

    def fit(self, y, x, categorical_cols=None, batch_size=None, **kwargs):
        """
        Fit the DegZIB model to species matrix y and environmental predictors x.

        Args:
            y (pandas.DataFrame or numpy.ndarray): Species presence/absence or count matrix (n_sites, n_species).
            x (pandas.DataFrame or numpy.ndarray): Environmental predictor matrix (n_sites, n_env).
            categorical_cols (list of str, optional): Column names in `x` to treat as categorical variables.
            batch_size (int, optional): Mini-batch size for SVI training on large site datasets.
            **kwargs: Overriding fitting parameters (`num_iterations`, `num_samples`, `lr`, etc.).

        Returns:
            DegZIB: Self instance with fitted parameters.

        Raises:
            ValueError: If MCMC is requested with BNN model, or unknown model_type/method provided.
        """
        if batch_size is not None:
            batch_size = int(batch_size)

        for key in [
            "hidden_size",
            "num_iterations",
            "num_samples",
            "warmup_steps",
            "num_chains",
        ]:
            if key in kwargs and kwargs[key] is not None:
                kwargs[key] = int(kwargs[key])

        if self.cuda and not torch.cuda.is_available():
            import warnings

            warnings.warn(
                "CUDA was requested (cuda=True), but PyTorch cannot detect a CUDA-enabled GPU. "
                "Falling back to CPU."
            )

        if self.method == "mcmc" and self.model_type == "bnn":
            raise ValueError(
                "MCMC is currently not supported for the Bayesian neural network model. "
                "Please use method='svi' instead."
            )

        # 1. Infer data type (binary presence/absence vs counts)
        self.y_type = infer_y_type(y)

        # 2. Preprocess features and create PyTorch tensors
        data = prepare_data(x, y, categorical_cols=categorical_cols, cuda=self.cuda)

        self.y_train = y
        self.x_train_tensor = data["x"]
        self.y_train_tensor = data["y"]
        self.x_columns = data["x_columns"]
        self.y_columns = data["y_columns"]
        self.site_index = data["site_index"]

        # 3. Select model architecture (linear, gaussian, bnn)
        if self.model_type == "linear":
            model_fn = linear_model
        elif self.model_type == "gaussian":
            model_fn = gaussian
        elif self.model_type == "bnn":
            model_fn = bnn_model
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

        fit_kwargs = {**self.init_kwargs, **kwargs}

        # 4. Dispatch to fitting routine (SVI or MCMC)
        if self.method == "svi":
            self.fit_result = fit_svi(
                model_fn,
                self.y_train_tensor,
                self.x_train_tensor,
                self.num_factors,
                y_type=self.y_type,
                cuda=self.cuda,
                batch_size=batch_size,
                **fit_kwargs,
            )
        elif self.method == "mcmc":
            self.fit_result = fit_mcmc(
                model_fn,
                self.y_train_tensor,
                self.x_train_tensor,
                self.num_factors,
                y_type=self.y_type,
                batch_size=batch_size,
                **fit_kwargs,
            )
        else:
            raise ValueError(f"Unknown method: {self.method}")

        self.is_fitted = True
        return self

    def _predict(
        self,
        include_latent=True,
        pred_batch_size=None,
        return_means=True,
        return_nsi=False,
        component=None,
    ):
        """
        Internal prediction engine supporting chunked batch evaluation (pred_batch_size)
        and posterior mean aggregation vs raw draws extraction.

        Args:
            include_latent (bool, optional): Legacy argument. Defaults to True.
            pred_batch_size (int, optional): Mini-batch chunk size for prediction.
            return_means (bool, optional): If True, aggregates posterior sample draws to means. Defaults to True.
            return_nsi (bool, optional): If True, evaluates NSI index for Gaussian model. Defaults to False.
            component (str, optional): Target prediction component.

        Returns:
            pandas.DataFrame or numpy.ndarray: Prediction result matrix.

        Raises:
            RuntimeError: If model is not fitted yet.
        """
        if pred_batch_size is not None:
            pred_batch_size = int(pred_batch_size)

        if not self.is_fitted:
            raise RuntimeError(
                "Model must be fitted before computing predictions. Call .fit() first."
            )

        fit = self.fit_result
        x = self.x_train_tensor
        model_type = self.model_type
        y_type = self.y_type
        site_index = self.site_index
        y_columns = self.y_columns

        samples = fit["samples"]

        # Chunked evaluation mode for memory efficiency on large survey site grids
        if pred_batch_size is not None:
            n_sites = x.shape[0]
            pred_chunks = []
            for i in range(0, n_sites, pred_batch_size):
                x_chunk = x[i : i + pred_batch_size]
                samples_chunk = samples.copy()
                if "W" in samples:
                    w_tensor = samples["W"]
                    if w_tensor.dim() == 4:
                        samples_chunk["W"] = w_tensor[:, :, i : i + pred_batch_size, :]
                    else:
                        samples_chunk["W"] = w_tensor[:, i : i + pred_batch_size, :]

                pred_chunk = compute_predictions(
                    samples_chunk,
                    x_chunk,
                    model_type=model_type,
                    include_latent=include_latent,
                    y_type=y_type,
                    return_nsi=return_nsi,
                    component=component,
                )

                if return_means:
                    pred_chunk_processed = pred_chunk.mean(dim=0).detach().cpu().numpy()
                else:
                    pred_chunk_processed = pred_chunk.detach().cpu().numpy()

                pred_chunks.append(pred_chunk_processed)

            if return_means:
                pred_np = np.concatenate(pred_chunks, axis=0)
                pred = pd.DataFrame(
                    pred_np,
                    index=site_index,
                    columns=y_columns,
                )
            else:
                pred = np.concatenate(pred_chunks, axis=1)

        else:
            # Full batch prediction
            pred = compute_predictions(
                samples,
                x,
                model_type=model_type,
                include_latent=include_latent,
                y_type=y_type,
                return_nsi=return_nsi,
                component=component,
            )
            if return_means:
                pred = pred.mean(dim=0)
                pred = pred.detach().cpu().numpy()

                pred = pd.DataFrame(
                    pred,
                    index=site_index,
                    columns=y_columns,
                )
            else:
                pred = pred.detach().cpu().numpy()

        return pred

    def distribution(self, pred_batch_size=None, return_means=True):
        """
        Return realized species occurrence probability matrix P_realised = P_pool * (1 - pi_zero).

        Args:
            pred_batch_size (int, optional): Chunk size for memory-efficient batch prediction.
            return_means (bool, optional): If True, returns posterior mean DataFrame (n_sites, n_species).
                If False, returns raw 3D posterior sample array (n_draws, n_sites, n_species). Defaults to True.

        Returns:
            pandas.DataFrame or numpy.ndarray: Realized occurrence probability predictions.
        """
        return self._predict(
            include_latent=True,
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            component="distribution",
        )

    def realised(self, pred_batch_size=None, return_means=True):
        """
        Alias for .distribution() - returns realized species occurrence matrix P_realised.

        Args:
            pred_batch_size (int, optional): Chunk size for memory-efficient batch prediction.
            return_means (bool, optional): If True, returns posterior mean DataFrame. Defaults to True.

        Returns:
            pandas.DataFrame or numpy.ndarray: Realized species occurrence matrix.
        """
        return self.distribution(
            pred_batch_size=pred_batch_size,
            return_means=return_means,
        )

    def pi(self, pred_batch_size=None, return_means=True):
        """
        Return the fitted pi_zero (disruption gate / site hostility) matrix.

        Args:
            pred_batch_size (int, optional): Chunk size for memory-efficient batch prediction.
            return_means (bool, optional): If True, returns posterior mean DataFrame. Defaults to True.

        Returns:
            pandas.DataFrame or numpy.ndarray: Disruption gate probability matrix.
        """
        return self._predict(
            include_latent=True,
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            component="disruption",
        )

    def pool(self, pred_batch_size=None, return_means=True, rescale=None):
        """
        Return the fitted p_pool (fundamental abiotic suitability) matrix.

        Args:
            pred_batch_size (int, optional): Chunk size for memory-efficient batch prediction.
            return_means (bool, optional): If True, returns posterior mean DataFrame. Defaults to True.
            rescale (str, optional): Rescaling option: None, "normalise" (divide by species max),
                or "nsi" (raw niche suitability index for gaussian models).

        Returns:
            pandas.DataFrame or numpy.ndarray: Fundamental abiotic suitability matrix.

        Raises:
            ValueError: If unknown rescale option provided or NSI requested on non-gaussian model.
        """
        if rescale not in [None, "normalise", "nsi"]:
            raise ValueError(
                f"Unknown rescale option: {rescale}. Must be one of: [None, 'normalise', 'nsi']"
            )

        if rescale == "nsi":
            if self.model_type != "gaussian":
                raise ValueError("nsi is not allowed for non-gaussian models")
            return self._predict(
                include_latent=False,
                pred_batch_size=pred_batch_size,
                return_means=return_means,
                return_nsi=True,
            )

        pool_pred = self._predict(
            include_latent=False,
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            return_nsi=False,
            component="pool",
        )

        if rescale == "normalise":
            if return_means:
                max_vals = pool_pred.max(axis=0)
                max_vals = np.where(max_vals == 0, 1.0, max_vals)
                pool_pred = pool_pred / max_vals
            else:
                max_vals = pool_pred.max(axis=1, keepdims=True)
                max_vals = np.where(max_vals == 0, 1.0, max_vals)
                pool_pred = pool_pred / max_vals

        return pool_pred

    def dark(self, pred_batch_size=None, return_means=True, rescale=None):
        """
        Return dark diversity values matrix: P_dark = P_pool * pi_zero.

        Representing species that are abiotically suitable but excluded by local disruption.

        Args:
            pred_batch_size (int, optional): Chunk size for memory-efficient batch prediction.
            return_means (bool, optional): If True, returns posterior mean DataFrame. Defaults to True.
            rescale (str, optional): Rescaling option for P_pool component.

        Returns:
            pandas.DataFrame or numpy.ndarray: Dark diversity probability matrix.
        """
        if rescale is None:
            return self._predict(
                pred_batch_size=pred_batch_size,
                return_means=return_means,
                component="dark",
            )

        pool_pred = self.pool(
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            rescale=rescale,
        )
        pi_pred = self.pi(
            pred_batch_size=pred_batch_size,
            return_means=return_means,
        )

        return pool_pred * pi_pred

    def potential_diversity(
        self, pred_batch_size=None, return_means=True, rescale=None
    ):
        """
        Calculate Potential Diversity per site: sum_j P_pool,ij

        Total expected species richness under pristine abiotic conditions.

        Args:
            pred_batch_size (int, optional): Chunk size for memory-efficient batch prediction.
            return_means (bool, optional): If True, returns pandas Series (n_sites,).
                If False, returns raw sample array (n_draws, n_sites). Defaults to True.
            rescale (str, optional): Rescaling option passed to pool().

        Returns:
            pandas.Series or numpy.ndarray: Potential diversity per site.
        """
        pool = self.pool(
            pred_batch_size=pred_batch_size, return_means=return_means, rescale=rescale
        )
        if return_means:
            res = pool.sum(axis=1)
            res.name = "potential_diversity"
            return res
        else:
            return pool.sum(axis=-1)

    def realised_diversity(self, pred_batch_size=None, return_means=True):
        """
        Calculate Realised (Observed) Diversity per site: sum_j P_realised,ij

        Total expected species richness under current land degradation.

        Args:
            pred_batch_size (int, optional): Chunk size for memory-efficient batch prediction.
            return_means (bool, optional): If True, returns pandas Series (n_sites,).
                If False, returns raw sample array (n_draws, n_sites). Defaults to True.

        Returns:
            pandas.Series or numpy.ndarray: Realised diversity per site.
        """
        dist = self.distribution(
            pred_batch_size=pred_batch_size, return_means=return_means
        )
        if return_means:
            res = dist.sum(axis=1)
            res.name = "realised_diversity"
            return res
        else:
            return dist.sum(axis=-1)

    def dark_diversity_site(
        self, pred_batch_size=None, return_means=True, rescale=None
    ):
        """
        Calculate Dark Diversity per site: sum_j (P_pool,ij * pi_zero,ij)

        Total expected species lost at site i due to local anthropogenic habitat disruption.

        Args:
            pred_batch_size (int, optional): Chunk size for memory-efficient batch prediction.
            return_means (bool, optional): If True, returns pandas Series (n_sites,).
                If False, returns raw sample array (n_draws, n_sites). Defaults to True.
            rescale (str, optional): Rescaling option passed to dark().

        Returns:
            pandas.Series or numpy.ndarray: Dark diversity per site.
        """
        dark_mat = self.dark(
            pred_batch_size=pred_batch_size, return_means=return_means, rescale=rescale
        )
        if return_means:
            res = dark_mat.sum(axis=1)
            res.name = "dark_diversity"
            return res
        else:
            return dark_mat.sum(axis=-1)

    def degradation_index(self, pred_batch_size=None, return_means=True, rescale=None):
        """
        Calculate Degradation Index per site: Dark Diversity / Potential Diversity

        Proportion of potential community lost to degradation (ranging from 0.0 to 1.0).

        Args:
            pred_batch_size (int, optional): Chunk size for memory-efficient batch prediction.
            return_means (bool, optional): If True, returns pandas Series (n_sites,).
                If False, returns raw sample array (n_draws, n_sites). Defaults to True.
            rescale (str, optional): Rescaling option.

        Returns:
            pandas.Series or numpy.ndarray: Degradation index per site.
        """
        dark_site = self.dark_diversity_site(
            pred_batch_size=pred_batch_size, return_means=return_means, rescale=rescale
        )
        pot_site = self.potential_diversity(
            pred_batch_size=pred_batch_size, return_means=return_means, rescale=rescale
        )
        if return_means:
            deg = np.where(pot_site == 0, 0.0, dark_site / pot_site)
            return pd.Series(deg, index=self.site_index, name="degradation_index")
        else:
            return np.where(pot_site == 0, 0.0, dark_site / pot_site)

    def mean_pi_zero(self, pred_batch_size=None, return_means=True):
        """
        Calculate Disruption Severity / Site Hostility: Average(pi_zero,ij) across all species j.

        Raw site hostility / human exclusion gate score for site i.

        Args:
            pred_batch_size (int, optional): Chunk size for memory-efficient batch prediction.
            return_means (bool, optional): If True, returns pandas Series (n_sites,).
                If False, returns raw sample array (n_draws, n_sites). Defaults to True.

        Returns:
            pandas.Series or numpy.ndarray: Disruption severity / mean hostility per site.
        """
        disrupt = self.pi(pred_batch_size=pred_batch_size, return_means=return_means)
        if return_means:
            res = disrupt.mean(axis=1)
            res.name = "mean_pi_zero"
            return res
        else:
            return disrupt.mean(axis=-1)

    def cci(self, pred_batch_size=None, return_means=True, rescale=None):
        """
        Calculate Community Completeness Index (CCI):
            CCI = log((Realised Diversity + 1) / (Dark Diversity + 1))

        Ratio of species present vs species lost with Laplace smoothing (+1).

        Args:
            pred_batch_size (int, optional): Chunk size for memory-efficient batch prediction.
            return_means (bool, optional): If True, returns pandas Series (n_sites,).
                If False, returns raw sample array (n_draws, n_sites). Defaults to True.
            rescale (str, optional): Rescaling option.

        Returns:
            pandas.Series or numpy.ndarray: Community Completeness Index per site.
        """
        dark_site = self.dark_diversity_site(
            pred_batch_size=pred_batch_size, return_means=return_means, rescale=rescale
        )
        real_site = self.realised_diversity(
            pred_batch_size=pred_batch_size, return_means=return_means
        )
        ratio = (real_site + 1.0) / (dark_site + 1.0)
        log_ratio = np.log(ratio)

        if return_means:
            return pd.Series(log_ratio, index=self.site_index, name="cci")
        else:
            return log_ratio

    def derived_metrics(self, pred_batch_size=None, return_means=True, rescale=None):
        """
        Extract all 6 derived ecological site metrics in a single DataFrame or dictionary:
          - potential_diversity
          - realised_diversity
          - dark_diversity
          - degradation_index
          - mean_pi_zero
          - cci

        Args:
            pred_batch_size (int, optional): Chunk size for memory-efficient batch prediction.
            return_means (bool, optional): If True, returns DataFrame (n_sites x 6).
                If False, returns dictionary of raw 2D sample arrays. Defaults to True.
            rescale (str, optional): Rescaling option.

        Returns:
            pandas.DataFrame or dict: Site derived metrics.
        """
        pot_div = self.potential_diversity(
            pred_batch_size=pred_batch_size, return_means=return_means, rescale=rescale
        )
        real_div = self.realised_diversity(
            pred_batch_size=pred_batch_size, return_means=return_means
        )
        dark_div = self.dark_diversity_site(
            pred_batch_size=pred_batch_size, return_means=return_means, rescale=rescale
        )
        deg_idx = self.degradation_index(
            pred_batch_size=pred_batch_size, return_means=return_means, rescale=rescale
        )
        m_pi0 = self.mean_pi_zero(
            pred_batch_size=pred_batch_size, return_means=return_means
        )
        cci_metric = self.cci(
            pred_batch_size=pred_batch_size, return_means=return_means, rescale=rescale
        )

        if return_means:
            return pd.DataFrame(
                {
                    "potential_diversity": pot_div,
                    "realised_diversity": real_div,
                    "dark_diversity": dark_div,
                    "degradation_index": deg_idx,
                    "mean_pi_zero": m_pi0,
                    "cci": cci_metric,
                },
                index=self.site_index,
            )
        else:
            return {
                "potential_diversity": pot_div,
                "realised_diversity": real_div,
                "dark_diversity": dark_div,
                "degradation_index": deg_idx,
                "mean_pi_zero": m_pi0,
                "cci": cci_metric,
            }

    @property
    def samples(self):
        """
        Return raw posterior parameter sample tensors dictionary (default: 1000 draws).

        Returns:
            dict: Dictionary mapping parameter names ("alpha", "beta", "mu", "tau", "gamma_zero", "W", "Z")
                  to PyTorch posterior sample tensors.

        Raises:
            RuntimeError: If model has not been fitted.
        """
        if not self.is_fitted:
            raise RuntimeError(
                "Model must be fitted before accessing posterior samples."
            )
        return self.fit_result["samples"]

    def alpha(self, return_means=True):
        """
        Export baseline species suitability intercepts (alpha).

        Args:
            return_means (bool, optional): If True, returns pandas Series (n_species,).
                If False, returns raw sample array. Defaults to True.

        Returns:
            pandas.Series, numpy.ndarray, or None: Baseline species suitability intercepts.

        Raises:
            RuntimeError: If model is not fitted.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting parameters.")
        samples = self.fit_result["samples"]
        if "alpha" not in samples:
            return None
        alpha_tensor = samples["alpha"]
        if alpha_tensor.dim() > 2 and alpha_tensor.shape[1] == 1:
            alpha_tensor = alpha_tensor.squeeze(1)
        if return_means:
            mean_alpha = alpha_tensor.mean(dim=0).detach().cpu().numpy()
            return pd.Series(mean_alpha, index=self.y_columns, name="alpha")
        else:
            return alpha_tensor.detach().cpu().numpy()

    def beta(self, return_means=True):
        """
        Export species environmental response slopes for linear model (beta).

        Args:
            return_means (bool, optional): If True, returns DataFrame (n_env, n_species).
                If False, returns raw sample array. Defaults to True.

        Returns:
            pandas.DataFrame, numpy.ndarray, or None: Species environmental response slopes.

        Raises:
            RuntimeError: If model is not fitted.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting parameters.")
        samples = self.fit_result["samples"]
        if "beta" not in samples:
            return None
        beta_tensor = samples["beta"]
        if beta_tensor.dim() > 3 and beta_tensor.shape[1] == 1:
            beta_tensor = beta_tensor.squeeze(1)
        if return_means:
            mean_beta = beta_tensor.mean(dim=0).detach().cpu().numpy()
            return pd.DataFrame(mean_beta, index=self.x_columns, columns=self.y_columns)
        else:
            return beta_tensor.detach().cpu().numpy()

    def mu(self, return_means=True):
        """
        Export species environmental optima for Gaussian model (mu).

        Args:
            return_means (bool, optional): If True, returns DataFrame (n_env, n_species).
                If False, returns raw sample array. Defaults to True.

        Returns:
            pandas.DataFrame, numpy.ndarray, or None: Species environmental optima.

        Raises:
            RuntimeError: If model is not fitted.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting parameters.")
        samples = self.fit_result["samples"]
        if "mu" not in samples:
            return None
        mu_tensor = samples["mu"]
        if mu_tensor.dim() > 3 and mu_tensor.shape[1] == 1:
            mu_tensor = mu_tensor.squeeze(1)
        if return_means:
            mean_mu = mu_tensor.mean(dim=0).detach().cpu().numpy()
            return pd.DataFrame(mean_mu, index=self.x_columns, columns=self.y_columns)
        else:
            return mu_tensor.detach().cpu().numpy()

    def tau(self, return_means=True):
        """
        Export Gaussian environmental niche strength / precision parameters (tau).

        Args:
            return_means (bool, optional): If True, returns DataFrame (n_env, n_species).
                If False, returns raw sample tensor. Defaults to True.

        Returns:
            pandas.DataFrame or numpy.ndarray: Gaussian niche precision parameters.

        Raises:
            RuntimeError: If model is not fitted.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting parameters.")
        samples = self.fit_result["samples"]
        tau_tensor = samples.get("tau", samples.get("gamma"))
        if tau_tensor is None:
            return None
        tau_tensor = tau_tensor.squeeze(1)
        if return_means:
            mean_tau = tau_tensor.mean(dim=0).detach().cpu().numpy()
            return pd.DataFrame(mean_tau, index=self.x_columns, columns=self.y_columns)
        else:
            return tau_tensor.detach().cpu().numpy()

    def w1(self, return_means=True):
        """Export BNN layer 1 weights (w1)."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting parameters.")
        samples = self.fit_result["samples"]
        if "w1" not in samples:
            return None
        w1_tensor = samples["w1"]
        if w1_tensor.dim() > 3 and w1_tensor.shape[1] == 1:
            w1_tensor = w1_tensor.squeeze(1)
        if return_means:
            mean_w1 = w1_tensor.mean(dim=0).detach().cpu().numpy()
            cols = [f"h_{k+1}" for k in range(mean_w1.shape[1])]
            return pd.DataFrame(mean_w1, index=self.x_columns, columns=cols)
        else:
            return w1_tensor.detach().cpu().numpy()

    def b1(self, return_means=True):
        """Export BNN layer 1 bias (b1)."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting parameters.")
        samples = self.fit_result["samples"]
        if "b1" not in samples:
            return None
        b1_tensor = samples["b1"]
        if b1_tensor.dim() > 2 and b1_tensor.shape[1] == 1:
            b1_tensor = b1_tensor.squeeze(1)
        if return_means:
            mean_b1 = b1_tensor.mean(dim=0).detach().cpu().numpy()
            cols = [f"h_{k+1}" for k in range(len(mean_b1))]
            return pd.Series(mean_b1, index=cols, name="b1")
        else:
            return b1_tensor.detach().cpu().numpy()

    def w2(self, return_means=True):
        """Export BNN layer 2 weights (w2)."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting parameters.")
        samples = self.fit_result["samples"]
        if "w2" not in samples:
            return None
        w2_tensor = samples["w2"]
        if w2_tensor.dim() > 3 and w2_tensor.shape[1] == 1:
            w2_tensor = w2_tensor.squeeze(1)
        if return_means:
            mean_w2 = w2_tensor.mean(dim=0).detach().cpu().numpy()
            idx = [f"h_{k+1}" for k in range(mean_w2.shape[0])]
            return pd.DataFrame(mean_w2, index=idx, columns=self.y_columns)
        else:
            return w2_tensor.detach().cpu().numpy()

    def b2(self, return_means=True):
        """Export BNN layer 2 bias (b2)."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting parameters.")
        samples = self.fit_result["samples"]
        if "b2" not in samples:
            return None
        b2_tensor = samples["b2"]
        if b2_tensor.dim() > 2 and b2_tensor.shape[1] == 1:
            b2_tensor = b2_tensor.squeeze(1)
        if return_means:
            mean_b2 = b2_tensor.mean(dim=0).detach().cpu().numpy()
            return pd.Series(mean_b2, index=self.y_columns, name="b2")
        else:
            return b2_tensor.detach().cpu().numpy()

    def abiotic_parameters(self, return_means=True):
        """
        Export all fundamental abiotic suitability parameters for P_pool in a dictionary.

        Args:
            return_means (bool, optional): Export posterior means (True) or raw sample arrays (False).

        Returns:
            dict: Dictionary containing available abiotic parameters (alpha, beta, mu, tau, etc.).
        """
        params = {}
        for getter_name in ["alpha", "beta", "mu", "tau", "w1", "b1", "w2", "b2"]:
            if hasattr(self, getter_name):
                val = getattr(self, getter_name)(return_means=return_means)
                if val is not None:
                    params[getter_name] = val
        return params

    def p_pool_parameters(self, return_means=True):
        """Alias for .abiotic_parameters()."""
        return self.abiotic_parameters(return_means=return_means)


    def gamma_zero(self, return_means=True):
        """
        Export baseline species disruption intercepts (gamma_zero).

        Args:
            return_means (bool, optional): If True, returns pandas Series (n_species,).
                If False, returns raw sample array. Defaults to True.

        Returns:
            pandas.Series or numpy.ndarray: Baseline species hostility intercepts.

        Raises:
            RuntimeError: If model is not fitted.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting parameters.")
        samples = self.fit_result["samples"]
        gz = samples["gamma_zero"].squeeze(1)
        if return_means:
            mean_gz = gz.mean(dim=0).detach().cpu().numpy()
            return pd.Series(mean_gz, index=self.y_columns, name="gamma_zero")
        else:
            return gz.detach().cpu().numpy()

    def w(self, return_means=True):
        """
        Export site latent disruption scores (w_i).

        Args:
            return_means (bool, optional): If True, returns DataFrame (n_sites, num_factors).
                If False, returns raw sample array. Defaults to True.

        Returns:
            pandas.DataFrame, numpy.ndarray, or None: Site latent disruption scores.

        Raises:
            RuntimeError: If model is not fitted.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting parameters.")
        samples = self.fit_result["samples"]
        if "W" not in samples or self.num_factors == 0:
            return None
        w_tensor = samples["W"].squeeze(1)
        if return_means:
            mean_w = w_tensor.mean(dim=0).detach().cpu().numpy()
            cols = [f"w_{k+1}" for k in range(self.num_factors)]
            return pd.DataFrame(mean_w, index=self.site_index, columns=cols)
        else:
            return w_tensor.detach().cpu().numpy()

    def w_i(self, return_means=True):
        """
        Alias for .w() - returns site latent disruption scores (w_i).

        Args:
            return_means (bool, optional): If True, returns DataFrame (n_sites, num_factors).
                If False, returns raw sample array. Defaults to True.

        Returns:
            pandas.DataFrame, numpy.ndarray, or None: Site latent disruption scores.
        """
        return self.w(return_means=return_means)

    def z(self, return_means=True):
        """
        Export species disruption factor loadings (z_j).

        Args:
            return_means (bool, optional): If True, returns DataFrame (n_species, num_factors).
                If False, returns raw sample array. Defaults to True.

        Returns:
            pandas.DataFrame, numpy.ndarray, or None: Species disruption loadings.

        Raises:
            RuntimeError: If model is not fitted.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting parameters.")
        samples = self.fit_result["samples"]
        if "Z" not in samples or self.num_factors == 0:
            return None
        z_tensor = samples["Z"].squeeze(1)
        if return_means:
            mean_z = z_tensor.mean(dim=0).detach().cpu().numpy()
            cols = [f"z_{k+1}" for k in range(self.num_factors)]
            return pd.DataFrame(mean_z, index=self.y_columns, columns=cols)
        else:
            return z_tensor.detach().cpu().numpy()

    def z_j(self, return_means=True):
        """
        Alias for .z() - returns species disruption factor loadings (z_j).

        Args:
            return_means (bool, optional): If True, returns DataFrame (n_species, num_factors).
                If False, returns raw sample array. Defaults to True.

        Returns:
            pandas.DataFrame, numpy.ndarray, or None: Species disruption loadings.
        """
        return self.z(return_means=return_means)

    def disruption_parameters(self, return_means=True):
        """
        Export all disruption parameters (gamma_zero, w_i, z_j) in a dictionary.

        Args:
            return_means (bool, optional): Export posterior means (True) or raw sample arrays (False).

        Returns:
            dict: Dictionary containing "gamma_zero", "w_i", and "z_j".
        """
        return {
            "gamma_zero": self.gamma_zero(return_means=return_means),
            "w_i": self.w_i(return_means=return_means),
            "z_j": self.z_j(return_means=return_means),
        }

    def pi_export(self, dir_path=".", prefix="", return_means=True, **to_csv_kwargs):
        """
        Export all disruption parameters (w_i, gamma_zero, z_j) as individual CSV files
        for spatial interpolation and mapping.

        Creates:
          - dir_path/prefix_w_i.csv (Site disruption scores: n_sites x num_factors)
          - dir_path/prefix_gamma_zero.csv (Species baseline hostility: n_species)
          - dir_path/prefix_z_j.csv (Species factor loadings: n_species x num_factors)

        Args:
            dir_path (str, optional): Output directory where CSV files will be saved. Defaults to ".".
            prefix (str, optional): Optional string prefix for output CSV file names. Defaults to "".
            return_means (bool, optional): Export posterior means (True) or raw sample arrays (False). Defaults to True.
            **to_csv_kwargs: Extra keyword arguments passed to pandas.DataFrame.to_csv().

        Returns:
            dict: Dictionary of file paths for exported CSV files.

        Raises:
            RuntimeError: If model has not been fitted.
        """
        import os

        if not self.is_fitted:
            raise RuntimeError(
                "Model must be fitted before exporting parameters. Call .fit() first."
            )

        os.makedirs(dir_path, exist_ok=True)

        gz = self.gamma_zero(return_means=return_means)
        w = self.w_i(return_means=return_means)
        z = self.z_j(return_means=return_means)

        out_files = {}

        # 1. Export gamma_zero to CSV
        gz_filename = f"{prefix}gamma_zero.csv" if prefix else "gamma_zero.csv"
        gz_path = os.path.join(dir_path, gz_filename)
        if isinstance(gz, pd.Series):
            gz.to_csv(gz_path, **to_csv_kwargs)
        else:
            np.savetxt(gz_path, gz, delimiter=",")
        out_files["gamma_zero"] = os.path.abspath(gz_path)

        # 2. Export w_i to CSV
        if w is not None:
            w_filename = f"{prefix}w_i.csv" if prefix else "w_i.csv"
            w_path = os.path.join(dir_path, w_filename)
            if isinstance(w, pd.DataFrame):
                w.to_csv(w_path, **to_csv_kwargs)
            else:
                np.save(w_path.replace(".csv", ".npy"), w)
            out_files["w_i"] = os.path.abspath(w_path)

        # 3. Export z_j to CSV
        if z is not None:
            z_filename = f"{prefix}z_j.csv" if prefix else "z_j.csv"
            z_path = os.path.join(dir_path, z_filename)
            if isinstance(z, pd.DataFrame):
                z.to_csv(z_path, **to_csv_kwargs)
            else:
                np.save(z_path.replace(".csv", ".npy"), z)
            out_files["z_j"] = os.path.abspath(z_path)

        print(
            f"DegZIB pi_export: Successfully exported disruption CSV parameters to '{os.path.abspath(dir_path)}'."
        )
        return out_files

    def p_pool_export(self, dir_path=".", prefix="", return_means=True, **to_csv_kwargs):
        """
        Export all fundamental abiotic suitability parameters (alpha, beta, mu, tau, etc.)
        for each species as individual CSV files for spatial interpolation and mapping.

        Creates CSV files in dir_path based on model_type:
          - Gaussian model: alpha.csv, mu.csv, tau.csv
          - Linear model: alpha.csv, beta.csv
          - BNN model: w1.csv, b1.csv, w2.csv, b2.csv

        Args:
            dir_path (str, optional): Output directory where CSV files will be saved. Defaults to ".".
            prefix (str, optional): Optional string prefix for output CSV file names. Defaults to "".
            return_means (bool, optional): Export posterior means (True) or raw sample arrays (False). Defaults to True.
            **to_csv_kwargs: Extra keyword arguments passed to pandas.DataFrame.to_csv() or pandas.Series.to_csv().

        Returns:
            dict: Dictionary mapping parameter names ("alpha", "beta", "mu", "tau", etc.) to exported CSV file paths.

        Raises:
            RuntimeError: If model has not been fitted.
        """
        import os

        if not self.is_fitted:
            raise RuntimeError(
                "Model must be fitted before exporting parameters. Call .fit() first."
            )

        os.makedirs(dir_path, exist_ok=True)

        params = self.p_pool_parameters(return_means=return_means)
        out_files = {}

        for param_name, param_val in params.items():
            filename = f"{prefix}{param_name}.csv" if prefix else f"{param_name}.csv"
            filepath = os.path.join(dir_path, filename)
            if isinstance(param_val, (pd.Series, pd.DataFrame)):
                param_val.to_csv(filepath, **to_csv_kwargs)
                out_files[param_name] = os.path.abspath(filepath)
            elif isinstance(param_val, np.ndarray):
                if param_val.ndim <= 2:
                    np.savetxt(filepath, param_val, delimiter=",")
                    out_files[param_name] = os.path.abspath(filepath)
                else:
                    npy_path = filepath.replace(".csv", ".npy")
                    np.save(npy_path, param_val)
                    out_files[param_name] = os.path.abspath(npy_path)

        print(
            f"DegZIB p_pool_export: Successfully exported p_pool CSV parameters to '{os.path.abspath(dir_path)}'."
        )
        return out_files

    export_p_pool = p_pool_export




DegradationZIB = DegZIB


def compute_degradation_zib(
    y,
    x,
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
    **kwargs,
):
    """
    Convenience functional wrapper to fit a DegZIB model and return species occurrence
    or fundamental pool predictions.

    Args:
        y (pandas.DataFrame or numpy.ndarray): Species response matrix (n_sites, n_species).
        x (pandas.DataFrame or numpy.ndarray): Environmental predictor matrix (n_sites, n_env).
        model_type (str, optional): Ecological model type ("gaussian", "linear", "bnn"). Defaults to "gaussian".
        num_factors (int, optional): Number of latent factors. Defaults to 1.
        method (str, optional): Inference method ("svi" or "mcmc"). Defaults to "svi".
        cuda (bool, optional): GPU execution flag. Defaults to False.
        include_latent (bool, optional): If True, includes disruption gate (returns P_realised).
            If False, returns P_pool. Defaults to True.
        return_means (bool, optional): If True, returns posterior means DataFrame. Defaults to True.
        batch_size (int, optional): SVI training mini-batch size. Defaults to None.
        pred_batch_size (int, optional): Chunk size for batch evaluation. Defaults to None.
        categorical_cols (list of str, optional): Categorical feature column names. Defaults to None.
        rescale (str, optional): Rescaling option. Defaults to None.
        **kwargs: Additional hyperparameters.

    Returns:
        pandas.DataFrame or numpy.ndarray: Predicted probability matrix.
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

    model = DegZIB(
        model_type=model_type,
        num_factors=num_factors,
        method=method,
        cuda=cuda,
        **kwargs,
    )

    model.fit(
        y=y,
        x=x,
        categorical_cols=categorical_cols,
        batch_size=batch_size,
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
    **rasterio_kwargs,
):
    """
    Compute pi_zero disruption maps directly from W factor GeoTIFF rasters
    and exported parameter CSV files (gamma_zero and z_j).

    For each species j and pixel (r, c):
        logit(pi_zero,j) = gamma_zero,j + sum_{k=1}^K W_{k, (r,c)} * z_{j, k}
        pi_zero,j = 1 / (1 + exp(-logit(pi_zero,j)))

    Saves each species' resulting map into a separate GeoTIFF raster (.tif) inside out_dir,
    and calculates and saves the mean pixel value across all species as mean_pi_zero.tif
    in mean_out_dir (defaulting to out_dir/mean).

    Args:
        w_tif_paths (list, tuple, or str): File paths to GeoTIFF rasters (e.g. 5 files for 5 W factors),
            or a single file path to a multi-band GeoTIFF raster containing all W factors.
        gamma_zero_csv (str, pandas.Series, or pandas.DataFrame): CSV file path or pandas object
            for baseline species hostility intercepts (gamma_zero).
        z_j_csv (str or pandas.DataFrame): CSV file path or pandas object for species factor loadings (z_j).
        out_dir (str): Output directory path where separate species GeoTIFF rasters will be saved.
        prefix (str, optional): Optional prefix for species raster filenames. Defaults to "".
        mean_out_dir (str, optional): Output directory path for mean_pi_zero.tif. If None, defaults to
            os.path.join(out_dir, "mean").
        nodata (float, default -9999.0): Nodata value written to output rasters for masked pixels.
        dtype (str, default "float32"): Data type of output raster bands.
        **rasterio_kwargs: Extra keyword arguments passed to rasterio.open().

    Returns:
        dict: Dictionary mapping species names and "mean_pi_zero" to absolute file paths of generated GeoTIFF rasters.
    """
    try:
        import rasterio
    except ImportError:
        raise ImportError(
            "rasterio is required to read/write GeoTIFF rasters. "
            "Please install it via 'pip install rasterio'."
        )

    import os
    import numpy as np
    import pandas as pd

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

    # Align z_df with species in gz
    z_df = z_df.loc[species_names]
    z_mat = z_df.to_numpy()  # shape: (n_species, num_factors)
    gz_vec = gz.to_numpy()   # shape: (n_species,)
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

    w_stack = np.stack(w_rasters, axis=0)  # shape: (num_factors, height, width)

    # Determine nodata mask
    nodata_mask = np.zeros((height, width), dtype=bool)
    if input_nodata is not None and not np.isnan(input_nodata):
        for w_arr in w_rasters:
            nodata_mask |= (w_arr == input_nodata)
    for w_arr in w_rasters:
        nodata_mask |= np.isnan(w_arr)

    # 4. Prepare output directory
    abs_out_dir = os.path.abspath(out_dir)
    os.makedirs(abs_out_dir, exist_ok=True)

    out_nodata = nodata if nodata is not None else (input_nodata if input_nodata is not None else -9999.0)

    # 5. Calculate pi_zero for each species and export to separate GeoTIFF
    out_files = {}
    pi_zero_sum = np.zeros((height, width), dtype=np.float64)

    for j, sp_name in enumerate(species_names):
        print(f"Predicting raster for '{sp_name}'...")
        gz_j = gz_vec[j]
        z_j = z_mat[j]

        # logit(pi_zero) = gamma_zero + sum(W_k * z_{j, k})
        logit = np.full((height, width), gz_j, dtype=np.float64)
        for k in range(num_factors):
            logit += w_stack[k] * z_j[k]

        # pi_zero = 1 / (1 + exp(-logit))
        pi_zero_mat_raw = 1.0 / (1.0 + np.exp(-np.clip(logit, -50.0, 50.0)))
        pi_zero_sum += pi_zero_mat_raw

        pi_zero_mat = pi_zero_mat_raw.copy()
        pi_zero_mat[nodata_mask] = out_nodata

        sanitized_name = (
            str(sp_name).replace("/", "_").replace("\\", "_").replace(":", "_")
        )
        sp_filename = f"{prefix}{sanitized_name}.tif" if prefix else f"{sanitized_name}.tif"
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

    # 6. Always output mean pixel value across all species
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

    print(
        f"compute_pi_zero_from_rasters: Successfully calculated pi_zero for {n_species} species "
        f"and mean raster, saved rasters to '{abs_out_dir}' and '{target_mean_dir}'."
    )
    return out_files


def compute_pi_zero_from_csv(
    gamma_zero_csv,
    z_j_csv,
    w_i_csv,
    out_csv=None,
    out_dir=None,
    mean_out_dir=None,
    **to_csv_kwargs,
):
    """
    Recreate / compute interpolated pi_zero disruption matrix directly from parameter CSV files
    or delegation to compute_pi_zero_from_rasters if raster files are supplied.

    Process 2 Recalculation Equation:
        pi_zero,ij = 1 / (1 + exp(-(gamma_zero,j + w_i^T * z_j)))

    Args:
        gamma_zero_csv (str, pandas.Series, or pandas.DataFrame): CSV file path or pandas object
            for baseline species hostility intercepts.
        z_j_csv (str or pandas.DataFrame): CSV file path or pandas object for species factor loadings.
        w_i_csv (str, list, tuple, or pandas.DataFrame): CSV file path, pandas object, or list of TIF file paths
            for spatially interpolated site disruption scores (W factors).
        out_csv (str, optional): Output CSV file path to save the recalculated pi_zero matrix. Defaults to None.
        out_dir (str, optional): Output directory path if w_i_csv consists of TIF file paths. Defaults to None.
        mean_out_dir (str, optional): Output directory path for mean_pi_zero.tif when calculating from rasters.
        **to_csv_kwargs: Extra keyword arguments passed to pandas.DataFrame.to_csv().

    Returns:
        pandas.DataFrame or dict: Recalculated pi_zero disruption matrix (DataFrame),
            or dictionary of exported raster paths if calculating from rasters.
    """
    if isinstance(w_i_csv, (list, tuple)):
        output_directory = out_dir or (os.path.dirname(out_csv) if out_csv else ".")
        return compute_pi_zero_from_rasters(
            w_tif_paths=w_i_csv,
            gamma_zero_csv=gamma_zero_csv,
            z_j_csv=z_j_csv,
            out_dir=output_directory,
            mean_out_dir=mean_out_dir,
        )

    # 1. Load gamma_zero
    if isinstance(gamma_zero_csv, (pd.Series, pd.DataFrame)):
        gz = gamma_zero_csv
    else:
        gz_df = pd.read_csv(gamma_zero_csv, index_col=0)
        gz = gz_df.squeeze()

    # 2. Load z_j
    if isinstance(z_j_csv, pd.DataFrame):
        z_df = z_j_csv
    else:
        z_df = pd.read_csv(z_j_csv, index_col=0)

    # 3. Load w_i (spatially interpolated)
    if isinstance(w_i_csv, pd.DataFrame):
        w_df = w_i_csv
    else:
        w_df = pd.read_csv(w_i_csv, index_col=0)

    if isinstance(gz, pd.DataFrame):
        gz = gz.iloc[:, 0]

    # 4. Recalculate pi_zero using standalone pi_zero math helper
    res_df = pi_zero(gamma_zero=gz, W=w_df, Z=z_df)

    if out_csv is not None:
        import os

        os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
        res_df.to_csv(out_csv, **to_csv_kwargs)
        print(
            f"compute_pi_zero_from_csv: Successfully saved recalculated pi_zero matrix to '{os.path.abspath(out_csv)}'."
        )

    return res_df


pi_zero_from_csv = compute_pi_zero_from_csv
recreate_pi_zero = compute_pi_zero_from_csv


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
    **rasterio_kwargs,
):
    """
    Compute fundamental abiotic suitability maps (P_pool) directly from environmental
    predictor GeoTIFF rasters and exported parameter CSV files.

    Auto-detects model type ("gaussian", "linear", or "bnn") based on provided CSV parameter names/keys
    if model_type is "auto". Reconstructs the model response per pixel and exports single-band
    GeoTIFF rasters for each species to out_dir.

    Args:
        x_tif_paths (list, tuple, str, or Path): File paths to GeoTIFF environmental rasters
            (one file per predictor variable), or a single multi-band GeoTIFF file containing all predictors.
        csv_dir (str, Path, or dict, optional): Directory path containing exported CSV parameter files,
            or a dictionary mapping parameter names ("alpha", "mu", "tau", "beta", etc.) to file paths / DataFrames.
        out_dir (str, optional): Output directory path for generated species GeoTIFF rasters. Defaults to ".".
        alpha_csv (str, Series, or DataFrame, optional): Parameter CSV for alpha.
        beta_csv (str, DataFrame, optional): Parameter CSV for beta.
        mu_csv (str, DataFrame, optional): Parameter CSV for mu.
        tau_csv (str, DataFrame, optional): Parameter CSV for tau.
        w1_csv, b1_csv, w2_csv, b2_csv (optional): Parameter CSVs for BNN model.
        model_type (str, optional): Ecological response model type ("auto", "gaussian", "linear", or "bnn").
            Defaults to "auto".
        y_type (str, optional): Data likelihood type ("presence_absence" or "count"). Defaults to "presence_absence".
        prefix (str, optional): Optional prefix for species raster filenames. Defaults to "".
        nodata (float, default -9999.0): Nodata value written to output rasters for masked pixels.
        dtype (str, default "float32"): Data type of output raster bands.
        **rasterio_kwargs: Extra keyword arguments passed to rasterio.open().

    Returns:
        dict: Dictionary mapping species names to absolute file paths of generated GeoTIFF rasters.
    """
    try:
        import rasterio
    except ImportError:
        raise ImportError(
            "rasterio is required to read/write GeoTIFF rasters. "
            "Please install it via 'pip install rasterio'."
        )

    import os
    import glob
    import numpy as np
    import pandas as pd

    # 1. Resolve parameter CSV sources into a dictionary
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

    # 2. Auto-detect model_type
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
        else:
            df = pd.read_csv(val, index_col=0)
            res = df.squeeze() if is_series else df
        if is_series and isinstance(res, pd.DataFrame):
            res = res.iloc[:, 0]
        return res

    # Extract species and environmental feature metadata
    if model_type == "gaussian":
        alpha_obj = load_param("alpha", is_series=True)
        mu_df = load_param("mu", is_series=False)
        tau_key = "tau" if "tau" in csv_map else "gamma"
        tau_df = load_param(tau_key, is_series=False)

        species_names = list(alpha_obj.index)
        mu_df = mu_df.loc[:, species_names]
        tau_df = tau_df.loc[:, species_names]
        x_env_names = list(mu_df.index)

    elif model_type == "linear":
        alpha_obj = load_param("alpha", is_series=True)
        beta_df = load_param("beta", is_series=False)

        species_names = list(alpha_obj.index)
        beta_df = beta_df.loc[:, species_names]
        x_env_names = list(beta_df.index)

    elif model_type == "bnn":
        w1_df = load_param("w1", is_series=False)
        b1_obj = load_param("b1", is_series=True)
        w2_df = load_param("w2", is_series=False)
        b2_obj = load_param("b2", is_series=True)

        species_names = list(b2_obj.index)
        x_env_names = list(w1_df.index)

    n_env = len(x_env_names)

    # 3. Read environmental rasters (X)
    if isinstance(x_tif_paths, (str, os.PathLike)):
        x_tif_paths = [x_tif_paths]
    else:
        x_tif_paths = list(x_tif_paths)

    x_rasters = []
    height = None
    width = None
    crs = None
    transform = None
    input_nodata = None

    if len(x_tif_paths) == 1 and n_env > 1:
        with rasterio.open(x_tif_paths[0]) as src:
            if src.count != n_env:
                raise ValueError(
                    f"Single input raster '{x_tif_paths[0]}' has {src.count} bands, "
                    f"but model requires {n_env} environmental predictors ({x_env_names})."
                )
            height, width = src.height, src.width
            crs, transform = src.crs, src.transform
            input_nodata = src.nodata
            for b in range(1, n_env + 1):
                x_rasters.append(src.read(b).astype(np.float64))
    else:
        if len(x_tif_paths) != n_env:
            raise ValueError(
                f"Number of input rasters ({len(x_tif_paths)}) does not match "
                f"number of environmental predictors ({n_env}): {x_env_names}."
            )
        for path in x_tif_paths:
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
                x_rasters.append(src.read(1).astype(np.float64))

    x_stack = np.stack(x_rasters, axis=0)  # (n_env, height, width)

    # Determine nodata mask
    nodata_mask = np.zeros((height, width), dtype=bool)
    if input_nodata is not None and not np.isnan(input_nodata):
        for x_arr in x_rasters:
            nodata_mask |= x_arr == input_nodata
    for x_arr in x_rasters:
        nodata_mask |= np.isnan(x_arr)

    # 4. Prepare output directory
    abs_out_dir = os.path.abspath(out_dir)
    os.makedirs(abs_out_dir, exist_ok=True)
    out_nodata = (
        nodata
        if nodata is not None
        else (input_nodata if input_nodata is not None else -9999.0)
    )

    out_files = {}

    # 5. Compute P_pool per species
    if model_type == "linear":
        alpha_vec = alpha_obj.to_numpy()
        beta_mat = beta_df.to_numpy()
        for j, sp_name in enumerate(species_names):
            print(f"Predicting raster for '{sp_name}'...")
            alpha_j = alpha_vec[j]
            beta_j = beta_mat[:, j]
            eta = np.full((height, width), alpha_j, dtype=np.float64)
            for m in range(n_env):
                eta += x_stack[m] * beta_j[m]

            if y_type == "presence_absence":
                p_pool_mat = 1.0 - np.exp(-np.exp(np.clip(eta, -50.0, 50.0)))
            else:
                p_pool_mat = np.exp(np.clip(eta, -50.0, 50.0))

            p_pool_mat[nodata_mask] = out_nodata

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
                dst.write(p_pool_mat.astype(dtype), 1)
                dst.set_band_description(1, f"p_pool_{sp_name}")

            out_files[str(sp_name)] = os.path.abspath(sp_filepath)

    elif model_type == "gaussian":
        alpha_vec = alpha_obj.to_numpy()
        mu_mat = mu_df.to_numpy()
        tau_mat = tau_df.to_numpy()

        for j, sp_name in enumerate(species_names):
            print(f"Predicting raster for '{sp_name}'...")
            alpha_j = alpha_vec[j]
            mu_j = mu_mat[:, j]
            tau_j = tau_mat[:, j]
            eta = np.full((height, width), alpha_j, dtype=np.float64)
            for m in range(n_env):
                diff = x_stack[m] - mu_j[m]
                eta -= tau_j[m] * (diff**2)

            if y_type == "presence_absence":
                p_pool_mat = 1.0 - np.exp(-np.exp(np.clip(eta, -50.0, 50.0)))
            else:
                p_pool_mat = np.exp(np.clip(eta, -50.0, 50.0))

            p_pool_mat[nodata_mask] = out_nodata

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
                dst.write(p_pool_mat.astype(dtype), 1)
                dst.set_band_description(1, f"p_pool_{sp_name}")

            out_files[str(sp_name)] = os.path.abspath(sp_filepath)

    elif model_type == "bnn":
        w1_mat = w1_df.to_numpy()
        b1_vec = b1_obj.to_numpy()
        w2_mat = w2_df.to_numpy()
        b2_vec = b2_obj.to_numpy()

        X_flat = x_stack.reshape(n_env, -1).T
        hidden_flat = np.tanh(X_flat @ w1_mat + b1_vec)
        eta_flat = hidden_flat @ w2_mat + b2_vec

        for j, sp_name in enumerate(species_names):
            print(f"Predicting raster for '{sp_name}'...")
            eta_j = eta_flat[:, j].reshape(height, width)
            if y_type == "presence_absence":
                p_pool_mat = 1.0 - np.exp(-np.exp(np.clip(eta_j, -50.0, 50.0)))
            else:
                p_pool_mat = np.exp(np.clip(eta_j, -50.0, 50.0))


            p_pool_mat[nodata_mask] = out_nodata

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
                dst.write(p_pool_mat.astype(dtype), 1)
                dst.set_band_description(1, f"p_pool_{sp_name}")

            out_files[str(sp_name)] = os.path.abspath(sp_filepath)

    print(
        f"compute_p_pool_from_rasters: Successfully calculated p_pool for {len(species_names)} species "
        f"using '{model_type}' model and exported rasters to '{abs_out_dir}'."
    )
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

    Args:
        pi_zero_input (str, pandas.DataFrame, or numpy.ndarray): Input pi_zero predictions matrix
            or file path to a pi_zero CSV file. Shape: (n_sites, n_species).
        out_path (str): Output directory path or base file path for generated GeoTIFF rasters.
        height (int): Mandatory number of raster rows (nrows).
        width (int): Mandatory number of raster columns (ncols).
        epsg (int or str): Mandatory EPSG projection code (e.g. 4326, 32633, or "EPSG:4326").
        bounds (tuple, optional): Spatial bounding box tuple (min_x, min_y, max_x, max_y).
            Used to construct the Affine transform if transform is not provided.
        transform (rasterio.transform.Affine, optional): Custom raster Affine transform.
        nodata (float, default -9999.0): Nodata value for the raster.
        dtype (str, default "float32"): Data type of output raster bands.
        summary (str, optional): If "mean" or "site_hostility", computes and writes a single-band
            mean site hostility raster.
        prefix (str, optional): Optional prefix for species raster filenames.
        single_file (bool, default False): If True, writes all species into a single multi-band raster.
            Default False writes one GeoTIFF file per species.
        **rasterio_kwargs: Extra keyword arguments passed to rasterio.open().

    Returns:
        dict or str: Dictionary mapping species names to absolute GeoTIFF file paths
                     (or single str if summary="mean" or single_file=True).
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

    import os

    height = int(height)
    width = int(width)
    expected_sites = height * width

    # Load input pi_zero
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

    # Resolve CRS
    if isinstance(epsg, int):
        crs = CRS.from_epsg(epsg)
    elif isinstance(epsg, str):
        if epsg.isdigit():
            crs = CRS.from_epsg(int(epsg))
        else:
            crs = CRS.from_string(epsg)
    else:
        crs = epsg

    # Resolve Transform
    if transform is None:
        if bounds is not None:
            min_x, min_y, max_x, max_y = bounds
            transform = from_bounds(min_x, min_y, max_x, max_y, width, height)
        else:
            transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, float(height))

    # Resolve Output Directory & Filename Stem
    out_path_str = str(out_path)
    if out_path_str.lower().endswith(".tif") or out_path_str.lower().endswith(".tiff"):
        base_dir = os.path.dirname(out_path_str) or "."
        file_stem = os.path.splitext(os.path.basename(out_path_str))[0]
    else:
        base_dir = out_path_str
        file_stem = ""

    os.makedirs(os.path.abspath(base_dir), exist_ok=True)

    # 1. Single-band mean summary raster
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

        abs_path = os.path.abspath(out_file)
        print(f"export_pi_zero_to_raster: Wrote summary mean raster to '{abs_path}'.")
        return abs_path

    # 2. Multi-band single file (if explicitly requested)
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

        abs_path = os.path.abspath(filename)
        print(f"export_pi_zero_to_raster: Wrote multi-band raster to '{abs_path}'.")
        return abs_path

    # 3. Default: One separate single-band GeoTIFF file per species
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

    print(
        f"export_pi_zero_to_raster: Successfully exported {len(out_files)} species GeoTIFF rasters to '{os.path.abspath(base_dir)}'."
    )
    return out_files


pi_zero_to_raster = export_pi_zero_to_raster
pi_zero_to_geotiff = export_pi_zero_to_raster
