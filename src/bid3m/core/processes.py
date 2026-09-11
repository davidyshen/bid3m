import numpy as np
import pandas as pd
import torch
import pyro.distributions as dist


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
