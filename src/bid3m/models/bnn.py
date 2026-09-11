import torch
import pyro
import pyro.distributions as dist
from bid3m.core.processes import observation_dist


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
    pa_scale=1.0,
    po_scale=1.0,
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

    device = (
        X_pa.device
        if X_pa is not None
        else (X_po.device if X_po is not None else X_bg.device)
    )

    if Y_pa is not None:
        n_species = Y_pa.shape[1]
    elif species_idx is not None:
        n_species = int(species_idx.max().item() + 1)
    else:
        raise ValueError("Must provide either Y_pa (PA data) or species_idx (PO data).")

    n_env = (
        X_pa.shape[1]
        if X_pa is not None
        else (X_po.shape[1] if X_po is not None else X_bg.shape[1])
    )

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

            with pyro.poutine.scale(scale=pa_scale):
                pyro.sample(
                    "obs",
                    observation_dist(
                        eta_pool_batch, logit_pi_zero_batch, y_type
                    ).to_event(1),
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
        pyro.factor("po_obs_ll", po_scale * log_lambda_obs.sum())

        # 2. Background quadrature integral over environmental space
        hidden_bg = torch.tanh(torch.matmul(X_bg, w1) + b1)
        env_effect_bg = torch.matmul(hidden_bg, w2) + b2
        log_lambda_bg = alpha_po[None, :] + env_effect_bg
        rate_bg = torch.exp(torch.clamp(log_lambda_bg, -20.0, 20.0))
        integral_bg = rate_bg.mean(dim=0)
        pyro.factor("po_bg_ll", po_scale * (-integral_bg.sum()))
