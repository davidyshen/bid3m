import torch
import pyro
from pyro.infer import MCMC, NUTS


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
