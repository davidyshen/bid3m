import numpy as np
import torch
import pyro
from pyro.infer import SVI, Trace_ELBO, Predictive
from pyro.infer.autoguide import AutoNormal
from pyro.optim import Adam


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
