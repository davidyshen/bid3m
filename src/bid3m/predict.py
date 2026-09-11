import torch
from bid3m.core.processes import p_pool, pi_zero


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
