import os
import warnings
import numpy as np
import pandas as pd
import torch
import pyro

from bid3m.core.processes import p_pool, pi_zero
from bid3m.core.spatial import evaluate_hsgp_basis
from bid3m.core.weights import parse_pa_po_weight
from bid3m.models.linear import linear_model
from bid3m.models.gaussian import gaussian
from bid3m.models.bnn import bnn_model
from bid3m.inference.svi import fit_svi
from bid3m.inference.mcmc import fit_mcmc
from bid3m.data.prepare import infer_y_type, prepare_data, transform_env_features
from bid3m.predict import compute_predictions
from bid3m.data.raster import (
    compute_p_pool_from_rasters,
    compute_pi_zero_from_rasters,
    export_pi_zero_to_raster,
)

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
        coords_pa (pandas.DataFrame, numpy.ndarray, or torch.Tensor, optional): Spatial coordinates (x, y) or (lon, lat)
            at PA survey sites for Spatial Autocorrelation (SAC) modeling. Defaults to None (non-spatial model).
        y_po (pandas.DataFrame or pandas.Series, optional): PO observations table (n_obs, columns: x, y, species).
        x_po (pandas.DataFrame or numpy.ndarray, optional): Environmental covariates at PO observation points (n_obs, n_env).
        bias_po (pandas.DataFrame, Series, or numpy.ndarray, optional): Observer / sampling effort bias term V (n_obs, 1).
        bg_po (pandas.DataFrame or numpy.ndarray, optional): Background / quadrature sample points (n_bg, n_env).
        pa_po_weight (tuple, list, or dict, optional): Target relative balance between PA (ZIB) and PO (PPP) data
            (e.g. (0.75, 0.25) or {"pa": 0.75, "po": 0.25}). Automatically scaled by sample sizes (N_pa, N_po). Defaults to None (unweighted).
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
        pa_po_weight=None,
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

        self.pa_po_weight = pa_po_weight if pa_po_weight is not None else po_weights
        self.pa_scale = 1.0
        self.po_scale = 1.0

        self.y_pa_train = None
        self.x_pa_train_tensor = None
        self.species_idx_train = None
        self.x_po_train_tensor = None
        self.bias_po_train_tensor = None
        self.x_bg_train_tensor = None

        self.coords_pa = None
        self.Phi_pa = None
        self.hsgp_basis_info = None
        self.preprocessing_state = None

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
                pa_po_weight=pa_po_weight,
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
        pa_po_weight=None,
        categorical_cols=None,
        batch_size=None,
        y=None,
        x=None,
        po_weights=None,
        x_bias=None,
        strict_po_species=True,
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
            strict_po_species=strict_po_species,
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
        self.preprocessing_state = prepared.get("preprocessing_state", None)

        self.po_coords = prepared.get("po_coords", None)
        self.po_obs_index = prepared.get("po_obs_index", None)
        self.y_columns = prepared["y_columns"]
        self.site_index = prepared["site_index"]
        self.x_columns = prepared["x_columns"]
        self.bias_columns = prepared["bias_columns"]

        # Parse and calculate sample-size scaled likelihood multipliers
        effective_weight = pa_po_weight if pa_po_weight is not None else (self.pa_po_weight if self.pa_po_weight is not None else po_weights)
        n_pa = len(self.y_pa_train) if self.y_pa_train is not None else 0
        n_po = len(self.x_po_train_tensor) if self.x_po_train_tensor is not None else 0
        self.pa_scale, self.po_scale = parse_pa_po_weight(effective_weight, n_pa=n_pa, n_po=n_po)
        self.pa_po_weight = effective_weight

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
                pa_scale=self.pa_scale,
                po_scale=self.po_scale,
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
                pa_scale=self.pa_scale,
                po_scale=self.po_scale,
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
        coords=None,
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

        is_new_x = x is not None
        custom_index = getattr(x, "index", None) if is_new_x else self.site_index

        ref_tensor = (
            self.x_train_tensor
            if self.x_train_tensor is not None
            else self.x_po_train_tensor
        )
        target_device = ref_tensor.device if ref_tensor is not None else torch.device("cpu")

        if is_new_x:
            if isinstance(x, torch.Tensor):
                x_tensor = x.to(dtype=torch.float32, device=target_device)
            elif self.preprocessing_state is not None:
                x_mat = transform_env_features(x, self.preprocessing_state)
                x_tensor = torch.tensor(x_mat, dtype=torch.float32, device=target_device)
            else:
                x_tensor = torch.tensor(
                    np.asarray(x), dtype=torch.float32, device=target_device
                )
        else:
            x_tensor = ref_tensor

        samples = dict(self.fit_result["samples"])
        n_sites = x_tensor.shape[0]

        if is_new_x:
            if self.is_spatial and "B_spatial" in samples:
                if coords is None:
                    raise ValueError(
                        "coords must be provided when predicting at new sites for a spatial model."
                    )
                Phi_new = evaluate_hsgp_basis(
                    coords, self.hsgp_basis_info, device=target_device
                )
                samples["W"] = torch.matmul(
                    Phi_new, samples["B_spatial"].transpose(-1, -2)
                )
            else:
                samples.pop("W", None)

        with torch.no_grad():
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
                    if return_means:
                        preds_list.append(chunk_pred.mean(dim=0).detach().cpu())
                    else:
                        preds_list.append(chunk_pred.detach().cpu())

                concat_dim = 0 if return_means else 1
                pred_np = torch.cat(preds_list, dim=concat_dim).numpy()
            else:
                pred_tensor = compute_predictions(
                    samples=samples,
                    x=x_tensor,
                    model_type=self.model_type,
                    y_type=self.y_type,
                    return_nsi=(rescale == "nsi"),
                    component=component,
                )
                if return_means:
                    pred_np = pred_tensor.mean(dim=0).detach().cpu().numpy()
                else:
                    pred_np = pred_tensor.detach().cpu().numpy()

        if return_means:
            mean_vals = pred_np
            if rescale in ("normalise", "normalize"):
                max_vals = mean_vals.max(axis=0, keepdims=True)
                max_vals = np.where(max_vals == 0, 1.0, max_vals)
                mean_vals = mean_vals / max_vals
            if custom_index is not None and len(custom_index) == n_sites:
                return pd.DataFrame(
                    mean_vals, index=custom_index, columns=self.y_columns
                )
            return pd.DataFrame(mean_vals, columns=self.y_columns)

        if rescale in ("normalise", "normalize"):
            max_vals = pred_np.max(axis=1, keepdims=True)
            max_vals = np.where(max_vals == 0, 1.0, max_vals)
            pred_np = pred_np / max_vals

        return pred_np

    def distribution(
        self, pred_batch_size=None, return_means=True, x=None, coords=None
    ):
        return self._predict(
            component="distribution",
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            x=x,
            coords=coords,
        )

    def realised(
        self, pred_batch_size=None, return_means=True, x=None, coords=None
    ):
        return self._predict(
            component="realised",
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            x=x,
            coords=coords,
        )

    def pi(self, pred_batch_size=None, return_means=True, x=None, coords=None):
        return self._predict(
            component="disruption",
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            x=x,
            coords=coords,
        )

    def pool(
        self,
        pred_batch_size=None,
        return_means=True,
        rescale=None,
        x=None,
        coords=None,
    ):
        return self._predict(
            component="pool",
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            rescale=rescale,
            x=x,
            coords=coords,
        )

    def dark(
        self,
        pred_batch_size=None,
        return_means=True,
        rescale=None,
        x=None,
        coords=None,
    ):
        if rescale == "nsi":
            p_nsi = self.pool(
                pred_batch_size=pred_batch_size,
                return_means=return_means,
                rescale="nsi",
                x=x,
                coords=coords,
            )
            pi_val = self.pi(
                pred_batch_size=pred_batch_size,
                return_means=return_means,
                x=x,
                coords=coords,
            )
            return p_nsi * pi_val

        return self._predict(
            component="dark",
            pred_batch_size=pred_batch_size,
            return_means=return_means,
            rescale=rescale,
            x=x,
            coords=coords,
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
        if not isinstance(x_tensor, torch.Tensor):
            if self.preprocessing_state is not None and isinstance(x_tensor, pd.DataFrame):
                x_mat = transform_env_features(x_tensor, self.preprocessing_state)
            else:
                x_mat = np.asarray(x_tensor)
            x_tensor = torch.tensor(
                x_mat, dtype=torch.float32, device=samples["alpha_po"].device
            )

        if pred_batch_size is not None:
            pred_batch_size = int(pred_batch_size)

        alpha_po_s = samples["alpha_po"].squeeze()
        if alpha_po_s.dim() == 1:
            alpha_po_s = alpha_po_s[None, :]  # (n_samples, n_species)
        n_sites = x_tensor.shape[0]

        bias_tensor = None
        beta_b = None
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

        def _eval_po_chunk(x_chunk, bias_chunk):
            if self.model_type == "linear":
                beta_s = samples["beta"].squeeze()
                if beta_s.dim() == 2:
                    beta_s = beta_s[None, :, :]
                env_effect = torch.einsum("ij,sjk->sik", x_chunk, beta_s)
            elif self.model_type == "gaussian":
                mu_s = samples["mu"].squeeze()
                tau = samples.get("tau", samples.get("gamma"))
                tau_s = tau.squeeze()
                if mu_s.dim() == 2:
                    mu_s = mu_s[None, :, :]
                    tau_s = tau_s[None, :, :]
                diff = x_chunk[None, :, :, None] - mu_s[:, None, :, :]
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
                    torch.einsum("ij,sjh->sih", x_chunk, w1_s) + b1_s[:, None, :]
                )
                env_effect = torch.einsum("sih,shk->sik", hidden, w2_s) + b2_s[:, None, :]
            else:
                raise ValueError(f"Unknown model_type: {self.model_type}")

            log_lambda = alpha_po_s[:, None, :] + env_effect
            if bias_chunk is not None and beta_b is not None:
                if bias_chunk.dim() == 1:
                    bias_effect = bias_chunk[None, :, None] * beta_b[:, None, :]
                else:
                    bias_effect = torch.einsum("ij,sjk->sik", bias_chunk, beta_b)
                log_lambda = log_lambda + bias_effect

            rate_tensor = torch.exp(torch.clamp(log_lambda, -20.0, 20.0))
            if return_means:
                return rate_tensor.mean(dim=0).detach().cpu().numpy()
            return rate_tensor.detach().cpu().numpy()

        with torch.no_grad():
            if pred_batch_size is not None and pred_batch_size < n_sites:
                rate_chunks = []
                for start in range(0, n_sites, pred_batch_size):
                    end = min(start + pred_batch_size, n_sites)
                    x_chunk = x_tensor[start:end]
                    bias_chunk = bias_tensor[start:end] if bias_tensor is not None else None
                    rate_chunks.append(_eval_po_chunk(x_chunk, bias_chunk))
                concat_axis = 0 if return_means else 1
                rate_np = np.concatenate(rate_chunks, axis=concat_axis)
            else:
                rate_np = _eval_po_chunk(x_tensor, bias_tensor)

        if return_means:
            mean_rate = rate_np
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


