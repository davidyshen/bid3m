import unittest
import numpy as np
import pandas as pd
import torch
import sys
import os
import tempfile
import rasterio
import warnings
from rasterio.transform import from_bounds

# Add src/ to path so we can import bid3m
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
)

from bid3m.model import (
    infer_y_type,
    prepare_data,
    compute_predictions,
    compute_bid3m,
    BID3M,
    p_pool,
    pi_zero,
    compute_pi_zero_from_csv,
    compute_pi_zero_from_rasters,
    compute_p_pool_from_rasters,
    export_pi_zero_to_raster,
    parse_pa_po_weight,
)


class TestBID3M(unittest.TestCase):
    def setUp(self):
        # Create small mock datasets for testing
        self.n_sites = 20
        self.n_species = 5
        self.n_env = 2

        # Binary PA data
        self.y_binary = pd.DataFrame(
            np.random.randint(0, 2, size=(self.n_sites, self.n_species)),
            index=[f"site_{i}" for i in range(self.n_sites)],
            columns=[f"spec_{j}" for j in range(self.n_species)],
        )

        # Count PA data
        self.y_count = pd.DataFrame(
            np.random.randint(0, 10, size=(self.n_sites, self.n_species)),
            index=[f"site_{i}" for i in range(self.n_sites)],
            columns=[f"spec_{j}" for j in range(self.n_species)],
        )

        # Env predictors (PA)
        self.x = pd.DataFrame(
            np.random.randn(self.n_sites, self.n_env),
            index=[f"site_{i}" for i in range(self.n_sites)],
            columns=[f"env_{j}" for j in range(self.n_env)],
        )

        # Presence-Only (PO) occurrence dataset
        self.n_po_obs = 35
        sp_choices = list(self.y_binary.columns) + list(
            np.random.choice(
                list(self.y_binary.columns),
                size=self.n_po_obs - len(self.y_binary.columns),
            )
        )
        self.po_obs = pd.DataFrame(
            {
                "x": np.random.uniform(0.0, 10.0, size=self.n_po_obs),
                "y": np.random.uniform(0.0, 10.0, size=self.n_po_obs),
                "species": sp_choices,
            },
            index=[f"obs_{i}" for i in range(self.n_po_obs)],
        )
        self.x_po = pd.DataFrame(
            np.random.randn(self.n_po_obs, self.n_env),
            index=self.po_obs.index,
            columns=list(self.x.columns),
        )
        self.bias_po = pd.DataFrame(
            {"V": np.random.randn(self.n_po_obs)},
            index=self.po_obs.index,
        )
        self.bg_po = pd.DataFrame(
            np.random.randn(60, self.n_env),
            index=[f"bg_{i}" for i in range(60)],
            columns=list(self.x.columns),
        )

    def test_infer_y_type_presence_absence(self):
        y_type = infer_y_type(self.y_binary)
        self.assertEqual(y_type, "presence_absence")

        y_tensor = torch.tensor(self.y_binary.values)
        self.assertEqual(infer_y_type(y_tensor), "presence_absence")

    def test_infer_y_type_count(self):
        y_type = infer_y_type(self.y_count)
        self.assertEqual(y_type, "count")

    def test_infer_y_type_invalid(self):
        y_neg = self.y_count.copy()
        y_neg.iloc[0, 0] = -1
        with self.assertRaises(ValueError):
            infer_y_type(y_neg)

        y_nan = self.y_binary.copy().astype(float)
        y_nan.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            infer_y_type(y_nan)

    def test_prepare_data(self):
        data = prepare_data(self.x, self.y_binary, cuda=False)

        x_np = data["x"].cpu().numpy()
        np.testing.assert_array_almost_equal(
            x_np.mean(axis=0), np.zeros(self.n_env), decimal=5
        )
        np.testing.assert_array_almost_equal(
            x_np.std(axis=0, ddof=1), np.ones(self.n_env), decimal=5
        )

        self.assertEqual(data["x"].shape, (self.n_sites, self.n_env))
        self.assertEqual(data["y"].shape, (self.n_sites, self.n_species))
        self.assertEqual(data["x"].dtype, torch.float32)
        self.assertEqual(data["y"].dtype, torch.float32)
        self.assertEqual(list(data["y_columns"]), list(self.y_binary.columns))
        self.assertEqual(list(data["site_index"]), list(self.y_binary.index))

    def test_mcmc_batch_size_constraint(self):
        with self.assertRaises(ValueError):
            compute_bid3m(
                y=self.y_binary,
                x=self.x,
                model_type="linear",
                method="mcmc",
                batch_size=10,
            )

    def test_mcmc_unexpected_kwargs(self):
        model = BID3M(
            model_type="linear",
            num_factors=1,
            method="mcmc",
        )
        model.fit(
            y=self.y_binary,
            x=self.x,
            num_samples=2,
            warmup_steps=2,
            num_iterations=2500,
            lr=0.01,
        )
        self.assertTrue(model.is_fitted)
        self.assertEqual(model.distribution().shape, self.y_binary.shape)

    def test_svi_predictions_shape_and_chunking(self):
        torch.manual_seed(42)
        np.random.seed(42)

        pred_full = compute_bid3m(
            y=self.y_binary,
            x=self.x,
            model_type="linear",
            num_factors=1,
            method="svi",
            num_iterations=20,
            return_means=True,
            pred_batch_size=None,
        )

        torch.manual_seed(42)
        np.random.seed(42)

        pred_chunk = compute_bid3m(
            y=self.y_binary,
            x=self.x,
            model_type="linear",
            num_factors=1,
            method="svi",
            num_iterations=20,
            return_means=True,
            pred_batch_size=5,
        )

        pd.testing.assert_frame_equal(
            pred_full, pred_chunk, check_exact=False, rtol=1e-5, atol=1e-6
        )
        self.assertEqual(pred_full.shape, self.y_binary.shape)

    def test_infer_y_type_categorical(self):
        y_cat = pd.DataFrame(
            [["A", "B"], ["B", "A"]],
            index=["site_0", "site_1"],
            columns=["spec_0", "spec_1"],
        )
        with self.assertRaises(ValueError):
            infer_y_type(y_cat)

    def test_prepare_data_categorical_auto(self):
        x_cat = self.x.copy()
        x_cat["cat_col"] = ["A", "B"] * 10
        x_cat["bool_col"] = [True, False] * 10

        data = prepare_data(x_cat, self.y_binary, cuda=False)
        x_np = data["x"].cpu().numpy()

        self.assertEqual(data["x"].shape, (self.n_sites, 6))
        self.assertEqual(data["x"].dtype, torch.float32)

        dummy_vals = x_np[:, 2:]
        self.assertTrue(np.all(np.isin(dummy_vals, [0.0, 1.0])))

    def test_prepare_data_categorical_explicit(self):
        x_cat = self.x.copy()
        x_cat["landuse"] = [0, 1, 2, 1] * 5

        data = prepare_data(
            x_cat, self.y_binary, categorical_cols=["landuse"], cuda=False
        )
        x_np = data["x"].cpu().numpy()

        self.assertEqual(data["x"].shape, (self.n_sites, 5))
        dummy_vals = x_np[:, 2:]
        self.assertTrue(np.all(np.isin(dummy_vals, [0.0, 1.0])))

    def test_prepare_data_categorical_missing(self):
        with self.assertRaises(ValueError):
            prepare_data(
                self.x, self.y_binary, categorical_cols=["non_existent"], cuda=False
            )

    def test_compute_bid3m_with_categorical(self):
        x_cat = self.x.copy()
        x_cat["landuse"] = [0, 1, 2, 1] * 5

        pred = compute_bid3m(
            y=self.y_binary,
            x=x_cat,
            model_type="linear",
            num_factors=1,
            method="svi",
            num_iterations=20,
            return_means=True,
            categorical_cols=["landuse"],
        )
        self.assertEqual(pred.shape, (self.n_sites, self.n_species))

    def test_pmf_dark_oo_api(self):
        model = BID3M(
            y=self.y_binary,
            x=self.x,
            model_type="linear",
            num_factors=1,
            method="svi",
            num_iterations=20,
        )
        self.assertTrue(model.is_fitted)

        dist_df = model.distribution(return_means=True)
        pool_df = model.pool(return_means=True)
        pi_df = model.pi(return_means=True)
        dark_df = model.dark(return_means=True)

        self.assertIsInstance(dist_df, pd.DataFrame)
        self.assertIsInstance(pool_df, pd.DataFrame)
        self.assertIsInstance(pi_df, pd.DataFrame)
        self.assertIsInstance(dark_df, pd.DataFrame)
        self.assertEqual(dist_df.shape, self.y_binary.shape)
        self.assertEqual(pool_df.shape, self.y_binary.shape)
        self.assertEqual(pi_df.shape, self.y_binary.shape)
        self.assertEqual(dark_df.shape, self.y_binary.shape)

        pd.testing.assert_frame_equal(
            pool_df,
            dist_df + dark_df,
            check_exact=False,
            rtol=1e-5,
            atol=1e-6,
        )

        dist_np = model.distribution(return_means=False)
        pool_np = model.pool(return_means=False)
        pi_np = model.pi(return_means=False)
        dark_np = model.dark(return_means=False)

        self.assertIsInstance(dist_np, np.ndarray)
        self.assertIsInstance(pool_np, np.ndarray)
        self.assertIsInstance(pi_np, np.ndarray)
        self.assertIsInstance(dark_np, np.ndarray)
        self.assertEqual(dist_np.shape[1:], self.y_binary.shape)
        self.assertEqual(pool_np.shape[1:], self.y_binary.shape)
        self.assertEqual(pi_np.shape[1:], self.y_binary.shape)
        self.assertEqual(dark_np.shape[1:], self.y_binary.shape)

        np.testing.assert_allclose(
            pool_np,
            dist_np + dark_np,
            rtol=1e-5,
            atol=1e-6,
        )

        model_small_samples = BID3M(model_type="linear", num_factors=1, method="svi")
        model_small_samples.fit(
            y=self.y_binary, x=self.x, num_iterations=10, num_samples=15
        )
        dist_small_np = model_small_samples.distribution(return_means=False)
        self.assertEqual(dist_small_np.shape[0], 15)

    def test_float_arguments_casting(self):
        model = BID3M(
            model_type="bnn",
            num_factors=1.0,
            method="svi",
            hidden_size=10.0,
        )
        model.fit(
            y=self.y_binary,
            x=self.x,
            num_iterations=2.0,
            num_samples=5.0,
            batch_size=10.0,
        )
        self.assertTrue(model.is_fitted)

        pred = model.distribution(pred_batch_size=5.0, return_means=True)
        self.assertEqual(pred.shape, self.y_binary.shape)

    def test_demo_datasets(self):
        from bid3m import env, survey

        self.assertIsInstance(env, pd.DataFrame)
        self.assertIsInstance(survey, pd.DataFrame)
        self.assertEqual(env.shape, (225, 4))
        self.assertEqual(survey.shape, (225, 100))
        self.assertEqual(
            list(env.columns), ["temperature", "pH", "elevation", "landuse"]
        )
        self.assertTrue(all(col.startswith("sp") for col in survey.columns))

    def test_rescale_options(self):
        model_gaussian = BID3M(model_type="gaussian", num_factors=1, method="svi")
        model_gaussian.fit(y=self.y_binary, x=self.x, num_iterations=10)

        pool_unscaled_df = model_gaussian.pool(return_means=True, rescale=None)
        pool_norm_df = model_gaussian.pool(return_means=True, rescale="normalise")

        for col in pool_norm_df.columns:
            max_val = pool_unscaled_df[col].max()
            if max_val > 0:
                np.testing.assert_allclose(pool_norm_df[col], pool_unscaled_df[col] / max_val)
                self.assertAlmostEqual(pool_norm_df[col].max(), 1.0)

        pool_unscaled_np = model_gaussian.pool(return_means=False, rescale=None)
        pool_norm_np = model_gaussian.pool(return_means=False, rescale="normalise")

        max_vals_np = pool_unscaled_np.max(axis=1, keepdims=True)
        max_vals_np = np.where(max_vals_np == 0, 1.0, max_vals_np)
        expected_norm_np = pool_unscaled_np / max_vals_np
        np.testing.assert_allclose(pool_norm_np, expected_norm_np)

        pool_nsi_df = model_gaussian.pool(return_means=True, rescale="nsi")
        self.assertEqual(pool_nsi_df.shape, self.y_binary.shape)
        self.assertTrue((pool_nsi_df >= 0).all().all())
        self.assertTrue((pool_nsi_df <= 1.0).all().all())

        pool_nsi_np = model_gaussian.pool(return_means=False, rescale="nsi")
        self.assertEqual(pool_nsi_np.shape, pool_unscaled_np.shape)
        self.assertTrue((pool_nsi_np >= 0).all())
        self.assertTrue((pool_nsi_np <= 1.0).all())

        dark_nsi_df = model_gaussian.dark(return_means=True, rescale="nsi")
        pi_df = model_gaussian.pi(return_means=True)
        expected_dark_nsi = pool_nsi_df * pi_df
        pd.testing.assert_frame_equal(dark_nsi_df, expected_dark_nsi)

        model_linear = BID3M(model_type="linear", num_factors=1, method="svi")
        model_linear.fit(y=self.y_binary, x=self.x, num_iterations=5)

        with self.assertRaises(ValueError) as ctx:
            model_linear.pool(rescale="nsi")
        self.assertEqual(str(ctx.exception), "nsi is not allowed for non-gaussian models")

        with self.assertRaises(ValueError) as ctx:
            model_linear.dark(rescale="nsi")
        self.assertEqual(str(ctx.exception), "nsi is not allowed for non-gaussian models")

    def test_cloglog_link_function(self):
        mock_samples = {
            "alpha": torch.tensor([[0.0, -1.0, 1.0, 5.0, -10.0]]),
            "beta": torch.zeros((1, 2, 5)),
            "gamma_zero": torch.zeros((1, 5)),
            "W": torch.zeros((1, self.n_sites, 1)),
            "Z": torch.zeros((1, 5, 1)),
        }
        x_tensor = torch.zeros((self.n_sites, self.n_env))

        pred_tensor = compute_predictions(
            mock_samples,
            x_tensor,
            model_type="linear",
            include_latent=False,
            y_type="presence_absence",
            component="pool",
        )

        pred_np = pred_tensor.squeeze(0).numpy()
        alpha_np = mock_samples["alpha"].squeeze(0).numpy()
        expected_p = 1.0 - np.exp(-np.exp(np.minimum(alpha_np, 15.0)))

        np.testing.assert_allclose(pred_np[0], expected_p, rtol=1e-5, atol=1e-6)
        self.assertTrue(np.all(pred_np >= 0.0))
        self.assertTrue(np.all(pred_np <= 1.0))
        self.assertAlmostEqual(pred_np[0, 0], 1.0 - np.exp(-1.0), places=5)

    def test_derived_metrics(self):
        model = BID3M(model_type="linear", num_factors=1, method="svi")
        model.fit(y=self.y_binary, x=self.x, num_iterations=10)

        pot_div = model.potential_diversity()
        real_div = model.realised_diversity()
        dark_div = model.dark_diversity_site()
        deg_idx = model.degradation_index()
        m_pi0 = model.mean_pi_zero()
        all_metrics = model.derived_metrics()
        cci_val = model.cci()

        self.assertIsInstance(pot_div, pd.Series)
        self.assertIsInstance(real_div, pd.Series)
        self.assertIsInstance(dark_div, pd.Series)
        self.assertIsInstance(deg_idx, pd.Series)
        self.assertIsInstance(m_pi0, pd.Series)
        self.assertIsInstance(cci_val, pd.Series)
        self.assertIsInstance(all_metrics, pd.DataFrame)
        self.assertEqual(len(pot_div), self.n_sites)
        self.assertEqual(all_metrics.shape, (self.n_sites, 6))

        expected_cci = np.log((real_div + 1.0) / (dark_div + 1.0))
        pd.testing.assert_series_equal(
            cci_val,
            pd.Series(expected_cci, index=model.site_index, name="cci"),
            check_names=False,
            check_exact=False,
            rtol=1e-5,
            atol=1e-6,
        )

        pd.testing.assert_series_equal(
            pot_div,
            real_div + dark_div,
            check_names=False,
            check_exact=False,
            rtol=1e-5,
            atol=1e-6,
        )

        pd.testing.assert_series_equal(
            deg_idx,
            dark_div / pot_div,
            check_names=False,
            check_exact=False,
            rtol=1e-5,
            atol=1e-6,
        )

        raw_metrics = model.derived_metrics(return_means=False)
        self.assertIsInstance(raw_metrics, dict)
        self.assertIn("potential_diversity", raw_metrics)
        self.assertIn("degradation_index", raw_metrics)
        self.assertIn("mean_pi_zero", raw_metrics)
        self.assertIn("cci", raw_metrics)

    def test_p_pool_and_pi_zero_standalone(self):
        eta = torch.tensor([0.0, 1.0, -1.0])
        p_val = p_pool(eta_pool=eta)
        expected_p = 1.0 - np.exp(-np.exp([0.0, 1.0, -1.0]))
        np.testing.assert_allclose(p_val.numpy(), expected_p, rtol=1e-5)

        df_eta = pd.DataFrame([[0.0, 1.0], [-1.0, 0.5]], index=["site1", "site2"], columns=["sp1", "sp2"])
        p_df = p_pool(eta_pool=df_eta)
        self.assertIsInstance(p_df, pd.DataFrame)
        self.assertEqual(p_df.shape, (2, 2))
        np.testing.assert_allclose(p_df.to_numpy(), 1.0 - np.exp(-np.exp(df_eta.to_numpy())), rtol=1e-5)

        alpha = pd.Series([0.1, -0.2], index=["sp1", "sp2"])
        beta = pd.DataFrame([[0.5, -0.5]], index=["env1"], columns=["sp1", "sp2"])
        X_df = pd.DataFrame([[1.0], [2.0]], index=["site1", "site2"], columns=["env1"])
        p_lin_df = p_pool(alpha=alpha, beta=beta, X=X_df, model_type="linear")
        self.assertIsInstance(p_lin_df, pd.DataFrame)
        self.assertEqual(p_lin_df.shape, (2, 2))

        mu = pd.DataFrame([[0.0, 0.0]], index=["env1"], columns=["sp1", "sp2"])
        tau = pd.DataFrame([[1.0, 1.0]], index=["env1"], columns=["sp1", "sp2"])
        p_gauss_df = p_pool(alpha=alpha, mu=mu, tau=tau, X=X_df, model_type="gaussian")
        self.assertIsInstance(p_gauss_df, pd.DataFrame)
        self.assertEqual(p_gauss_df.shape, (2, 2))

        logit = torch.tensor([0.0, 2.0, -2.0])
        pi_val = pi_zero(logit_pi_zero=logit)
        expected_pi = 1.0 / (1.0 + np.exp([0.0, -2.0, 2.0]))
        np.testing.assert_allclose(pi_val.numpy(), expected_pi, rtol=1e-5)

    def test_disruption_parameter_exports_and_interpolation(self):
        model = BID3M(y=self.y_binary, x=self.x, model_type="gaussian", num_factors=2, method="svi", num_iterations=15)
        
        gz = model.gamma_zero()
        w = model.w_i()
        z = model.z_j()
        tau_mat = model.tau()
        self.assertIsInstance(tau_mat, pd.DataFrame)
        params = model.disruption_parameters()

        self.assertIsInstance(gz, pd.Series)
        self.assertIsInstance(w, pd.DataFrame)
        self.assertIsInstance(z, pd.DataFrame)
        self.assertIsInstance(params, dict)

        self.assertEqual(len(gz), self.n_species)
        self.assertEqual(w.shape, (self.n_sites, 2))
        self.assertEqual(z.shape, (self.n_species, 2))

        new_sites = [f"new_site_{i}" for i in range(10)]
        w_interpolated = pd.DataFrame(np.random.randn(10, 2), index=new_sites, columns=["w_1", "w_2"])

        pi_zero_new = pi_zero(gamma_zero=gz, W=w_interpolated, Z=z)
        self.assertIsInstance(pi_zero_new, pd.DataFrame)
        self.assertEqual(pi_zero_new.shape, (10, self.n_species))
        self.assertEqual(list(pi_zero_new.index), new_sites)
        self.assertEqual(list(pi_zero_new.columns), list(self.y_binary.columns))

        with tempfile.TemporaryDirectory() as tmp_dir:
            exported_paths = model.pi_export(dir_path=tmp_dir, prefix="test_run_")
            self.assertIn("gamma_zero", exported_paths)
            self.assertIn("w_i", exported_paths)
            self.assertIn("z_j", exported_paths)

            self.assertTrue(os.path.exists(exported_paths["gamma_zero"]))
            self.assertTrue(os.path.exists(exported_paths["w_i"]))
            self.assertTrue(os.path.exists(exported_paths["z_j"]))

            out_csv_path = os.path.join(tmp_dir, "recalculated_pi_zero.csv")
            pi_recreated = compute_pi_zero_from_csv(
                gamma_zero_csv=exported_paths["gamma_zero"],
                z_j_csv=exported_paths["z_j"],
                w_i_csv=exported_paths["w_i"],
                out_csv=out_csv_path,
            )

            n_rows, n_cols = 10, 10
            grid_pi = pd.DataFrame(
                np.random.uniform(0, 1, size=(n_rows * n_cols, self.n_species)),
                index=[f"grid_{i}" for i in range(n_rows * n_cols)],
                columns=[f"sp_{j}" for j in range(self.n_species)],
            )

            raster_dir = os.path.join(tmp_dir, "species_rasters")
            species_tifs = export_pi_zero_to_raster(
                pi_zero_input=grid_pi,
                out_path=raster_dir,
                height=n_rows,
                width=n_cols,
                epsg=4326,
                bounds=(10.0, 50.0, 12.0, 52.0),
            )

            self.assertIsInstance(species_tifs, dict)
            self.assertEqual(len(species_tifs), self.n_species)

            for sp_name, tif_path in species_tifs.items():
                self.assertTrue(os.path.exists(tif_path))
                with rasterio.open(tif_path) as src:
                    self.assertEqual(src.height, n_rows)
                    self.assertEqual(src.width, n_cols)
                    self.assertEqual(src.count, 1)
                    self.assertEqual(src.crs.to_epsg(), 4326)

    def test_species_string_names_model_fit(self):
        y_latin = pd.DataFrame(
            np.random.randint(0, 2, size=(20, 2)),
            index=[f"site_{i}" for i in range(20)],
            columns=["Abies abies", "Pinus sylvestris"],
        )
        x_env = pd.DataFrame(
            np.random.randn(20, 1),
            index=y_latin.index,
            columns=["temp"],
        )

        model = BID3M(y=y_latin, x=x_env, model_type="linear", num_factors=1, method="svi", num_iterations=10)
        gz = model.gamma_zero()
        zj = model.z_j()

        self.assertEqual(list(gz.index), ["Abies abies", "Pinus sylvestris"])
        self.assertEqual(list(zj.index), ["Abies abies", "Pinus sylvestris"])

    def test_compute_pi_zero_from_rasters(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            n_rows, n_cols = 8, 10
            n_factors = 5
            species = ["Species_A", "Species_B", "Species_C"]
            n_species = len(species)

            w_paths = []
            transform = from_bounds(10.0, 50.0, 12.0, 52.0, n_cols, n_rows)
            for k in range(n_factors):
                w_path = os.path.join(tmp_dir, f"w_factor_{k+1}.tif")
                w_data = np.random.randn(n_rows, n_cols).astype(np.float32)
                with rasterio.open(
                    w_path,
                    "w",
                    driver="GTiff",
                    height=n_rows,
                    width=n_cols,
                    count=1,
                    dtype="float32",
                    crs="EPSG:4326",
                    transform=transform,
                ) as dst:
                    dst.write(w_data, 1)
                w_paths.append(w_path)

            gz_df = pd.DataFrame({"gamma_zero": [0.5, -0.2, 1.0]}, index=species)
            z_df = pd.DataFrame(
                np.random.randn(n_species, n_factors),
                index=species,
                columns=[f"factor_{k+1}" for k in range(n_factors)],
            )

            gz_path = os.path.join(tmp_dir, "gamma_zero.csv")
            zj_path = os.path.join(tmp_dir, "z_j.csv")
            gz_df.to_csv(gz_path)
            z_df.to_csv(zj_path)

            custom_mean_dir = os.path.join(tmp_dir, "custom_mean_location")

            res_rasters = compute_pi_zero_from_rasters(
                w_tif_paths=w_paths,
                gamma_zero_csv=gz_path,
                z_j_csv=zj_path,
                out_dir=os.path.join(tmp_dir, "species_rasters"),
                mean_out_dir=custom_mean_dir,
            )

            self.assertIsInstance(res_rasters, dict)
            self.assertEqual(len(res_rasters), n_species + 1)

            for sp_name in species:
                self.assertIn(sp_name, res_rasters)
                tif_path = res_rasters[sp_name]
                self.assertTrue(os.path.exists(tif_path))
                with rasterio.open(tif_path) as src:
                    self.assertEqual(src.height, n_rows)
                    self.assertEqual(src.width, n_cols)
                    self.assertEqual(src.count, 1)
                    self.assertEqual(src.crs.to_epsg(), 4326)
                    arr = src.read(1)
                    self.assertTrue(np.all(arr >= 0.0))
                    self.assertTrue(np.all(arr <= 1.0))

            self.assertIn("mean_pi_zero", res_rasters)
            mean_tif_path = res_rasters["mean_pi_zero"]
            self.assertTrue(os.path.exists(mean_tif_path))

    def test_p_pool_export_gaussian(self):
        model = BID3M(y=self.y_binary, x=self.x, model_type="gaussian", num_factors=1, num_iterations=10)

        alpha = model.alpha()
        mu = model.mu()
        tau = model.tau()
        self.assertIsInstance(alpha, pd.Series)
        self.assertIsInstance(mu, pd.DataFrame)
        self.assertIsInstance(tau, pd.DataFrame)
        self.assertEqual(len(alpha), self.n_species)
        self.assertEqual(mu.shape, (self.n_env, self.n_species))
        self.assertEqual(tau.shape, (self.n_env, self.n_species))

        with tempfile.TemporaryDirectory() as tmp_dir:
            exported_paths = model.p_pool_export(dir_path=tmp_dir, prefix="test_p_pool_")
            self.assertIn("alpha", exported_paths)
            self.assertIn("mu", exported_paths)
            self.assertIn("tau", exported_paths)
            self.assertTrue(os.path.exists(exported_paths["alpha"]))
            self.assertTrue(os.path.exists(exported_paths["mu"]))
            self.assertTrue(os.path.exists(exported_paths["tau"]))

    def test_p_pool_export_linear(self):
        model = BID3M(y=self.y_binary, x=self.x, model_type="linear", num_factors=1, num_iterations=10)
        beta = model.beta()
        self.assertIsInstance(beta, pd.DataFrame)
        self.assertEqual(beta.shape, (self.n_env, self.n_species))

        with tempfile.TemporaryDirectory() as tmp_dir:
            exported_paths = model.p_pool_export(dir_path=tmp_dir)
            self.assertIn("alpha", exported_paths)
            self.assertIn("beta", exported_paths)
            self.assertTrue(os.path.exists(exported_paths["alpha"]))
            self.assertTrue(os.path.exists(exported_paths["beta"]))

    def test_p_pool_export_unfitted_raises(self):
        model = BID3M(model_type="gaussian")
        with self.assertRaises(RuntimeError):
            model.p_pool_export()

    def test_compute_p_pool_from_rasters_gaussian(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            n_rows, n_cols = 6, 8
            n_env = 2
            species = ["Species_1", "Species_2"]
            env_vars = ["temp", "precip"]

            x_paths = []
            transform = from_bounds(0.0, 0.0, 10.0, 10.0, n_cols, n_rows)
            for m, env_name in enumerate(env_vars):
                path = os.path.join(tmp_dir, f"{env_name}.tif")
                data = np.random.uniform(-2, 2, size=(n_rows, n_cols)).astype(np.float32)
                with rasterio.open(
                    path, "w", driver="GTiff", height=n_rows, width=n_cols, count=1,
                    dtype="float32", crs="EPSG:4326", transform=transform
                ) as dst:
                    dst.write(data, 1)
                x_paths.append(path)

            csv_dir = os.path.join(tmp_dir, "csv_exports")
            os.makedirs(csv_dir, exist_ok=True)
            pd.Series([0.1, -0.5], index=species, name="alpha").to_csv(os.path.join(csv_dir, "alpha.csv"))
            pd.DataFrame([[0.0, 1.0], [-1.0, 0.5]], index=env_vars, columns=species).to_csv(os.path.join(csv_dir, "mu.csv"))
            pd.DataFrame([[1.0, 0.8], [0.5, 1.2]], index=env_vars, columns=species).to_csv(os.path.join(csv_dir, "tau.csv"))

            out_dir = os.path.join(tmp_dir, "species_p_pool_rasters")

            res = compute_p_pool_from_rasters(
                x_tif_paths=x_paths,
                csv_dir=csv_dir,
                out_dir=out_dir,
            )

            self.assertIsInstance(res, dict)
            self.assertEqual(len(res), len(species))
            for sp_name in species:
                self.assertIn(sp_name, res)
                self.assertTrue(os.path.exists(res[sp_name]))
                with rasterio.open(res[sp_name]) as src:
                    self.assertEqual((src.height, src.width), (n_rows, n_cols))
                    arr = src.read(1)
                    self.assertTrue(np.all(arr >= 0.0))
                    self.assertTrue(np.all(arr <= 1.0))

    def test_compute_p_pool_from_rasters_linear(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            n_rows, n_cols = 5, 5
            n_env = 2
            species = ["Sp_A", "Sp_B"]
            env_vars = ["x1", "x2"]

            mb_path = os.path.join(tmp_dir, "multiband_env.tif")
            transform = from_bounds(0, 0, 1, 1, n_cols, n_rows)
            with rasterio.open(
                mb_path, "w", driver="GTiff", height=n_rows, width=n_cols, count=n_env,
                dtype="float32", crs="EPSG:4326", transform=transform
            ) as dst:
                dst.write(np.random.randn(n_rows, n_cols).astype(np.float32), 1)
                dst.write(np.random.randn(n_rows, n_cols).astype(np.float32), 2)

            csv_dir = os.path.join(tmp_dir, "csvs")
            os.makedirs(csv_dir, exist_ok=True)
            pd.Series([0.2, 0.3], index=species, name="alpha").to_csv(os.path.join(csv_dir, "alpha.csv"))
            pd.DataFrame([[0.5, -0.2], [0.1, 0.4]], index=env_vars, columns=species).to_csv(os.path.join(csv_dir, "beta.csv"))

            res = compute_p_pool_from_rasters(
                x_tif_paths=mb_path,
                csv_dir=csv_dir,
                out_dir=os.path.join(tmp_dir, "p_pool_out"),
            )
            self.assertEqual(len(res), len(species))
            for sp_name in species:
                self.assertTrue(os.path.exists(res[sp_name]))

    def test_compute_p_pool_from_rasters_bnn_windowed(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            n_rows, n_cols = 10, 8
            n_env = 3
            hidden_size = 4
            species = ["Species_1", "Species_2"]
            env_vars = ["bio1", "bio2", "bio3"]

            mb_path = os.path.join(tmp_dir, "env_3band.tif")
            transform = from_bounds(0, 0, 10, 10, n_cols, n_rows)
            with rasterio.open(
                mb_path, "w", driver="GTiff", height=n_rows, width=n_cols, count=n_env,
                dtype="float32", crs="EPSG:4326", transform=transform
            ) as dst:
                for b in range(n_env):
                    dst.write(np.random.randn(n_rows, n_cols).astype(np.float32), b + 1)

            csv_dir = os.path.join(tmp_dir, "bnn_csvs")
            os.makedirs(csv_dir, exist_ok=True)
            w1 = pd.DataFrame(np.random.randn(n_env, hidden_size), index=env_vars)
            b1 = pd.Series(np.random.randn(hidden_size))
            w2 = pd.DataFrame(np.random.randn(hidden_size, len(species)), columns=species)
            b2 = pd.Series(np.random.randn(len(species)), index=species)

            w1.to_csv(os.path.join(csv_dir, "w1.csv"))
            b1.to_csv(os.path.join(csv_dir, "b1.csv"))
            w2.to_csv(os.path.join(csv_dir, "w2.csv"))
            b2.to_csv(os.path.join(csv_dir, "b2.csv"))

            # Test with small block_size=3 to verify window boundaries
            res = compute_p_pool_from_rasters(
                x_tif_paths=mb_path,
                csv_dir=csv_dir,
                out_dir=os.path.join(tmp_dir, "out_bnn"),
                block_size=3,
            )
            self.assertEqual(len(res), len(species))
            for sp_name in species:
                self.assertTrue(os.path.exists(res[sp_name]))
                with rasterio.open(res[sp_name]) as src:
                    self.assertEqual((src.height, src.width), (n_rows, n_cols))
                    arr = src.read(1)
                    self.assertTrue(np.all(arr >= 0.0) and np.all(arr <= 1.0))

    def test_compute_p_pool_from_rasters_single_species(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            n_rows, n_cols = 6, 6
            n_env = 2
            species = ["Species_A", "Species_B", "Species_C"]
            env_vars = ["e1", "e2"]

            mb_path = os.path.join(tmp_dir, "env.tif")
            transform = from_bounds(0, 0, 1, 1, n_cols, n_rows)
            with rasterio.open(
                mb_path, "w", driver="GTiff", height=n_rows, width=n_cols, count=n_env,
                dtype="float32", crs="EPSG:4326", transform=transform
            ) as dst:
                dst.write(np.random.randn(n_rows, n_cols).astype(np.float32), 1)
                dst.write(np.random.randn(n_rows, n_cols).astype(np.float32), 2)

            csv_dir = os.path.join(tmp_dir, "csvs")
            os.makedirs(csv_dir, exist_ok=True)
            pd.Series([0.1, 0.2, 0.3], index=species, name="alpha").to_csv(os.path.join(csv_dir, "alpha.csv"))
            pd.DataFrame(np.random.randn(n_env, len(species)), index=env_vars, columns=species).to_csv(os.path.join(csv_dir, "beta.csv"))

            # Predict single species only
            res = compute_p_pool_from_rasters(
                x_tif_paths=mb_path,
                csv_dir=csv_dir,
                out_dir=os.path.join(tmp_dir, "single_out"),
                species="Species_B",
                block_size=2,
            )
            self.assertEqual(len(res), 1)
            self.assertIn("Species_B", res)
            self.assertTrue(os.path.exists(res["Species_B"]))
            self.assertFalse(os.path.exists(os.path.join(tmp_dir, "single_out", "Species_A.tif")))

    def test_bid3m_compute_p_pool_from_rasters_method(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            n_rows, n_cols = 4, 4
            n_env = self.x.shape[1]
            mb_path = os.path.join(tmp_dir, "env_model.tif")
            transform = from_bounds(0, 0, 1, 1, n_cols, n_rows)
            with rasterio.open(
                mb_path, "w", driver="GTiff", height=n_rows, width=n_cols, count=n_env,
                dtype="float32", crs="EPSG:4326", transform=transform
            ) as dst:
                for b in range(n_env):
                    dst.write(np.random.randn(n_rows, n_cols).astype(np.float32), b + 1)

            model = BID3M(
                y_pa=self.y_binary,
                x_pa=self.x,
                model_type="bnn",
                hidden_size=3,
                num_iterations=10,
                num_samples=10,
            )
            out_dir = os.path.join(tmp_dir, "model_raster_out")
            res = model.compute_p_pool_from_rasters(
                x_tif_paths=mb_path,
                out_dir=out_dir,
                species=self.y_binary.columns[0],
                block_size=2,
            )
            self.assertEqual(len(res), 1)
            first_sp = self.y_binary.columns[0]
            self.assertIn(first_sp, res)
            self.assertTrue(os.path.exists(res[first_sp]))

    # --- TESTS FOR JOINT ZIB + PPP MODEL ---

    def test_joint_bid3m_svi_gaussian(self):
        """Test joint ZIB + PPP model fitting with Gaussian response."""
        model = BID3M(
            y_pa=self.y_binary,
            x_pa=self.x,
            y_po=self.po_obs,
            x_po=self.x_po,
            bias_po=self.bias_po,
            bg_po=self.bg_po,
            model_type="gaussian",
            num_factors=2,
            method="svi",
            num_iterations=25,
            num_samples=20,
        )
        self.assertTrue(model.is_fitted)
        self.assertTrue(model.is_joint)
        self.assertIsNotNone(model.po_coords)

        # Check PA outputs
        p_pool_df = model.pool()
        pi_df = model.pi()
        dark_df = model.dark()
        realised_df = model.realised()
        self.assertEqual(p_pool_df.shape, self.y_binary.shape)
        self.assertEqual(pi_df.shape, self.y_binary.shape)
        self.assertEqual(dark_df.shape, self.y_binary.shape)
        self.assertEqual(realised_df.shape, self.y_binary.shape)

        # Check parameter accessors
        alpha_pa = model.alpha_pa()
        alpha_po = model.alpha_po()
        mu = model.mu()
        tau = model.tau()
        gz = model.gamma_zero()
        w = model.w_i()
        z = model.z_j()

        self.assertIsInstance(alpha_pa, pd.Series)
        self.assertIsInstance(alpha_po, pd.Series)
        self.assertIsInstance(mu, pd.DataFrame)
        self.assertIsInstance(tau, pd.DataFrame)
        self.assertIsInstance(gz, pd.Series)
        self.assertIsInstance(w, pd.DataFrame)
        self.assertIsInstance(z, pd.DataFrame)

        self.assertEqual(len(alpha_pa), self.n_species)
        self.assertEqual(len(alpha_po), self.n_species)
        self.assertEqual(mu.shape, (self.n_env, self.n_species))
        self.assertEqual(tau.shape, (self.n_env, self.n_species))
        self.assertEqual(w.shape, (self.n_sites, 2))
        self.assertEqual(z.shape, (self.n_species, 2))

        # Check PO intensity prediction on background
        lambda_po_df = model.po_intensity()
        self.assertIsInstance(lambda_po_df, pd.DataFrame)
        self.assertEqual(lambda_po_df.shape, (len(self.bg_po), self.n_species))
        self.assertTrue((lambda_po_df > 0).all().all())

    def test_joint_bid3m_svi_linear(self):
        """Test joint ZIB + PPP model fitting with Linear response."""
        model = BID3M(
            y_pa=self.y_binary,
            x_pa=self.x,
            y_po=self.po_obs,
            x_po=self.x_po,
            bias_po=self.bias_po,
            bg_po=self.bg_po,
            model_type="linear",
            num_factors=1,
            method="svi",
            num_iterations=20,
            num_samples=15,
        )
        self.assertTrue(model.is_fitted)
        self.assertTrue(model.is_joint)

        beta_df = model.beta()
        self.assertIsInstance(beta_df, pd.DataFrame)
        self.assertEqual(beta_df.shape, (self.n_env, self.n_species))
        self.assertEqual(len(model.alpha_po()), self.n_species)
        self.assertEqual(len(model.alpha_pa()), self.n_species)

        # Derived metrics
        metrics = model.derived_metrics()
        self.assertEqual(metrics.shape, (self.n_sites, 6))

    def test_joint_bid3m_svi_bnn(self):
        """Test joint ZIB + PPP model fitting with BNN response."""
        model = BID3M(
            y_pa=self.y_binary,
            x_pa=self.x,
            y_po=self.po_obs,
            x_po=self.x_po,
            bias_po=self.bias_po,
            bg_po=self.bg_po,
            model_type="bnn",
            num_factors=1,
            hidden_size=5,
            method="svi",
            num_iterations=15,
            num_samples=10,
        )
        self.assertTrue(model.is_fitted)
        self.assertTrue(model.is_joint)

        self.assertEqual(len(model.alpha_po()), self.n_species)
        po_int = model.po_intensity()
        self.assertEqual(po_int.shape, (len(self.bg_po), self.n_species))

    def test_joint_bid3m_with_bias(self):
        """Test joint model with observer bias predictors."""
        model = BID3M(
            y_pa=self.y_binary,
            x_pa=self.x,
            y_po=self.po_obs,
            x_po=self.x_po,
            bias_po=self.bias_po,
            bg_po=self.bg_po,
            model_type="linear",
            num_factors=1,
            method="svi",
            num_iterations=20,
            num_samples=10,
        )
        self.assertTrue(model.is_fitted)

        # Check bias parameters
        beta_bias = model.beta_bias()
        self.assertIsNotNone(beta_bias)

        # Intensity with custom bias
        intensity = model.po_intensity(x=self.x_po, bias=self.bias_po)
        self.assertEqual(intensity.shape, (self.n_po_obs, self.n_species))

    def test_joint_bid3m_mcmc(self):
        """Test joint ZIB + PPP model fitting with MCMC (NUTS)."""
        model = BID3M(
            model_type="linear",
            num_factors=1,
            method="mcmc",
        )
        model.fit(
            y_pa=self.y_binary,
            x_pa=self.x,
            y_po=self.po_obs,
            x_po=self.x_po,
            bias_po=self.bias_po,
            bg_po=self.bg_po,
            num_samples=3,
            warmup_steps=3,
            num_chains=1,
        )
        self.assertTrue(model.is_fitted)
        self.assertTrue(model.is_joint)

        samples = model.samples()
        self.assertIn("beta", samples)
        self.assertIn("alpha", samples)
        self.assertIn("alpha_po", samples)
        self.assertIn("gamma_zero", samples)
        self.assertIn("W", samples)
        self.assertIn("Z", samples)

        intensity = model.po_intensity(x=self.x_po)
        self.assertEqual(intensity.shape, (self.n_po_obs, self.n_species))

    def test_sample_data_end_to_end(self):
        """Test end-to-end fitting on the generated sample_data/ CSV files."""
        if not os.path.exists("sample_data/pa_survey.csv"):
            self.skipTest("sample_data not found")

        pa_survey = pd.read_csv("sample_data/pa_survey.csv", index_col=0)
        pa_env = pd.read_csv("sample_data/pa_env.csv", index_col=0)
        po_obs = pd.read_csv("sample_data/po_obs.csv", index_col=0)
        po_env = pd.read_csv("sample_data/po_env.csv", index_col=0)
        po_bias = pd.read_csv("sample_data/po_bias.csv", index_col=0)
        po_bg = pd.read_csv("sample_data/po_background.csv", index_col=0)

        model = BID3M(
            y_pa=pa_survey,
            x_pa=pa_env,
            y_po=po_obs,
            x_po=po_env,
            bias_po=po_bias,
            bg_po=po_bg,
            model_type="gaussian",
            num_factors=2,
            method="svi",
            num_iterations=20,
            num_samples=10,
        )
        self.assertTrue(model.is_fitted)
        self.assertTrue(model.is_joint)

        po_int = model.po_intensity()
        self.assertEqual(po_int.shape, (len(po_bg), pa_survey.shape[1]))
        self.assertEqual(list(po_int.columns), list(pa_survey.columns))

    def test_po_size_mismatch_error(self):
        """Test that mismatched row counts in PO tables raise an informative ValueError."""
        with self.assertRaises(ValueError) as ctx:
            BID3M(
                y_pa=self.y_binary,
                x_pa=self.x,
                y_po=self.po_obs,           # 35 rows
                x_po=self.x_po.iloc[:20],    # 20 rows (mismatched!)
                bias_po=self.bias_po,        # 35 rows
                bg_po=self.bg_po,
                model_type="linear",
            )
        err_msg = str(ctx.exception)
        self.assertIn("Size mismatch in presence-only (PO) data", err_msg)
        self.assertIn("y_po: 35 rows", err_msg)
        self.assertIn("x_po: 20 rows", err_msg)

    def test_po_unmatched_species_error(self):
        """Test that species in y_po not present in y_pa raise an informative ValueError."""
        bad_po_obs = self.po_obs.copy()
        bad_po_obs.iloc[0, bad_po_obs.columns.get_loc("species")] = "NonExistentSpecies"
        with self.assertRaises(ValueError) as ctx:
            BID3M(
                y_pa=self.y_binary,
                x_pa=self.x,
                y_po=bad_po_obs,
                x_po=self.x_po,
                bias_po=self.bias_po,
                bg_po=self.bg_po,
                model_type="linear",
            )
        err_msg = str(ctx.exception)
        self.assertIn("NonExistentSpecies", err_msg)

    def test_po_automatic_nan_filtering(self):
        """Test that NaN values in x_po or bias_po are automatically dropped matching across PO tables."""
        x_po_nan = self.x_po.copy()
        x_po_nan.iloc[0, 0] = np.nan
        x_po_nan.iloc[5, 1] = np.nan

        bias_po_nan = self.bias_po.copy()
        bias_po_nan.iloc[10, 0] = np.nan

        model = BID3M(
            y_pa=self.y_binary,
            x_pa=self.x,
            y_po=self.po_obs,
            x_po=x_po_nan,
            bias_po=bias_po_nan,
            bg_po=self.bg_po,
            model_type="gaussian",
            num_factors=1,
            method="svi",
            num_iterations=10,
            num_samples=5,
        )
        self.assertTrue(model.is_fitted)
        # Check that 3 rows with NaNs were dropped from training PO tensors
        self.assertEqual(len(model.species_idx_train), self.n_po_obs - 3)
        self.assertEqual(len(model.x_po_train_tensor), self.n_po_obs - 3)
        self.assertEqual(len(model.bias_po_train_tensor), self.n_po_obs - 3)

    def test_pa_automatic_nan_filtering_with_warning(self):
        """Test that NaN values in x_pa or y_pa trigger a warning and are dropped simultaneously."""
        x_pa_nan = self.x.copy()
        x_pa_nan.iloc[2, 0] = np.nan
        x_pa_nan.iloc[7, 1] = np.nan

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model = BID3M(
                y_pa=self.y_binary,
                x_pa=x_pa_nan,
                model_type="gaussian",
                num_factors=1,
                method="svi",
                num_iterations=10,
                num_samples=5,
            )
            self.assertTrue(model.is_fitted)
            # Check warning
            warning_messages = [str(item.message) for item in w if issubclass(item.category, UserWarning)]
            self.assertTrue(any("survey site(s) with missing" in msg for msg in warning_messages))
            # Check dropped sites
            self.assertEqual(len(model.x_pa_train_tensor), self.n_sites - 2)
            self.assertEqual(len(model.y_pa_train), self.n_sites - 2)

    def test_raster_silent_parameter(self):
        """Test that silent=True suppresses stdout printing in raster computation functions."""
        import io
        import contextlib

        with tempfile.TemporaryDirectory() as tmp_dir:
            n_rows, n_cols = 4, 4
            species = ["Species_A", "Species_B"]
            n_factors = 2
            transform = from_bounds(0, 0, 4, 4, n_cols, n_rows)

            w_paths = []
            for k in range(n_factors):
                w_path = os.path.join(tmp_dir, f"w_{k+1}.tif")
                with rasterio.open(
                    w_path, "w", driver="GTiff", height=n_rows, width=n_cols, count=1, dtype="float32", transform=transform, crs="EPSG:4326"
                ) as dst:
                    dst.write(np.ones((n_rows, n_cols), dtype=np.float32), 1)
                w_paths.append(w_path)

            gz_df = pd.DataFrame({"gamma_zero": [0.0, 0.0]}, index=species)
            z_df = pd.DataFrame(np.zeros((2, n_factors)), index=species)
            gz_path = os.path.join(tmp_dir, "gz.csv")
            zj_path = os.path.join(tmp_dir, "zj.csv")
            gz_df.to_csv(gz_path)
            z_df.to_csv(zj_path)

            # Test silent=True (no output)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                compute_pi_zero_from_rasters(
                    w_tif_paths=w_paths,
                    gamma_zero_csv=gz_path,
                    z_j_csv=zj_path,
                    out_dir=os.path.join(tmp_dir, "pi_silent"),
                    silent=True,
                )
            self.assertEqual(buf.getvalue().strip(), "")

            # Test silent=False (progress printed)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                compute_pi_zero_from_rasters(
                    w_tif_paths=w_paths,
                    gamma_zero_csv=gz_path,
                    z_j_csv=zj_path,
                    out_dir=os.path.join(tmp_dir, "pi_verbose"),
                    silent=False,
                )
            self.assertIn("Predicting Species_A (1/2)...", buf.getvalue())
            self.assertIn("Predicting Species_B (2/2)...", buf.getvalue())

    def test_nsi_rescaling_in_model_and_rasters(self):
        """Test that rescale='nsi' excludes prevalence and bounds suitability in (0, 1]."""
        model = BID3M(
            y_pa=self.y_binary,
            x_pa=self.x,
            model_type="gaussian",
            num_factors=1,
            method="svi",
            num_iterations=20,
            num_samples=10,
        )

        # 1. Test model.pool(rescale='nsi')
        p_nsi = model.pool(rescale="nsi")
        self.assertEqual(p_nsi.shape, self.y_binary.shape)
        # NSI values must be strictly in (0.0, 1.0]
        self.assertTrue((p_nsi.to_numpy() > 0.0).all())
        self.assertTrue((p_nsi.to_numpy() <= 1.0).all())

        # Test error for non-gaussian models with nsi
        model_lin = BID3M(
            y_pa=self.y_binary,
            x_pa=self.x,
            model_type="linear",
            num_factors=1,
            method="svi",
            num_iterations=10,
            num_samples=5,
        )
        with self.assertRaises(ValueError):
            model_lin.pool(rescale="nsi")

        # 2. Test compute_p_pool_from_rasters with rescale='nsi'
        with tempfile.TemporaryDirectory() as tmp_dir:
            n_rows, n_cols = 5, 5
            n_env = self.n_env
            x_paths = []
            transform = from_bounds(0, 0, 5, 5, n_cols, n_rows)
            for m in range(n_env):
                p = os.path.join(tmp_dir, f"env_{m}.tif")
                with rasterio.open(
                    p, "w", driver="GTiff", height=n_rows, width=n_cols, count=1, dtype="float32", transform=transform, crs="EPSG:4326"
                ) as dst:
                    dst.write(np.zeros((n_rows, n_cols), dtype=np.float32), 1)
                x_paths.append(p)

            params_dir = os.path.join(tmp_dir, "params")
            model.p_pool_export(params_dir)

            res_nsi_files = compute_p_pool_from_rasters(
                x_tif_paths=x_paths,
                csv_dir=params_dir,
                out_dir=os.path.join(tmp_dir, "nsi_rasters"),
                model_type="gaussian",
                rescale="nsi",
                silent=True,
            )

            for sp in self.y_binary.columns:
                self.assertIn(sp, res_nsi_files)
                with rasterio.open(res_nsi_files[sp]) as src:
                    arr = src.read(1)
                    self.assertTrue((arr > 0.0).all())
                    self.assertTrue((arr <= 1.0).all())

    def test_coords_pa_validation_and_spatial_model(self):
        """Test coords_pa header validation, size mismatch, NaN filtering, and spatial model fitting."""
        n_sites = self.n_sites
        coords_valid = pd.DataFrame(
            {"x": np.linspace(10.0, 12.0, n_sites), "y": np.linspace(50.0, 52.0, n_sites)},
            index=self.y_binary.index,
        )

        # 1. Invalid headers test
        coords_bad_cols = pd.DataFrame(
            {"col1": np.zeros(n_sites), "col2": np.zeros(n_sites)},
            index=self.y_binary.index,
        )
        with self.assertRaises(ValueError) as ctx:
            BID3M(
                y_pa=self.y_binary,
                x_pa=self.x,
                coords_pa=coords_bad_cols,
                model_type="gaussian",
            )
        self.assertIn("Spatial data format is not correct", str(ctx.exception))
        self.assertIn("('x', 'y')", str(ctx.exception))

        # 2. Size mismatch test
        coords_bad_len = coords_valid.iloc[:5]
        with self.assertRaises(ValueError) as ctx:
            BID3M(
                y_pa=self.y_binary,
                x_pa=self.x,
                coords_pa=coords_bad_len,
                model_type="gaussian",
            )
        self.assertIn("Size mismatch in presence-absence (PA) spatial data", str(ctx.exception))

        # 3. Synchronous NaN filtering with coords_pa
        coords_with_na = coords_valid.copy()
        coords_with_na.iloc[3, 0] = np.nan
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model_spatial_na = BID3M(
                y_pa=self.y_binary,
                x_pa=self.x,
                coords_pa=coords_with_na,
                model_type="gaussian",
                num_factors=2,
                method="svi",
                num_iterations=10,
                num_samples=5,
            )
            self.assertTrue(model_spatial_na.is_fitted)
            self.assertTrue(model_spatial_na.is_spatial)
            self.assertEqual(len(model_spatial_na.x_pa_train_tensor), n_sites - 1)
            warning_messages = [str(item.message) for item in w if issubclass(item.category, UserWarning)]
            self.assertTrue(any("coords_pa (spatial coordinates)" in msg for msg in warning_messages))

        # 4. Clean spatial model fitting
        model_spatial = BID3M(
            y_pa=self.y_binary,
            x_pa=self.x,
            coords_pa=coords_valid,
            model_type="gaussian",
            num_factors=2,
            method="svi",
            num_iterations=20,
            num_samples=10,
        )
        self.assertTrue(model_spatial.is_fitted)
        self.assertTrue(model_spatial.is_spatial)
        self.assertIn("W", model_spatial.fit_result["samples"])
        w_samples = model_spatial.fit_result["samples"]["W"]
        self.assertEqual(w_samples.shape, (10, n_sites, 2))

        # 5. Test disruption export with spatial W
        with tempfile.TemporaryDirectory() as tmp_dir:
            exported = model_spatial.disruption_export(tmp_dir)
            self.assertIn("w_i", exported)
            self.assertTrue(os.path.exists(exported["w_i"]))
            w_df = pd.read_csv(exported["w_i"], index_col=0)
            self.assertEqual(w_df.shape, (n_sites, 2))

    def test_parse_pa_po_weight(self):
        """Test parse_pa_po_weight helper for tuples, dicts, single dataset, and errors."""
        # 1. Default / None
        w_pa, w_po = parse_pa_po_weight(None, n_pa=100, n_po=1000)
        self.assertEqual(w_pa, 1.0)
        self.assertEqual(w_po, 1.0)

        # 2. Tuple / List format
        w_pa, w_po = parse_pa_po_weight((0.75, 0.25), n_pa=1000, n_po=50000)
        self.assertEqual(w_pa, 1.0)
        self.assertAlmostEqual(w_po, (1000 / 50000) * (0.25 / 0.75), places=6)

        # Integer percentages
        w_pa, w_po = parse_pa_po_weight([75, 25], n_pa=1000, n_po=50000)
        self.assertEqual(w_pa, 1.0)
        self.assertAlmostEqual(w_po, (1000 / 50000) * (0.25 / 0.75), places=6)

        # 50/50 balance
        w_pa, w_po = parse_pa_po_weight((0.5, 0.5), n_pa=500, n_po=5000)
        self.assertEqual(w_pa, 1.0)
        self.assertAlmostEqual(w_po, 0.1, places=6)

        # 3. Dict format
        w_pa, w_po = parse_pa_po_weight({"pa": 0.60, "po": 0.40}, n_pa=200, n_po=1000)
        self.assertEqual(w_pa, 1.0)
        self.assertAlmostEqual(w_po, (200 / 1000) * (0.40 / 0.60), places=6)

        # Dict with zib/ppp alias keys
        w_pa, w_po = parse_pa_po_weight({"zib": 0.80, "ppp": 0.20}, n_pa=100, n_po=1000)
        self.assertEqual(w_pa, 1.0)
        self.assertAlmostEqual(w_po, (100 / 1000) * (0.20 / 0.80), places=6)

        # 4. Single-dataset mode (n_pa=0 or n_po=0)
        w_pa, w_po = parse_pa_po_weight((0.75, 0.25), n_pa=100, n_po=0)
        self.assertEqual((w_pa, w_po), (1.0, 1.0))
        w_pa, w_po = parse_pa_po_weight((0.75, 0.25), n_pa=0, n_po=500)
        self.assertEqual((w_pa, w_po), (1.0, 1.0))

        # 5. Error handling
        with self.assertRaises(ValueError):
            parse_pa_po_weight((0.5, 0.3, 0.2), n_pa=100, n_po=1000)
        with self.assertRaises(ValueError):
            parse_pa_po_weight((-0.5, 1.5), n_pa=100, n_po=1000)
        with self.assertRaises(ValueError):
            parse_pa_po_weight((0, 1), n_pa=100, n_po=1000)
        with self.assertRaises(ValueError):
            parse_pa_po_weight({"pa": 0.5, "invalid": 0.5}, n_pa=100, n_po=1000)
        with self.assertRaises(ValueError):
            parse_pa_po_weight(12345, n_pa=100, n_po=1000)

    def test_joint_bid3m_pa_po_weight_fitting(self):
        """Test fitting joint BID3M models with pa_po_weight specified."""
        n_obs = 60
        n_bg = 40
        y_po = pd.DataFrame({
            "species": np.random.choice(list(self.y_binary.columns), size=n_obs),
            "x": np.random.uniform(0, 10, size=n_obs),
            "y": np.random.uniform(0, 10, size=n_obs),
        })
        x_po = pd.DataFrame(np.random.randn(n_obs, self.n_env), columns=self.x.columns)
        bg_po = pd.DataFrame(np.random.randn(n_bg, self.n_env), columns=self.x.columns)

        # 1. Fit joint Gaussian model with pa_po_weight=(0.75, 0.25)
        model_gauss = BID3M(
            y_pa=self.y_binary,
            x_pa=self.x,
            y_po=y_po,
            x_po=x_po,
            bg_po=bg_po,
            pa_po_weight=(0.75, 0.25),
            model_type="gaussian",
            num_factors=1,
            method="svi",
            num_iterations=15,
            num_samples=10,
        )

        self.assertTrue(model_gauss.is_fitted)
        self.assertTrue(model_gauss.is_joint)
        self.assertEqual(model_gauss.pa_scale, 1.0)
        expected_po_scale = (len(self.y_binary) / n_obs) * (0.25 / 0.75)
        self.assertAlmostEqual(model_gauss.po_scale, expected_po_scale, places=6)

        preds = model_gauss.distribution()
        self.assertEqual(preds.shape, self.y_binary.shape)

        # 2. Fit joint Linear model with dict pa_po_weight={"pa": 0.8, "po": 0.2}
        model_lin = BID3M(
            y_pa=self.y_binary,
            x_pa=self.x,
            y_po=y_po,
            x_po=x_po,
            bg_po=bg_po,
            pa_po_weight={"pa": 0.8, "po": 0.2},
            model_type="linear",
            num_factors=1,
            method="svi",
            num_iterations=15,
            num_samples=10,
        )
        self.assertTrue(model_lin.is_fitted)
        expected_po_scale_lin = (len(self.y_binary) / n_obs) * (0.2 / 0.8)
        self.assertAlmostEqual(model_lin.po_scale, expected_po_scale_lin, places=6)

        # 3. Fit joint BNN model with pa_po_weight=(0.6, 0.4)
        model_bnn = BID3M(
            y_pa=self.y_binary,
            x_pa=self.x,
            y_po=y_po,
            x_po=x_po,
            bg_po=bg_po,
            pa_po_weight=(0.6, 0.4),
            model_type="bnn",
            hidden_size=5,
            num_factors=1,
            method="svi",
            num_iterations=15,
            num_samples=10,
        )
        self.assertTrue(model_bnn.is_fitted)
        expected_po_scale_bnn = (len(self.y_binary) / n_obs) * (0.4 / 0.6)
        self.assertAlmostEqual(model_bnn.po_scale, expected_po_scale_bnn, places=6)

    def test_modular_subpackage_imports(self):
        """Test that all modular subpackages can be imported cleanly and provide expected symbols."""
        from bid3m.core import p_pool, pi_zero, observation_dist, build_hsgp_basis, parse_pa_po_weight
        from bid3m.models import linear_model, gaussian, bnn_model
        from bid3m.inference import fit_svi, fit_mcmc
        from bid3m.data import prepare_data, infer_y_type, compute_p_pool_from_rasters, export_pi_zero_to_raster
        from bid3m.predict import compute_predictions
        from bid3m.api import BID3M, compute_bid3m

        self.assertTrue(callable(p_pool))
        self.assertTrue(callable(pi_zero))
        self.assertTrue(callable(observation_dist))
        self.assertTrue(callable(build_hsgp_basis))
        self.assertTrue(callable(parse_pa_po_weight))
        self.assertTrue(callable(linear_model))
        self.assertTrue(callable(gaussian))
        self.assertTrue(callable(bnn_model))
        self.assertTrue(callable(fit_svi))
        self.assertTrue(callable(fit_mcmc))
        self.assertTrue(callable(prepare_data))
        self.assertTrue(callable(infer_y_type))
        self.assertTrue(callable(compute_p_pool_from_rasters))
        self.assertTrue(callable(export_pi_zero_to_raster))
        self.assertTrue(callable(compute_predictions))
        self.assertTrue(callable(BID3M))
        self.assertTrue(callable(compute_bid3m))


if __name__ == "__main__":
    unittest.main()

