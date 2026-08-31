import unittest
import numpy as np
import pandas as pd
import torch
import sys
import os

# Add src/ to path so we can import degradation_zib
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
)

from degradation_zib.model import (
    infer_y_type,
    prepare_data,
    compute_predictions,
    compute_degradation_zib,
    DegZIB,
    DegradationZIB,
        p_pool,
    pi_zero,
)


class TestDegradationZIB(unittest.TestCase):
    def setUp(self):
        # Create small mock datasets for testing
        self.n_sites = 20
        self.n_species = 5
        self.n_env = 2

        # Binary data
        self.y_binary = pd.DataFrame(
            np.random.randint(0, 2, size=(self.n_sites, self.n_species)),
            index=[f"site_{i}" for i in range(self.n_sites)],
            columns=[f"spec_{j}" for j in range(self.n_species)],
        )

        # Count data
        self.y_count = pd.DataFrame(
            np.random.randint(0, 10, size=(self.n_sites, self.n_species)),
            index=[f"site_{i}" for i in range(self.n_sites)],
            columns=[f"spec_{j}" for j in range(self.n_species)],
        )

        # Env predictors
        self.x = pd.DataFrame(
            np.random.randn(self.n_sites, self.n_env),
            index=[f"site_{i}" for i in range(self.n_sites)],
            columns=[f"env_{j}" for j in range(self.n_env)],
        )

    def test_infer_y_type_presence_absence(self):
        # Binary dataframe should be inferred as presence_absence
        y_type = infer_y_type(self.y_binary)
        self.assertEqual(y_type, "presence_absence")

        # Binary torch tensor should also work
        y_tensor = torch.tensor(self.y_binary.values)
        self.assertEqual(infer_y_type(y_tensor), "presence_absence")

    def test_infer_y_type_count(self):
        # Count dataframe should be inferred as count
        y_type = infer_y_type(self.y_count)
        self.assertEqual(y_type, "count")

    def test_infer_y_type_invalid(self):
        # Negative values should raise ValueError
        y_neg = self.y_count.copy()
        y_neg.iloc[0, 0] = -1
        with self.assertRaises(ValueError):
            infer_y_type(y_neg)

        # NaN values should raise ValueError
        y_nan = self.y_binary.copy().astype(float)
        y_nan.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            infer_y_type(y_nan)

    def test_prepare_data(self):
        data = prepare_data(self.x, self.y_binary, cuda=False)

        # Check standardisation of x (uses ddof=1 by default in pandas)
        x_np = data["x"].cpu().numpy()
        np.testing.assert_array_almost_equal(
            x_np.mean(axis=0), np.zeros(self.n_env), decimal=5
        )
        np.testing.assert_array_almost_equal(
            x_np.std(axis=0, ddof=1), np.ones(self.n_env), decimal=5
        )

        # Check shapes and types
        self.assertEqual(data["x"].shape, (self.n_sites, self.n_env))
        self.assertEqual(data["y"].shape, (self.n_sites, self.n_species))
        self.assertEqual(data["x"].dtype, torch.float32)
        self.assertEqual(data["y"].dtype, torch.float32)
        self.assertEqual(list(data["y_columns"]), list(self.y_binary.columns))
        self.assertEqual(list(data["site_index"]), list(self.y_binary.index))

    def test_mcmc_batch_size_constraint(self):
        # Should raise ValueError when batch_size is provided with method='mcmc'
        with self.assertRaises(ValueError):
            compute_degradation_zib(
                y=self.y_binary,
                x=self.x,
                model_type="linear",
                method="mcmc",
                batch_size=10,
            )

    def test_mcmc_unexpected_kwargs(self):
        # MCMC should run and ignore SVI-specific keyword arguments without raising TypeError
        # We run with very few samples and warmup steps so it runs quickly
        model = DegZIB(
            model_type="linear",
            num_factors=1,
            method="mcmc",
        )
        model.fit(
            y=self.y_binary,
            x=self.x,
            num_samples=2,
            warmup_steps=2,
            num_iterations=2500,  # SVI parameter, should be ignored
            lr=0.01,              # SVI parameter, should be ignored
        )
        self.assertTrue(model.is_fitted)
        self.assertEqual(model.distribution().shape, self.y_binary.shape)

    def test_svi_predictions_shape_and_chunking(self):
        # Fix seeds for reproducibility
        torch.manual_seed(42)
        np.random.seed(42)

        # Run full-batch prediction
        pred_full = compute_degradation_zib(
            y=self.y_binary,
            x=self.x,
            model_type="linear",
            num_factors=1,
            method="svi",
            num_iterations=20,
            return_means=True,
            pred_batch_size=None,
        )

        # Reset seed to get identical fit
        torch.manual_seed(42)
        np.random.seed(42)

        # Run chunked prediction (batch size 5)
        pred_chunk = compute_degradation_zib(
            y=self.y_binary,
            x=self.x,
            model_type="linear",
            num_factors=1,
            method="svi",
            num_iterations=20,
            return_means=True,
            pred_batch_size=5,
        )

        # Compare outcomes (allow small floating-point differences)
        pd.testing.assert_frame_equal(
            pred_full, pred_chunk, check_exact=False, rtol=1e-5, atol=1e-6
        )
        self.assertEqual(pred_full.shape, self.y_binary.shape)

    def test_infer_y_type_categorical(self):
        # Dataframe with categorical (non-numeric) input
        y_cat = pd.DataFrame(
            [["A", "B"], ["B", "A"]],
            index=["site_0", "site_1"],
            columns=["spec_0", "spec_1"],
        )
        # Should raise ValueError as categorical is not supported yet
        with self.assertRaises(ValueError):
            infer_y_type(y_cat)

    def test_prepare_data_categorical_auto(self):
        # Create a df with categorical types: category, object, bool
        x_cat = self.x.copy()
        x_cat["cat_col"] = ["A", "B"] * 10
        x_cat["bool_col"] = [True, False] * 10

        data = prepare_data(x_cat, self.y_binary, cuda=False)
        x_np = data["x"].cpu().numpy()

        # Original 2 float columns + 'cat_col' (A, B -> 2 dummy cols) + 'bool_col' (False, True -> 2 dummy cols)
        # So we should have 2 (continuous) + 2 (dummies for cat_col) + 2 (dummies for bool_col) = 6 columns
        self.assertEqual(data["x"].shape, (self.n_sites, 6))
        self.assertEqual(data["x"].dtype, torch.float32)

        # Continuous columns should be standardized, dummy columns should NOT be standardized (should remain 0.0 or 1.0)
        # Dummy columns are located at the end: columns 2, 3, 4, 5
        dummy_vals = x_np[:, 2:]
        self.assertTrue(np.all(np.isin(dummy_vals, [0.0, 1.0])))

    def test_prepare_data_categorical_explicit(self):
        # Create a df with a label encoded column (integer)
        x_cat = self.x.copy()
        x_cat["landuse"] = [0, 1, 2, 1] * 5  # integer, but we specify it as categorical

        # Run preparation specifying landuse as categorical
        data = prepare_data(
            x_cat, self.y_binary, categorical_cols=["landuse"], cuda=False
        )
        x_np = data["x"].cpu().numpy()

        # 2 float columns + 3 dummy columns for landuse (0, 1, 2) = 5 columns
        self.assertEqual(data["x"].shape, (self.n_sites, 5))

        # Verify dummy columns (columns 2, 3, 4) contain only 0 and 1
        dummy_vals = x_np[:, 2:]
        self.assertTrue(np.all(np.isin(dummy_vals, [0.0, 1.0])))

    def test_prepare_data_categorical_missing(self):
        # Specifying a column not in x should raise ValueError
        with self.assertRaises(ValueError):
            prepare_data(
                self.x, self.y_binary, categorical_cols=["non_existent"], cuda=False
            )

    def test_compute_degradation_zib_with_categorical(self):
        # Smoke test to fit models with categorical environmental variables
        x_cat = self.x.copy()
        x_cat["landuse"] = [0, 1, 2, 1] * 5

        pred = compute_degradation_zib(
            y=self.y_binary,
            x=x_cat,
            model_type="linear",
            num_factors=1,
            method="svi",
            num_iterations=20,
            return_means=True,
            categorical_cols=["landuse"],
        )

        # Shape should match sites x species
        self.assertEqual(pred.shape, (self.n_sites, self.n_species))

    def test_pmf_dark_oo_api(self):
        # Direct initialization with data (fits automatically upon init)
        model = DegZIB(y=self.y_binary, x=self.x, model_type="linear", num_factors=1, method="svi", num_iterations=20)
        self.assertTrue(model.is_fitted)

        # Test Return Means = True (DataFrames)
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

        # Verify zero-inflated probability identities on DataFrame:
        # P(Realised) = P(Pool) * (1.0 - pi_zero)
        # P(Dark) = P(Pool) * pi_zero
        # P(Realised) + P(Dark) = P(Pool)
        pd.testing.assert_frame_equal(
            pool_df,
            dist_df + dark_df,
            check_exact=False,
            rtol=1e-5,
            atol=1e-6,
        )

        # Test Return Means = False (Numpy Arrays)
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

        # Verify sample-wise probability identity: P(Realised) + P(Dark) = P(Pool)
        np.testing.assert_allclose(
            pool_np,
            dist_np + dark_np,
            rtol=1e-5,
            atol=1e-6,
        )

        # Test num_samples specified in fit
        model_small_samples = DegZIB(model_type="linear", num_factors=1, method="svi")
        model_small_samples.fit(
            y=self.y_binary, x=self.x, num_iterations=10, num_samples=15
        )
        dist_small_np = model_small_samples.distribution(return_means=False)
        self.assertEqual(dist_small_np.shape[0], 15)

    def test_float_arguments_casting(self):
        # Pass float inputs for num_factors, num_iterations, num_samples, hidden_size to test casting logic
        # (similar to what R/reticulate sends by default)
        model = DegZIB(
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

        # Test with prediction batch size as float
        pred = model.distribution(pred_batch_size=5.0, return_means=True)
        self.assertEqual(pred.shape, self.y_binary.shape)

    def test_demo_datasets(self):
        from degradation_zib import env, survey

        self.assertIsInstance(env, pd.DataFrame)
        self.assertIsInstance(survey, pd.DataFrame)
        self.assertEqual(env.shape, (225, 4))
        self.assertEqual(survey.shape, (225, 100))
        self.assertEqual(
            list(env.columns), ["temperature", "pH", "elevation", "landuse"]
        )
        self.assertTrue(all(col.startswith("sp") for col in survey.columns))

    def test_rescale_options(self):
        # Fit a Gaussian model
        model_gaussian = DegZIB(model_type="gaussian", num_factors=1, method="svi")
        model_gaussian.fit(y=self.y_binary, x=self.x, num_iterations=10)

        # 1. Test normalise option (DataFrame and NumPy)
        pool_unscaled_df = model_gaussian.pool(return_means=True, rescale=None)
        pool_norm_df = model_gaussian.pool(return_means=True, rescale="normalise")

        # Verify columns are divided by their maximums
        for col in pool_norm_df.columns:
            max_val = pool_unscaled_df[col].max()
            if max_val > 0:
                np.testing.assert_allclose(pool_norm_df[col], pool_unscaled_df[col] / max_val)
                # Max value should be exactly 1.0
                self.assertAlmostEqual(pool_norm_df[col].max(), 1.0)

        # Test normalise option with NumPy array output
        pool_unscaled_np = model_gaussian.pool(return_means=False, rescale=None)
        pool_norm_np = model_gaussian.pool(return_means=False, rescale="normalise")

        max_vals_np = pool_unscaled_np.max(axis=1, keepdims=True)
        max_vals_np = np.where(max_vals_np == 0, 1.0, max_vals_np)
        expected_norm_np = pool_unscaled_np / max_vals_np
        np.testing.assert_allclose(pool_norm_np, expected_norm_np)

        # 2. Test nsi option (DataFrame and NumPy)
        pool_nsi_df = model_gaussian.pool(return_means=True, rescale="nsi")
        self.assertEqual(pool_nsi_df.shape, self.y_binary.shape)
        # NSI must be between 0 and 1 (exponential of a negative sum)
        self.assertTrue((pool_nsi_df >= 0).all().all())
        self.assertTrue((pool_nsi_df <= 1.0).all().all())

        pool_nsi_np = model_gaussian.pool(return_means=False, rescale="nsi")
        self.assertEqual(pool_nsi_np.shape, pool_unscaled_np.shape)
        self.assertTrue((pool_nsi_np >= 0).all())
        self.assertTrue((pool_nsi_np <= 1.0).all())

        # Test dark with rescale="nsi"
        dark_nsi_df = model_gaussian.dark(return_means=True, rescale="nsi")
        pi_df = model_gaussian.pi(return_means=True)
        expected_dark_nsi = pool_nsi_df * pi_df
        pd.testing.assert_frame_equal(dark_nsi_df, expected_dark_nsi)

        # 3. Test nsi constraints with non-Gaussian model
        model_linear = DegZIB(model_type="linear", num_factors=1, method="svi")
        model_linear.fit(y=self.y_binary, x=self.x, num_iterations=5)

        with self.assertRaises(ValueError) as ctx:
            model_linear.pool(rescale="nsi")
        self.assertEqual(str(ctx.exception), "nsi is not allowed for non-gaussian models")

        with self.assertRaises(ValueError) as ctx:
            model_linear.dark(rescale="nsi")
        self.assertEqual(str(ctx.exception), "nsi is not allowed for non-gaussian models")

    def test_cloglog_link_function(self):
        # Verify compute_predictions uses cloglog link: p = 1 - exp(-exp(eta))
        mock_samples = {
            "alpha": torch.tensor([[0.0, -1.0, 1.0, 5.0, -10.0]]),
            "beta": torch.zeros((1, 2, 5)),
            "gamma_zero": torch.zeros((1, 5)),
            "W": torch.zeros((1, self.n_sites, 1)),
            "Z": torch.zeros((1, 5, 1)),
        }
        x_tensor = torch.zeros((self.n_sites, self.n_env))

        # Predict for linear model with presence_absence (component="pool")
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

        # Expected formula for cloglog: 1 - exp(-exp(alpha))
        expected_p = 1.0 - np.exp(-np.exp(np.minimum(alpha_np, 15.0)))

        np.testing.assert_allclose(pred_np[0], expected_p, rtol=1e-5, atol=1e-6)

        # Check bounds: all probabilities must be strictly in [0, 1]
        self.assertTrue(np.all(pred_np >= 0.0))
        self.assertTrue(np.all(pred_np <= 1.0))

        # Compare cloglog vs logit at alpha=0.0: cloglog(0) = 1 - exp(-1) ~ 0.63212, whereas sigmoid(0) = 0.5
        self.assertAlmostEqual(pred_np[0, 0], 1.0 - np.exp(-1.0), places=5)
        self.assertNotAlmostEqual(pred_np[0, 0], 0.5, places=3)

    def test_derived_metrics(self):
        model = DegZIB(model_type="linear", num_factors=1, method="svi")
        model.fit(y=self.y_binary, x=self.x, num_iterations=10)

        # Test dataframe outputs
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
        self.assertIn("cci", all_metrics.columns)

        # Check CCI calculation = log((realised + 1) / (dark + 1))
        expected_cci = np.log((real_div + 1.0) / (dark_div + 1.0))
        pd.testing.assert_series_equal(
            cci_val,
            pd.Series(expected_cci, index=model.site_index, name="cci"),
            check_names=False,
            check_exact=False,
            rtol=1e-5,
            atol=1e-6,
        )

        # Check identities: Potential = Realised + Dark
        pd.testing.assert_series_equal(
            pot_div,
            real_div + dark_div,
            check_names=False,
            check_exact=False,
            rtol=1e-5,
            atol=1e-6,
        )

        # Check Degradation Index = Dark / Potential
        pd.testing.assert_series_equal(
            deg_idx,
            dark_div / pot_div,
            check_names=False,
            check_exact=False,
            rtol=1e-5,
            atol=1e-6,
        )

        # Test raw samples outputs (return_means=False)
        raw_metrics = model.derived_metrics(return_means=False)
        self.assertIsInstance(raw_metrics, dict)
        self.assertIn("potential_diversity", raw_metrics)
        self.assertIn("degradation_index", raw_metrics)
        self.assertIn("mean_pi_zero", raw_metrics)
        self.assertIn("cci", raw_metrics)

    def test_p_pool_and_pi_zero_standalone(self):
        # 1. Test p_pool with direct custom non-linear eta tensor
        eta = torch.tensor([0.0, 1.0, -1.0])
        p_val = p_pool(eta_pool=eta)
        expected_p = 1.0 - np.exp(-np.exp([0.0, 1.0, -1.0]))
        np.testing.assert_allclose(p_val.numpy(), expected_p, rtol=1e-5)

        # Test p_pool with custom non-linear pandas DataFrame eta
        df_eta = pd.DataFrame([[0.0, 1.0], [-1.0, 0.5]], index=["site1", "site2"], columns=["sp1", "sp2"])
        p_df = p_pool(eta_pool=df_eta)
        self.assertIsInstance(p_df, pd.DataFrame)
        self.assertEqual(p_df.shape, (2, 2))
        np.testing.assert_allclose(p_df.to_numpy(), 1.0 - np.exp(-np.exp(df_eta.to_numpy())), rtol=1e-5)

        # Test linear response parameters in p_pool
        alpha = pd.Series([0.1, -0.2], index=["sp1", "sp2"])
        beta = pd.DataFrame([[0.5, -0.5]], index=["env1"], columns=["sp1", "sp2"])
        X_df = pd.DataFrame([[1.0], [2.0]], index=["site1", "site2"], columns=["env1"])
        p_lin_df = p_pool(alpha=alpha, beta=beta, X=X_df, model_type="linear")
        self.assertIsInstance(p_lin_df, pd.DataFrame)
        self.assertEqual(p_lin_df.shape, (2, 2))

        # Test gaussian response parameters in p_pool with tau
        mu = pd.DataFrame([[0.0, 0.0]], index=["env1"], columns=["sp1", "sp2"])
        tau = pd.DataFrame([[1.0, 1.0]], index=["env1"], columns=["sp1", "sp2"])
        p_gauss_df = p_pool(alpha=alpha, mu=mu, tau=tau, X=X_df, model_type="gaussian")
        self.assertIsInstance(p_gauss_df, pd.DataFrame)
        self.assertEqual(p_gauss_df.shape, (2, 2))

        # 2. Test pi_zero with direct logit tensor
        logit = torch.tensor([0.0, 2.0, -2.0])
        pi_val = pi_zero(logit_pi_zero=logit)
        expected_pi = 1.0 / (1.0 + np.exp([0.0, -2.0, 2.0]))
        np.testing.assert_allclose(pi_val.numpy(), expected_pi, rtol=1e-5)

    def test_disruption_parameter_exports_and_interpolation(self):
        model = DegZIB(y=self.y_binary, x=self.x, model_type="gaussian", num_factors=2, method="svi", num_iterations=15)
        
        # Test exports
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

        # Simulate spatial interpolation of w to 10 new sites
        new_sites = [f"new_site_{i}" for i in range(10)]
        w_interpolated = pd.DataFrame(np.random.randn(10, 2), index=new_sites, columns=["w_1", "w_2"])

        # Recalculate pi_zero for new spatially interpolated site scores
        pi_zero_new = pi_zero(gamma_zero=gz, W=w_interpolated, Z=z)
        self.assertIsInstance(pi_zero_new, pd.DataFrame)
        self.assertEqual(pi_zero_new.shape, (10, self.n_species))
        self.assertEqual(list(pi_zero_new.index), new_sites)
        self.assertEqual(list(pi_zero_new.columns), list(self.y_binary.columns))
        # Test pi_export method saving CSV files
        import tempfile

        with tempfile.TemporaryDirectory() as tmp_dir:
            exported_paths = model.pi_export(dir_path=tmp_dir, prefix="test_run_")
            self.assertIn("gamma_zero", exported_paths)
            self.assertIn("w_i", exported_paths)
            self.assertIn("z_j", exported_paths)

            self.assertTrue(os.path.exists(exported_paths["gamma_zero"]))
            self.assertTrue(os.path.exists(exported_paths["w_i"]))
            self.assertTrue(os.path.exists(exported_paths["z_j"]))

            # Verify compute_pi_zero_from_csv recalculation from CSV files
            from degradation_zib import compute_pi_zero_from_csv

            out_csv_path = os.path.join(tmp_dir, "recalculated_pi_zero.csv")
            pi_recreated = compute_pi_zero_from_csv(
                gamma_zero_csv=exported_paths["gamma_zero"],
                z_j_csv=exported_paths["z_j"],
                w_i_csv=exported_paths["w_i"],
                out_csv=out_csv_path,
            )

            # Test export_pi_zero_to_raster generating 1 file per species
            from degradation_zib import export_pi_zero_to_raster

            # Generate grid pi_zero for 10x10 = 100 sites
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

            import rasterio

            for sp_name, tif_path in species_tifs.items():
                self.assertTrue(os.path.exists(tif_path))
                with rasterio.open(tif_path) as src:
                    self.assertEqual(src.height, n_rows)
                    self.assertEqual(src.width, n_cols)
                    self.assertEqual(src.count, 1)  # Single-band per species
                    self.assertEqual(src.crs.to_epsg(), 4326)

            # Test species names with spaces (e.g., "Abies abies")
            grid_pi_species = pd.DataFrame(
                np.random.uniform(0, 1, size=(n_rows * n_cols, 2)),
                index=[f"grid_{i}" for i in range(n_rows * n_cols)],
                columns=["Abies abies", "Pinus sylvestris"],
            )

            species_space_tifs = export_pi_zero_to_raster(
                pi_zero_input=grid_pi_species,
                out_path=raster_dir,
                height=n_rows,
                width=n_cols,
                epsg=4326,
            )

            self.assertIn("Abies abies", species_space_tifs)
            self.assertIn("Pinus sylvestris", species_space_tifs)
            self.assertTrue(species_space_tifs["Abies abies"].endswith("Abies abies.tif"))
            self.assertTrue(os.path.exists(species_space_tifs["Abies abies"]))

    def test_species_string_names_model_fit(self):
        # Create survey data with Latin species names containing spaces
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

        model = DegZIB(y=y_latin, x=x_env, model_type="linear", num_factors=1, method="svi", num_iterations=10)

        gz = model.gamma_zero()
        zj = model.z_j()

        self.assertEqual(list(gz.index), ["Abies abies", "Pinus sylvestris"])
        self.assertEqual(list(zj.index), ["Abies abies", "Pinus sylvestris"])

    def test_compute_pi_zero_from_rasters(self):
        import tempfile
        import rasterio
        from rasterio.transform import from_bounds
        from degradation_zib import compute_pi_zero_from_rasters

        with tempfile.TemporaryDirectory() as tmp_dir:
            n_rows, n_cols = 8, 10
            n_factors = 5
            species = ["Species_A", "Species_B", "Species_C"]
            n_species = len(species)

            # 1. Create 5 dummy W factor TIF rasters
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

            # 2. Create species parameter CSVs (gamma_zero and z_j)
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

            # 3. Call compute_pi_zero_from_rasters with custom mean_out_dir
            res_rasters = compute_pi_zero_from_rasters(
                w_tif_paths=w_paths,
                gamma_zero_csv=gz_path,
                z_j_csv=zj_path,
                out_dir=os.path.join(tmp_dir, "species_rasters"),
                mean_out_dir=custom_mean_dir,
            )

            # 4. Assertions
            self.assertIsInstance(res_rasters, dict)
            self.assertEqual(len(res_rasters), n_species + 1)  # species + mean_pi_zero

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

            # Verify mean_pi_zero output
            self.assertIn("mean_pi_zero", res_rasters)
            mean_tif_path = res_rasters["mean_pi_zero"]
            self.assertTrue(os.path.exists(mean_tif_path))
            self.assertEqual(os.path.dirname(os.path.abspath(mean_tif_path)), os.path.abspath(custom_mean_dir))

            with rasterio.open(mean_tif_path) as src:
                self.assertEqual(src.height, n_rows)
                self.assertEqual(src.width, n_cols)
                self.assertEqual(src.count, 1)
                mean_arr = src.read(1)
                self.assertTrue(np.all(mean_arr >= 0.0))
                self.assertTrue(np.all(mean_arr <= 1.0))

    def test_p_pool_export_gaussian(self):
        """Test model.p_pool_export on Gaussian model."""
        import tempfile
        model = DegZIB(y=self.y_binary, x=self.x, model_type="gaussian", num_factors=1)

        # Test parameter accessors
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

            # Verify exported CSV contents
            alpha_csv = pd.read_csv(exported_paths["alpha"], index_col=0).squeeze()
            mu_csv = pd.read_csv(exported_paths["mu"], index_col=0)
            tau_csv = pd.read_csv(exported_paths["tau"], index_col=0)

            self.assertEqual(list(alpha_csv.index), list(self.y_binary.columns))
            self.assertEqual(list(mu_csv.index), list(self.x.columns))
            self.assertEqual(list(mu_csv.columns), list(self.y_binary.columns))
            self.assertEqual(list(tau_csv.index), list(self.x.columns))

    def test_p_pool_export_linear(self):
        """Test model.p_pool_export on Linear model."""
        import tempfile
        model = DegZIB(y=self.y_binary, x=self.x, model_type="linear", num_factors=1)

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
        """Test model.p_pool_export raises RuntimeError when not fitted."""
        model = DegZIB(model_type="gaussian")
        with self.assertRaises(RuntimeError):
            model.p_pool_export()

    def test_compute_p_pool_from_rasters_gaussian(self):
        """Test compute_p_pool_from_rasters with auto-detection of Gaussian model."""
        import tempfile
        import rasterio
        from rasterio.transform import from_bounds
        from degradation_zib import compute_p_pool_from_rasters

        with tempfile.TemporaryDirectory() as tmp_dir:
            n_rows, n_cols = 6, 8
            n_env = 2
            species = ["Species_1", "Species_2"]
            env_vars = ["temp", "precip"]

            # 1. Create 2 environmental predictor rasters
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

            # 2. Create exported CSVs for Gaussian model (alpha, mu, tau)
            csv_dir = os.path.join(tmp_dir, "csv_exports")
            os.makedirs(csv_dir, exist_ok=True)
            pd.Series([0.1, -0.5], index=species, name="alpha").to_csv(os.path.join(csv_dir, "alpha.csv"))
            pd.DataFrame([[0.0, 1.0], [-1.0, 0.5]], index=env_vars, columns=species).to_csv(os.path.join(csv_dir, "mu.csv"))
            pd.DataFrame([[1.0, 0.8], [0.5, 1.2]], index=env_vars, columns=species).to_csv(os.path.join(csv_dir, "tau.csv"))

            out_dir = os.path.join(tmp_dir, "species_p_pool_rasters")

            # 3. Call compute_p_pool_from_rasters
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
        """Test compute_p_pool_from_rasters with auto-detection of Linear model."""
        import tempfile
        import rasterio
        from rasterio.transform import from_bounds
        from degradation_zib import compute_p_pool_from_rasters

        with tempfile.TemporaryDirectory() as tmp_dir:
            n_rows, n_cols = 5, 5
            n_env = 2
            species = ["Sp_A", "Sp_B"]
            env_vars = ["x1", "x2"]

            # Create multi-band raster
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



if __name__ == "__main__":
    unittest.main()




