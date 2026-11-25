import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
)

from bid3m import (
    BID3M,
    evaluate_alphaearth_cv,
    evaluate_site_predictions,
    export_alphaearth_features,
    export_spatial_block_cv_folds,
    make_spatial_blocks,
    spatial_block_cv,
)
from bid3m.evaluate import (
    _assign_coords_to_folds,
    calibrate_max_tss_thresholds,
    compute_auc_pr,
    compute_auc_roc,
    compute_boyce_index,
    compute_brier_score,
    compute_calibration_curve,
    compute_community_metrics,
    compute_tss_metrics,
)


class TestEvaluateMetrics(unittest.TestCase):
    def test_auc_and_brier_perfect_and_edge_cases(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(compute_auc_roc(y_true, y_pred), 1.0)
        self.assertAlmostEqual(compute_auc_pr(y_true, y_pred), 1.0)
        self.assertLess(compute_brier_score(y_true, y_pred), 0.05)

        # Single-class edge cases
        self.assertTrue(np.isnan(compute_auc_roc([0, 0, 0], [0.1, 0.2, 0.3])))
        self.assertTrue(np.isnan(compute_auc_pr([0, 0, 0], [0.1, 0.2, 0.3])))

    def test_boyce_index(self):
        bg = np.linspace(0.05, 0.95, 100)
        pres = np.linspace(0.60, 0.95, 25)
        cbi = compute_boyce_index(pres, bg)
        self.assertTrue(np.isfinite(cbi))
        self.assertGreater(cbi, 0.5)

        # Edge case: too few presences
        self.assertTrue(np.isnan(compute_boyce_index([0.5], bg)))

    def test_tss_and_community_metrics(self):
        y_true = np.array([[1, 0, 1], [0, 0, 1], [1, 1, 0], [0, 1, 0]])
        y_pred = np.array([[0.9, 0.1, 0.8], [0.2, 0.1, 0.7], [0.8, 0.9, 0.2], [0.1, 0.8, 0.1]])

        thresholds = calibrate_max_tss_thresholds(y_true, y_pred)
        self.assertEqual(thresholds.shape, (3,))

        tss, sens, spec = compute_tss_metrics(y_true[:, 0], y_pred[:, 0], threshold=thresholds[0])
        self.assertAlmostEqual(tss, 1.0)
        self.assertAlmostEqual(sens, 1.0)
        self.assertAlmostEqual(spec, 1.0)

        comm = compute_community_metrics(y_true, y_pred, thresholds=thresholds)
        self.assertAlmostEqual(comm["mean_sorensen"], 1.0)
        self.assertGreater(comm["richness_pearson_r"], 0.9)
        self.assertLess(comm["richness_rmse"], 0.5)

        eval_res = evaluate_site_predictions(y_true, y_pred, species_names=["sp1", "sp2", "sp3"])
        self.assertEqual(len(eval_res["per_species"]), 3)
        self.assertIn("richness_r2", eval_res["summary"])
        self.assertGreater(len(eval_res["calibration"]), 0)

    def test_calibration_curve(self):
        rng = np.random.default_rng(0)
        y_p = rng.uniform(0, 1, size=200)
        y_t = (rng.uniform(0, 1, size=200) < y_p).astype(int)
        cal = compute_calibration_curve(y_t, y_p, n_bins=10)
        self.assertGreater(len(cal), 1)
        self.assertEqual(list(cal.columns), ["bin", "mean_pred", "obs_freq", "count"])


class TestOutOfSampleAndSpatialCV(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.n_sites = 30
        self.n_species = 3
        self.n_env = 2

        self.coords_pa = pd.DataFrame(
            {
                "x": np.repeat(np.linspace(0.5, 5.5, 6), 5),
                "y": np.tile(np.linspace(0.5, 4.5, 5), 6),
            },
            index=[f"site_{i}" for i in range(self.n_sites)],
        )
        self.x_pa = pd.DataFrame(
            rng.normal(size=(self.n_sites, self.n_env)),
            index=self.coords_pa.index,
            columns=["env_1", "env_2"],
        )
        probs = 1.0 / (1.0 + np.exp(-self.x_pa["env_1"].to_numpy()[:, None] + np.array([-0.5, 0.0, 0.5])[None, :]))
        self.y_pa = pd.DataFrame(
            (rng.uniform(size=probs.shape) < probs).astype(int),
            index=self.coords_pa.index,
            columns=[f"sp_{j}" for j in range(self.n_species)],
        )

    def test_out_of_sample_predict_spatial_and_non_spatial(self):
        x_train, x_test = self.x_pa.iloc[:20], self.x_pa.iloc[20:]
        y_train = self.y_pa.iloc[:20]
        c_train, c_test = self.coords_pa.iloc[:20], self.coords_pa.iloc[20:]

        # Spatial model
        m_spatial = BID3M(model_type="linear", num_factors=1, num_iterations=10)
        m_spatial.fit(y_pa=y_train, x_pa=x_train, coords_pa=c_train)
        pred_spatial = m_spatial.realised(x=x_test, coords=c_test)
        self.assertEqual(pred_spatial.shape, (10, self.n_species))
        self.assertEqual(list(pred_spatial.index), list(x_test.index))
        self.assertTrue(np.all(np.isfinite(pred_spatial.to_numpy())))

        with self.assertRaises(ValueError):
            m_spatial.realised(x=x_test)

        # Non-spatial model
        m_nonsp = BID3M(model_type="linear", num_factors=1, num_iterations=10)
        m_nonsp.fit(y_pa=y_train, x_pa=x_train)
        pred_nonsp = m_nonsp.realised(x=x_test)
        self.assertEqual(pred_nonsp.shape, (10, self.n_species))
        self.assertTrue(np.all(np.isfinite(pred_nonsp.to_numpy())))

    def test_make_spatial_blocks_and_cv_pa_only(self):
        blocks = make_spatial_blocks(self.coords_pa, block_size=2.0, n_folds=3, seed=42)
        self.assertEqual(blocks["fold_ids"].shape, (self.n_sites,))
        self.assertEqual(set(blocks["fold_ids"].tolist()), {0, 1, 2})

        # Non-spatial BID3M (coords used for blocking only, no coords_pa)
        res_nonsp = spatial_block_cv(
            y_pa=self.y_pa,
            x_pa=self.x_pa,
            coords=self.coords_pa,
            n_folds=3,
            block_size=2.0,
            model_type="linear",
            num_factors=1,
            num_iterations=10,
        )
        self.assertEqual(len(res_nonsp["fold_summaries"]), 3)
        self.assertEqual(res_nonsp["oof_predictions"].shape, self.y_pa.shape)
        self.assertFalse(res_nonsp["oof_predictions"].isna().any().any())

        # Spatial BID3M (coords_pa used for both blocking and HSGP model)
        res = spatial_block_cv(
            y_pa=self.y_pa,
            x_pa=self.x_pa,
            coords_pa=self.coords_pa,
            n_folds=3,
            block_size=2.0,
            model_type="linear",
            num_factors=1,
            num_iterations=10,
        )
        self.assertEqual(len(res["fold_summaries"]), 3)
        self.assertEqual(res["oof_predictions"].shape, self.y_pa.shape)
        self.assertFalse(res["oof_predictions"].isna().any().any())
        self.assertEqual(len(res["per_species_oof"]), self.n_species)
        self.assertIsInstance(res["overall_summary"], pd.DataFrame)
        self.assertEqual(
            list(res["overall_summary"].columns),
            ["metric", "oof", "oof_sd", "cv_mean", "cv_sd"],
        )
        self.assertEqual(
            set(res["overall_summary"]["metric"]),
            {
                "auc_roc",
                "auc_pr",
                "brier",
                "richness_pearson_r",
                "richness_spearman_r",
                "richness_r2",
                "richness_rmse",
                "richness_mae",
            },
        )
        self.assertEqual(
            list(res["per_species_oof"].columns),
            ["species", "n_presences", "prevalence", "auc_roc", "auc_pr", "brier"],
        )

    def test_spatial_block_cv_joint_pa_po(self):
        rng = np.random.default_rng(7)
        n_po = 30
        sp_list = list(self.y_pa.columns)
        # Deliberately omit one species from one spatial corner to verify strict_po_species=False works
        y_po = pd.DataFrame(
            {
                "x": rng.uniform(0.5, 5.5, size=n_po),
                "y": rng.uniform(0.5, 4.5, size=n_po),
                "species": [sp_list[i % len(sp_list)] for i in range(n_po)],
            },
            index=[f"po_{i}" for i in range(n_po)],
        )
        x_po = pd.DataFrame(
            rng.normal(size=(n_po, self.n_env)),
            index=y_po.index,
            columns=self.x_pa.columns,
        )
        bg_po = pd.DataFrame(
            rng.normal(size=(40, self.n_env)),
            index=[f"bg_{i}" for i in range(40)],
            columns=self.x_pa.columns,
        )

        res = spatial_block_cv(
            y_pa=self.y_pa,
            x_pa=self.x_pa,
            coords=self.coords_pa,
            y_po=y_po,
            x_po=x_po,
            bg_po=bg_po,
            pa_po_weight=[0.5, 0.5],
            n_folds=3,
            block_size=2.0,
            pred_batch_size=7,
            model_type="linear",
            num_factors=1,
            num_iterations=10,
        )
        self.assertNotIn("po_boyce_oof", res)
        self.assertNotIn("po_boyce", set(res["overall_summary"]["metric"]))
        self.assertTrue(np.all(np.isfinite(res["oof_predictions"].to_numpy())))

        # Verify po_intensity chunking matches unchunked output
        m_po = BID3M(model_type="gaussian", num_factors=1, num_iterations=10).fit(
            y_pa=self.y_pa, x_pa=self.x_pa, y_po=y_po, x_po=x_po, bg_po=bg_po
        )
        full_rate = m_po.po_intensity(x=bg_po, pred_batch_size=None).to_numpy()
        chunked_rate = m_po.po_intensity(x=bg_po, pred_batch_size=7).to_numpy()
        np.testing.assert_allclose(full_rate, chunked_rate, rtol=1e-5, atol=1e-6)

        # Verify all PO records (including those in PO-only blocks outside PA blocks) get a valid fold 0..n_folds-1
        grid_info = make_spatial_blocks(self.coords_pa, block_size=2.0, n_folds=3, seed=42)
        y_po_ext_coords = pd.DataFrame(
            {"lon": list(y_po["x"]) + [50.0], "lat": list(y_po["y"]) + [50.0]}
        )
        po_folds = _assign_coords_to_folds(y_po_ext_coords, grid_info, n_folds=3, seed=42)
        self.assertTrue(np.all((po_folds >= 0) & (po_folds < 3)))

        # Verify explicit coords_po and coords_bg work end-to-end
        coords_po_df = pd.DataFrame(
            {"lon": y_po["x"].to_numpy(), "lat": y_po["y"].to_numpy()}, index=y_po.index
        )
        coords_bg_df = pd.DataFrame(
            {"lon": rng.uniform(0.5, 5.5, size=len(bg_po)), "lat": rng.uniform(0.5, 4.5, size=len(bg_po))},
            index=bg_po.index,
        )
        res_coords = spatial_block_cv(
            y_pa=self.y_pa,
            x_pa=self.x_pa,
            coords=self.coords_pa,
            y_po=y_po["species"],
            x_po=x_po,
            bg_po=bg_po,
            coords_po=coords_po_df,
            coords_bg=coords_bg_df,
            n_folds=3,
            block_size=2.0,
            pred_batch_size=10,
            model_type="linear",
            num_factors=1,
            num_iterations=10,
        )
        self.assertTrue(np.all(np.isfinite(res_coords["oof_predictions"].to_numpy())))

    def test_spatial_block_cv_with_ae_features(self):
        rng = np.random.default_rng(123)
        ae_df = pd.DataFrame(
            rng.normal(size=(len(self.y_pa), 8)),
            columns=[f"A{i:02d}" for i in range(8)],
            index=self.y_pa.index,
        )
        res_df = spatial_block_cv(
            y_pa=self.y_pa,
            x_pa=self.x_pa,
            coords=self.coords_pa,
            ae_features=ae_df,
            rf_kwargs={"n_estimators": 10, "n_jobs": 1},
            n_folds=3,
            block_size=2.0,
            pred_batch_size=10,
            model_type="linear",
            num_factors=2,
            num_iterations=10,
        )
        self.assertIn("oof_w_pred", res_df)
        self.assertEqual(res_df["oof_w_pred"].shape, (len(self.y_pa), 2))
        self.assertTrue(np.all(np.isfinite(res_df["oof_predictions"].to_numpy())))
        self.assertTrue(np.all(np.isfinite(res_df["oof_w_pred"].to_numpy())))

        with tempfile.TemporaryDirectory() as tmpdir:
            ae_csv = os.path.join(tmpdir, "ae.csv")
            ae_with_meta = ae_df.copy()
            ae_with_meta.insert(0, "site_index", self.y_pa.index)
            ae_with_meta.to_csv(ae_csv, index=False)

            res_csv = spatial_block_cv(
                y_pa=self.y_pa,
                x_pa=self.x_pa,
                coords=self.coords_pa,
                ae_features=ae_csv,
                rf_kwargs={"n_estimators": 10, "n_jobs": 1},
                n_folds=3,
                block_size=2.0,
                pred_batch_size=10,
                model_type="linear",
                num_factors=2,
                num_iterations=10,
            )
            self.assertEqual(res_csv["oof_w_pred"].shape, (len(self.y_pa), 2))

    def test_export_alphaearth_features_reprojection(self):
        coords_3035 = pd.DataFrame(
            {"x": [4250000.0, 4260000.0], "y": [3600000.0, 3610000.0]},
            index=[10, 20],
        )
        captured_pts = []

        class _FakePoint:
            def __init__(self, coords_4326):
                captured_pts.append(coords_4326)
                self.coords_4326 = coords_4326

        class _FakeFeature:
            def __init__(self, geom, props):
                self.geom = geom
                self.props = props

        class _FakeCollection:
            def __init__(self, features):
                self.features = features

        class _FakeImage:
            def sampleRegions(self, collection, scale, geometries=False):
                out_feats = []
                for feat in collection.features:
                    props = {"site_index": feat.props["site_index"]}
                    for i in range(64):
                        props[f"A{i:02d}"] = float(i) * 0.01
                    out_feats.append({"properties": props})
                resp = MagicMock()
                resp.getInfo.return_value = {"features": out_feats}
                return resp

        mock_ee = MagicMock()
        mock_ee.Geometry.Point.side_effect = lambda c: _FakePoint(c)
        mock_ee.Feature.side_effect = lambda g, p: _FakeFeature(g, p)
        mock_ee.FeatureCollection.side_effect = lambda fs: _FakeCollection(fs)
        (
            mock_ee.ImageCollection.return_value.filterDate.return_value.mosaic.return_value.select.return_value
        ) = _FakeImage()

        mock_transformer = MagicMock()
        mock_transformer.transform.return_value = (
            np.array([9.5, 9.6]),
            np.array([56.1, 56.2]),
        )
        mock_pyproj = MagicMock()
        mock_pyproj.Transformer.from_crs.return_value = mock_transformer

        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = os.path.join(tmpdir, "ae_out.csv")
            with patch.dict(sys.modules, {"ee": mock_ee, "pyproj": mock_pyproj}):
                df = export_alphaearth_features(
                    coords_3035,
                    out_path=out_csv,
                    input_epsg=3035,
                    year=2023,
                    ee_project="test-proj",
                )
            mock_ee.Initialize.assert_called_once_with(project="test-proj")
            mock_pyproj.Transformer.from_crs.assert_called_once_with(
                3035, "EPSG:4326", always_xy=True
            )
            self.assertEqual(len(captured_pts), 2)
            self.assertAlmostEqual(captured_pts[0][0], 9.5)
            self.assertAlmostEqual(captured_pts[0][1], 56.1)
            self.assertEqual(df.shape, (2, 65))
            self.assertTrue(os.path.exists(out_csv))

    def test_export_and_evaluate_alphaearth_cv(self):
        rng = np.random.default_rng(7)
        ae_df = pd.DataFrame(
            rng.normal(size=(len(self.y_pa), 6)),
            columns=[f"A{i:02d}" for i in range(6)],
            index=self.y_pa.index,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            export_spatial_block_cv_folds(
                out_dir=tmpdir,
                y_pa=self.y_pa,
                x_pa=self.x_pa,
                coords=self.coords_pa,
                n_folds=3,
                block_size=2.0,
                pred_batch_size=10,
                model_type="linear",
                num_factors=2,
                num_iterations=10,
            )
            res = evaluate_alphaearth_cv(
                folds_dir=tmpdir,
                y_pa=self.y_pa,
                ae_features=ae_df,
                rf_kwargs={"n_estimators": 10, "n_jobs": 1},
            )
            self.assertEqual(res["oof_w_pred"].shape, (len(self.y_pa), 2))
            self.assertEqual(res["oof_predictions"].shape, self.y_pa.shape)
            self.assertTrue(np.all(np.isfinite(res["oof_predictions"].to_numpy())))


if __name__ == "__main__":
    unittest.main()
