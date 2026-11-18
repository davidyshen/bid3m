# Statistical Validation & Spatial Block Cross-Validation

This directory contains the CLI runner ([`run_spatial_cv.py`](run_spatial_cv.py)) for statistical validation of **BID3M** on site-level predictions (`P_realised` for presence–absence plots and `po_intensity` for presence–only records). All core evaluation and cross-validation functions live in [`bid3m.evaluate`](../src/bid3m/evaluate.py).

---

## Spatial Block Cross-Validation Workflow

Ecological survey plots exhibit spatial autocorrelation; random train/test splits leak spatial structure and inflate out-of-sample performance. `spatial_block_cv` avoids spatial pseudo-replication by partitioning the study area into contiguous square blocks:

1. **Grid Blocking (`make_spatial_blocks`):**
   * Assigns every PA site `(x, y)` in `coords` (or `coords_pa`) to a square grid cell of side `block_size` (default `25000.0`, i.e. $25 \times 25\text{ km}$ in projected metre coordinates such as `EPSG:25832`).
   * Groups non-empty blocks into `n_folds` (default `5`) using deterministic greedy load-balancing so each fold holds a comparable number of PA sites.
2. **Joint PA + PO Fold Splitting:**
   * For each fold $k \in \{0, \dots, n_{\text{folds}}-1\}$, PA sites in blocks assigned to fold $k$ are held out as the test set; the remaining $n_{\text{folds}}-1$ folds form the training set.
   * When presence–only data (`y_po`, `x_po`, `bias_po`) are provided, PO records falling inside fold $k$'s spatial blocks are excluded from training (with `strict_po_species=False` so rare species with zero PO records in a training split do not raise), while `bg_po` remains shared across the environmental domain.
3. **Out-of-Sample Site Prediction without Data Leakage:**
   * Environmental covariates (`x_test`) are standardised using only the training fold's `preprocessing_state` (means, standard deviations, and categorical dummy columns).
   * For **non-spatial models** (`coords=...`, `coords_pa=None`), site disruption at unseen test sites uses the species baseline $\pi_{0,j} = \sigma(\gamma_{\text{zero}, j})$ ($W_{\text{test}} = 0$). For **spatial HSGP models** (`coords_pa=...`), $\mathbf{W}_{\text{test}} = \Phi(\mathbf{s}_{\text{test}})\,\mathbf{B}_{\text{spatial}}^\top$ is projected from the training basis.
4. **Threshold Calibration:**
   * Per-species classification thresholds (`max_tss`) are calibrated strictly on the **training fold** and then applied unchanged to the held-out fold predictions.

---

## Metrics Calculated: What, How, and Why

### 1. Species-Level Discrimination

| Metric | Function | How It Is Calculated | Why It Is Used & Interpretation |
| :--- | :--- | :--- | :--- |
| **AUC-ROC** | `compute_auc_roc` | Area under the Receiver Operating Characteristic curve (`sklearn.metrics.roc_auc_score`) comparing observed binary presence/absence $y_{ij}$ against predicted $P_{\text{realised}, ij}$. | **Threshold-independent discrimination.** Equal to the probability that a randomly chosen presence site ranks higher than a randomly chosen absence site. `0.5` = random, `> 0.7` = acceptable, `> 0.8` = good, `> 0.9` = excellent. |
| **AUC-PR** | `compute_auc_pr` | Area under the Precision–Recall curve / Average Precision (`sklearn.metrics.average_precision_score`). | **Rare-species discrimination.** Unlike AUC-ROC, AUC-PR is not inflated by large numbers of true absences; its baseline equals species prevalence $\bar{y}_j$. |

### 2. Presence-Only / Habitat Suitability Discrimination

| Metric | Function | How It Is Calculated | Why It Is Used & Interpretation |
| :--- | :--- | :--- | :--- |
| **Continuous Boyce Index (CBI)** | `compute_boyce_index` | Slides a moving suitability window (width `0.1` of the prediction span across `101` centres), computes the Predicted-to-Expected ratio $F_b = P_b / E_b$ (proportion of presences vs proportion of reference/background sites in bin $b$), and takes the Spearman rank correlation $\rho$ between bin centres and $F_b$. | **Presence-only evaluation.** Requires no true absences. Ranges from `-1.0` to `+1.0` (`0` = random, `+1` = presences strongly concentrated at higher predicted suitability). Evaluated on:<br/>• **PA sites:** held-out PA presences vs all held-out PA sites (`P_realised`).<br/>• **PO records (when `y_po` & `bg_po` are supplied):** held-out PO observations vs `bg_po` using bias-free `model.po_intensity(..., bias=None)`. |

### 3. Threshold-Dependent Classification Accuracy

*(Evaluated using each species' training-calibrated `max_tss` threshold $\tau_j$)*

| Metric | Function | How It Is Calculated | Why It Is Used & Interpretation |
| :--- | :--- | :--- | :--- |
| **Sensitivity** | `compute_tss_metrics` | $\text{TP} / (\text{TP} + \text{FN})$ | Proportion of observed presences correctly predicted as present (`0.0–1.0`). |
| **Specificity** | `compute_tss_metrics` | $\text{TN} / (\text{TN} + \text{FP})$ | Proportion of observed absences correctly predicted as absent (`0.0–1.0`). |
| **TSS (True Skill Statistic)** | `compute_tss_metrics` | $\text{Sensitivity} + \text{Specificity} - 1$ | **Prevalence-independent classification accuracy.** Ranges from `-1.0` to `+1.0` (`0` = no better than random, `> 0.4` = useful, `> 0.6` = good). |

### 4. Probabilistic Calibration

| Metric | Function | How It Is Calculated | Why It Is Used & Interpretation |
| :--- | :--- | :--- | :--- |
| **Brier Score** | `compute_brier_score` | $\frac{1}{N} \sum_{i=1}^N (y_{ij} - \hat{p}_{ij})^2$ (`sklearn.metrics.brier_score_loss`) | **Proper scoring rule** combining discrimination and calibration (`0.0` = perfect). Penalises over-confident wrong predictions. |
| **Calibration Deciles** | `compute_calibration_curve` | Bins pooled predictions into 10 quantile deciles (`sklearn.calibration.calibration_curve`) and reports `mean_pred`, `obs_freq`, and `count` per bin. | **Reliability diagnostic.** Verifies whether predicted probabilities match observed occurrence frequencies along the 1:1 diagonal. |

### 5. Community-Level JSDM Metrics

Because BID3M is a Joint Species Distribution Model (JSDM), site-level community structure is evaluated alongside single-species metrics via `compute_community_metrics`:

| Metric | How It Is Calculated | Why It Is Used & Interpretation |
| :--- | :--- | :--- |
| **Richness Pearson $r$ & Spearman $\rho$** | Correlation between observed site richness $S_i = \sum_j y_{ij}$ and predicted site richness $\hat{S}_i = \sum_j \hat{p}_{ij}$. | Tests whether the model recovers spatial gradients in species richness across sites. |
| **Richness $R^2$, RMSE, MAE** | Coefficient of determination, Root Mean Squared Error, and Mean Absolute Error of $\hat{S}_i$ against $S_i$. | Measures absolute calibration of predicted community richness (how many species off per site). |
| **Mean Site Sørensen Similarity** | $\frac{1}{N}\sum_i \frac{2\,\text{TP}_i}{2\,\text{TP}_i + \text{FP}_i + \text{FN}_i}$ across sites with $S_i + \hat{S}_i > 0$, using binary predictions $\hat{y}_{ij} = \mathbb{I}(\hat{p}_{ij} \ge \tau_j)$. | Evaluates whether the model predicts the **right species identities** at each site, not just the right total count. |

---

## Running from Python (`spatial_block_cv`)

`spatial_block_cv` accepts the same flat keyword arguments as `BID3M(...)`. Pass `coords` for spatial blocking with a non-spatial model (no spatial autocorrelation term), or `coords_pa` to also enable the HSGP spatial term:

```python
from bid3m import spatial_block_cv

cv_results = spatial_block_cv(
    # PA ZIB model
    y_pa=pa_survey,
    x_pa=pa_env,
    coords=site_coords,      # spatial blocking only (non-spatial BID3M)
    # PO PPP model (optional)
    y_po=po_obs,
    x_po=po_env,
    bias_po=po_bias,
    bg_po=po_bg,
    coords_po=po_coords,     # DataFrame with (x, y) or (lon, lat) for PO records
    coords_bg=bg_coords,     # optional DataFrame with (x, y) or (lon, lat) for bg_po
    pa_po_weight=[0.5, 0.5],
    # Model & CV options
    model_type="gaussian",
    num_factors=5,
    num_iterations=2500,
    num_samples=100,
    cuda=True,
    n_folds=5,
    block_size=25000.0,
)
```

The returned dictionary contains:
* `overall_summary` — Pooled out-of-sample averages, community metrics, and fold-averaged `cv_*` mean ± SD.
* `fold_summaries` — Per-fold metrics and train/test site counts.
* `per_species_oof` — Per-species out-of-sample AUC-ROC, AUC-PR, Boyce, TSS, Sensitivity, Specificity, threshold, and Brier score.
* `calibration` — Pooled 10-bin reliability / calibration deciles (`bin`, `mean_pred`, `obs_freq`, `count`).
* `po_boyce_oof` — Per-species PO Boyce Index across folds (when `y_po` and `bg_po` are supplied).
* `oof_predictions` — Out-of-sample $P_{\text{realised}}$ DataFrame aligned to `y_pa`.
* `fold_ids` — Fold assignment (`0 .. n_folds - 1`) for each PA site.

---

## Running the CLI Script

```bash
python validation/run_spatial_cv.py \
    --y-pa path/to/Y.csv \
    --x-pa path/to/X.csv \
    --coords path/to/site_coordinates.csv \
    --n-folds 5 \
    --block-size 25000 \
    --model-type gaussian \
    --num-factors 5 \
    --num-iterations 2500 \
    --out-dir validation/outputs
```

Optional flags: `--spatial-model` (to also fit the HSGP spatial autocorrelation term), and joint PA + PO arguments (`--y-po`, `--x-po`, `--bias-po`, `--bg-po`, `--pa-weight`, `--po-weight`).

### Output Files Written to `--out-dir`

* `cv_overall_summary.csv` — Pooled out-of-sample averages, community metrics, and fold-averaged `cv_*` mean ± SD.
* `cv_fold_summaries.csv` — Per-fold metrics and train/test site counts.
* `cv_per_species.csv` — Per-species out-of-sample AUC-ROC, AUC-PR, Boyce, TSS, Sensitivity, Specificity, threshold, and Brier score.
* `cv_calibration_deciles.csv` — Pooled 10-bin calibration table (`bin`, `mean_pred`, `obs_freq`, `count`).
* `cv_po_boyce.csv` — Per-species PO Boyce Index across folds (written when `--y-po` and `--bg-po` are supplied).
