# Degradation-ZIB: Zero-Inflated Bernoulli Joint Species Distribution Model (ZIB-JSDM)

[GitHub](https://github.com/davidyshen/habitat-degradation-zib/) repository

## Overview

**Degradation-ZIB** implements a **Zero-Inflated Bernoulli Joint Species Distribution Model (ZIB-JSDM)** using Bayesian Probabilistic Matrix Factorisation in Pyro/PyTorch. 

The primary purpose of this codebase is to assess the **current state of habitat degradation, disruption severity, and dark diversity** across ecological survey sites. 

> [!IMPORTANT]
> **Scope Notice**: This code is strictly designed for empirical assessment of **current site degradation states**. It is **NOT intended for future environmental forecasting, climate projections, or counterfactual spatial projections**.

---

## Model Architecture & Mathematical Formulation

The ZIB-JSDM disentangles natural abiotic suitability from unmeasured human disruption using two coupled statistical processes:

### 1. Process 1 (Fundamental Abiotic Suitability, $P_{\text{pool}}$)
Models the fundamental niche using measured abiotic variables ($\mathbf{X}$) via an asymmetric **Complementary Log-Log (`cloglog`)** link function:

$$
P_{\text{pool}, ij} = 1 - \exp\left(-\exp(\eta_{\text{pool}, ij})\right)
$$

Supports three built-in abiotic response functions:
* **Linear Response (`model_type="linear"`)**:
  $$\eta_{\text{pool}, ij} = \alpha_j + \mathbf{X}_i \boldsymbol{\beta}_j$$
* **Quadratic Gaussian Unimodal Response (`model_type="gaussian"`)**:
  $$\eta_{\text{pool}, ij} = \alpha_j - \sum_m \boldsymbol{\tau}_{mj} \big(X_{im} - \boldsymbol{\mu}_{mj}\big)^2$$
  *(where $\boldsymbol{\mu}$ represents environmental optima and $\boldsymbol{\tau}$ represents niche precision/width)*
* **Bayesian Neural Network Response (`model_type="bnn"`)**:
  $$\eta_{\text{pool}, ij} = \text{tanh}\Big(\mathbf{X}_i \mathbf{w}_1 + \mathbf{b}_1\Big) \mathbf{w}_2 + \mathbf{b}_2$$

Or any custom pre-computed non-linear predictor matrix ($\eta_{\text{pool}}$).

### 2. Process 2 (Disruption Gate, $\pi_{\text{zero}}$)
Models anthropogenic exclusion and site hostility using species baseline hostility ($\gamma_{\text{zero}}$), latent site disruption scores ($\mathbf{w}_i$), and species sensitivity loadings ($\mathbf{z}_j$) via a **logistic** link function:

$$
\pi_{\text{zero}, ij} = \frac{1}{1 + \exp\left(-(\gamma_{\text{zero}, j} + \mathbf{w}_i^\top \mathbf{z}_j)\right)}
$$

### 3. Realised Occurrence ($P_{\text{realised}}$)

$$
P_{\text{realised}, ij} = P_{\text{pool}, ij} \times (1 - \pi_{\text{zero}, ij})
$$

The disruption term $\pi_{\text{zero}}$ acts as an absolute mathematical veto over abiotic suitability.

---

## Derived Ecological & Degradation Metrics

The model calculates the following key derived site metrics:

| Metric | Mathematical Expression | API Method | Ecological Meaning |
| :--- | :--- | :--- | :--- |
| **Disruption Severity ($\pi_{\text{zero}}$)** | $\text{Average}(\pi_{\text{zero}, ij})$ across species | `model.mean_pi_zero()` | Raw site hostility / human exclusion gate score. |
| **Potential Diversity** | $\sum_j P_{\text{pool}, ij}$ | `model.potential_diversity()` | Total expected richness under pristine abiotic conditions. |
| **Realised (Observed) Diversity** | $\sum_j P_{\text{realised}, ij}$ | `model.realised_diversity()` | Richness expected under current land degradation. |
| **Dark Diversity** | $\sum_j (P_{\text{pool}, ij} \times \pi_{\text{zero}, ij})$ | `model.dark_diversity_site()` | Species lost due to local habitat disruption. |
| **Community Completeness Index (CCI)** | $\log\left(\frac{\text{Realised Diversity} + 1}{\text{Dark Diversity} + 1}\right)$ | `model.cci()` | Ratio of species present vs species lost with Laplace smoothing. |
| **Degradation Index** | $\frac{\text{Dark Diversity}}{\text{Potential Diversity}}$ | `model.degradation_index()` | Proportion of potential community lost to degradation ($0.0 \text{--} 1.0$). |

---

## Installation

### Requirements
- Python 3.12, 3.13, or 3.14
- PyTorch
- Pyro (`pyro-ppl`)
- Pandas, NumPy, Rasterio

### 1. Standard Installation
```bash
pip install degradation-zib
```

### 2. CUDA GPU Acceleration (Optional)
To run computations on an NVIDIA GPU, install CUDA-enabled PyTorch:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124 --force
```

### 3. Development Installation
```bash
git clone https://github.com/davidyshen/habitat-degradation-zib.git
cd habitat-degradation-zib
pip install -e .
```

---

## Python API Usage

### 1. Object-Oriented Interface (`DegZIB`)

Initializing `DegZIB` directly fits the model:

```python
from degradation_zib import DegZIB, env, survey

# 1. Initialize and fit the ZIB-JSDM model (P_realised = P_pool * (1 - pi_zero))
model = DegZIB(
    y=survey,                        # Species presence/absence matrix (n_sites, n_species)
    x=env.drop(columns=["landuse"]), # Environmental predictors
    model_type="gaussian",           # Ecological response: "linear" | "gaussian" | "bnn"
    num_factors=2,                  # Number of latent disruption factors (w * z)
    method="svi",                   # Inference method: "svi" | "mcmc"
    num_iterations=2500,             # SVI training iterations
    num_samples=1000,                # Number of posterior draws (default: 1000)
    batch_size=64,                  # SVI mini-batch size for large datasets
    categorical_cols=["landuse"]     # Categorical columns in x
)

# 2. Primary Process & Diversity Probability Matrices (return_means=True by default)
p_pool    = model.pool()                      # Fundamental suitability matrix (P_pool)
pi_zero   = model.pi()                        # Disruption gate matrix (pi_zero)
p_dark    = model.dark()                      # Dark diversity matrix (P_pool * pi_zero)
p_real    = model.realised()                  # Realised occurrence matrix (P_pool * (1 - pi_zero))

# 3. Memory-Efficient Prediction Chunking
p_pool_chunked = model.pool(pred_batch_size=100) # Evaluates in chunks of 100 sites

# 4. Uncertainty Quantification (return_means=False returns raw 1000 posterior draws)
p_pool_draws = model.pool(return_means=False)  # 3D array: (1000, n_sites, n_species)
pi_zero_draws = model.pi(return_means=False)  # 3D array: (1000, n_sites, n_species)

# 5. Site-Level Derived Metrics
mean_pi0  = model.mean_pi_zero()               # Raw site hostility (Average pi_zero per site)
pot_div   = model.potential_diversity()        # Site Potential Diversity (Sum P_pool)
real_div  = model.realised_diversity()         # Site Realised/Observed Diversity (Sum P_realised)
dark_div  = model.dark_diversity_site()        # Site Dark Diversity (Sum P_dark)
deg_idx   = model.degradation_index()          # Degradation Index (Dark / Potential)

# Extract all site metrics together in a single DataFrame (n_sites x 5)
df_site_metrics = model.derived_metrics()
print(df_site_metrics.head())
```

---

### 2. Standalone Link Functions (`p_pool` & `pi_zero`)

Process 1 ($P_{\text{pool}}$) and Process 2 ($\pi_{\text{zero}}$) can be imported and evaluated independently:

```python
from degradation_zib import p_pool, pi_zero

# Evaluate fundamental suitability from custom predictor or fitted parameters:
prob_pool = p_pool(eta_pool=custom_eta, y_type="presence_absence")
prob_pool = p_pool(alpha=alpha, mu=mu, tau=tau, X=env_df, model_type="gaussian")

# Evaluate disruption gate from parameters (DataFrame/Series supported):
prob_zero = pi_zero(gamma_zero=gamma_zero_series, W=w_i_df, Z=z_j_df)
```

---

### 3. Parameter Export & Standalone GeoTIFF Calculation (`pi_export`, `p_pool_export`, `compute_pi_zero_from_rasters`, `compute_p_pool_from_rasters`)

To export disruption parameters directly to CSV files and recalculate $\pi_{\text{zero}}$ for each species from spatially interpolated $W$ factor rasters:

```python
from degradation_zib import DegZIB, compute_pi_zero_from_rasters

# 1. Fit DegZIB model on measured survey sites (e.g. 5 factors)
model = DegZIB(y=survey, x=env, model_type="gaussian", num_factors=5)

# 2. Export disruption parameters directly to CSV files in a single step:
csv_files = model.pi_export(dir_path="output_csvs", prefix="study_area_")
# Creates: output_csvs/study_area_w_i.csv        (Site disruption scores: n_sites x num_factors)
#          output_csvs/study_area_gamma_zero.csv (Species baseline hostility: n_species)
#          output_csvs/study_area_z_j.csv        (Species factor loadings: n_species x num_factors)

# Export fundamental abiotic suitability (P_pool) parameters for each species:
p_pool_csvs = model.p_pool_export(dir_path="output_p_pool_csvs", prefix="study_area_")
# Creates: output_p_pool_csvs/study_area_alpha.csv (Species baseline suitability intercepts: n_species)
#          output_p_pool_csvs/study_area_mu.csv    (Species environmental optima: n_env x n_species)
#          output_p_pool_csvs/study_area_tau.csv   (Species niche precision: n_env x n_species)


# 3. Spatially interpolate each W factor into GeoTIFF rasters (e.g., 5 TIF files for 5 W factors)
w_tif_paths = [
    "rasters/w_factor_1.tif",
    "rasters/w_factor_2.tif",
    "rasters/w_factor_3.tif",
    "rasters/w_factor_4.tif",
    "rasters/w_factor_5.tif",
]

# 4. Calculate pi_zero for each species directly from W factor TIF rasters and exported CSVs:
species_rasters = compute_pi_zero_from_rasters(
    w_tif_paths=w_tif_paths,
    gamma_zero_csv="output_csvs/study_area_gamma_zero.csv",
    z_j_csv="output_csvs/study_area_z_j.csv",
    out_dir="species_pi_zero_rasters",         # Output directory for species rasters
    mean_out_dir="mean_pi_zero_raster",         # Optional custom output directory for mean_pi_zero.tif
)
# Reads raster grid values using rasterio, calculates pi_zero for each species,
# saves each output in a separate .tif file inside "species_pi_zero_rasters/",
# and automatically outputs mean_pi_zero.tif in the designated mean output location.
# Returns dict: {"Abies abies": "/path/to/Abies abies.tif", ..., "mean_pi_zero": "/path/to/mean_pi_zero.tif"}

# 5. Calculate P_pool for each species from environmental predictor TIF rasters and exported CSVs:
from degradation_zib import compute_p_pool_from_rasters

species_p_pool_rasters = compute_p_pool_from_rasters(
    x_tif_paths=["rasters/temp.tif", "rasters/precip.tif"],  # or multi-band raster
    csv_dir="output_p_pool_csvs",                             # directory containing alpha.csv, mu.csv, tau.csv
    out_dir="species_p_pool_rasters",                         # Output directory for species P_pool rasters
)
# Auto-detects model type (gaussian, linear, bnn) from CSV file names,
# reconstructs the model, and outputs per-species GeoTIFF rasters using rasterio.
```


---

### 4. GeoTIFF Raster Export (`export_pi_zero_to_raster`)

Convert spatially interpolated $\pi_{\text{zero}}$ predictions directly into single-band GeoTIFF (`.tif`) rasters (one file per species, preserving full species names):

```python
from degradation_zib import export_pi_zero_to_raster

# Export interpolated pi_zero matrix to individual GeoTIFF rasters
species_rasters = export_pi_zero_to_raster(
    pi_zero_input=pi_zero_grid,                 # DataFrame or CSV path
    out_path="species_rasters",                 # Output directory path
    height=200,                                 # Mandatory rows (nrows)
    width=300,                                  # Mandatory cols (ncols)
    epsg=4326,                                  # Mandatory EPSG code (e.g. 4326, 32633)
    bounds=(-122.5, 37.5, -122.0, 38.0),       # Optional spatial bounding box
)

# Output:
# Creates species_rasters/Abies abies.tif
#         species_rasters/Pinus sylvestris.tif
# Returns dict: {"Abies abies": "/path/to/Abies abies.tif", ...}
```

---

## License & Citation

This project is licensed under the MIT License. This project is an output of the [SustainScapes](https://bio.au.dk/en/research/research-centres/sustainscapes) project at Aarhus University, funded by the Novo Nordisk Foundation (grant NNF20OC0059595).