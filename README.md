# BID3M: Bayesian Integrated Dark Diversity Distribution Model

[GitHub](https://github.com/davidyshen/bid3m/) repository

## Overview

**BID3M** implements an integrated species distribution model using Bayesian Probabilistic Matrix Factorisation in Pyro/PyTorch. It combines a **Zero-Inflated Bernoulli (ZIB) model** (which uses presence-absence survey data) with an **Inhomogeneous Poisson Point Process (PPP) model** (which uses presence-only occurrence records). 

The purpose of the PPP model is to improve the estimation of the fundamental niche (abiotic suitability) for a species by leveraging the large volume of presence-only records available in global biodiversity databases (e.g. GBIF). The ZIB model uses this shared fundamental niche response to disentangle abiotic suitability from unmeasured anthropogenic disruption, allowing for the estimation of **dark diversity** (species that are absent due to local habitat degradation).

---

## Model Architecture & Mathematical Formulation

BID3M estimates the environmental response parameters for each species using a joint likelihood that evaluates both the **Zero-Inflated Bernoulli (ZIB)** model and the **Poisson Point Process (PPP)** model simultaneously.

```
                          Shared Abiotic Parameters θ_j
                     (Linear: β_j | Gaussian: μ_j, τ_j | BNN)
                                /               \
                               /                 \
                              v                   v
            PA Data (ZIB Likelihood)      PO Data (PPP Likelihood)
       +-------------------------------+  +-----------------------------+
       | Fundamental: cloglog(P_pool)  |  | Intensity:                  |
       |   = α_pa,j + f(X_pa,i, θ_j)   |  |   log λ_po,kj =             |
       | Disruption Gate:              |  |   α_po,j + f(X_po,k, θ_j)   |
       |   logit(π_zero) = γ_0 + W Z^T |  |     [+ X_bias,k * β_bias,j] |
       | Realised:                     |  | Count Likelihood:           |
       |   P_real = P_pool * (1-π_zero)|  |   Y_po,kj ~ Poisson(a_k λ)  |
       | Likelihood:                   |  +-----------------------------+
       |   Y_pa,ij ~ Bernoulli(P_real) |
       +-------------------------------+
                                \                 /
                                 v               v
                         Joint Likelihood Optimization
                         log p(Y_pa, Y_po | θ, α, W, Z, ...)
```

---

### 1. Shared Abiotic Response Function $f(\mathbf{X}, \boldsymbol{\theta}_j)$

For species $j$ and environmental predictors $\mathbf{X}$, the abiotic response function $f(\mathbf{X}, \boldsymbol{\theta}_j)$ is shared across both the ZIB and PPP models. Three response forms are supported:

* **Linear Response (`model_type="linear"`)**:
  $$f(\mathbf{X}_i, \boldsymbol{\beta}_j) = \mathbf{X}_i \boldsymbol{\beta}_j \quad \text{where } \boldsymbol{\beta}_j \sim \mathcal{N}(0, I)$$
* **Quadratic Gaussian Unimodal Response (`model_type="gaussian"`)**:
  $$f(\mathbf{X}_i, \boldsymbol{\mu}_j, \boldsymbol{\tau}_j) = -\sum_m \boldsymbol{\tau}_{mj} \big(X_{im} - \boldsymbol{\mu}_{mj}\big)^2$$
  *(where $\boldsymbol{\mu}$ represents environmental optima $\sim \mathcal{N}(0, 1)$ and $\boldsymbol{\tau}$ represents niche precision/width $\sim \text{LogNormal}(0, 1)$)*
* **Non-linear Response (`model_type="bnn"`)**:
  $$f(\mathbf{X}_i, \mathbf{w}_1, \mathbf{b}_1, \mathbf{w}_2, \mathbf{b}_2) = \text{tanh}\Big(\mathbf{X}_i \mathbf{w}_1 + \mathbf{b}_1\Big) \mathbf{w}_{2, j} + b_{2, j}$$
  *(modelled using a 2-layer Bayesian Neural Network with tanh activation)*

---

### 2. Zero-Inflated Bernoulli (ZIB) Model (Presence-Absence Data)

The ZIB component models two ecological processes across PA survey sites $i \in \{1, \ldots, N_{\text{pa}}\}$:

#### Process 1: Fundamental Abiotic Suitability ($P_{\text{pool}}$)
Models the fundamental niche using measured abiotic variables ($\mathbf{X}_{\text{pa}}$) via an asymmetric **Complementary Log-Log (`cloglog`)** link function:
$$\text{cloglog}(P_{\text{pool}, ij}) = \alpha_{\text{pa}, j} + f(\mathbf{X}_{\text{pa}, i}, \boldsymbol{\theta}_j)$$
$$P_{\text{pool}, ij} = 1 - \exp\big(-\exp(\eta_{\text{pa}, ij})\big)$$
where $\alpha_{\text{pa}, j} \sim \mathcal{N}(0, 1)$ is the species-specific baseline suitability intercept for the PA survey.

#### Process 2: Disruption Gate ($\pi_{\text{zero}}$)
Models anthropogenic exclusion and site hostility using species baseline hostility ($\gamma_{\text{zero}, j}$), latent site disruption scores ($\mathbf{w}_i \sim \mathcal{N}(0, I_K)$), and species sensitivity factor loadings ($\mathbf{z}_j \sim \mathcal{N}(0, I_K)$) via a **logit** link function:
$$\text{logit}(\pi_{\text{zero}, ij}) = \gamma_{\text{zero}, j} + \mathbf{w}_i^T \mathbf{z}_j$$
$$\pi_{\text{zero}, ij} = \frac{1}{1 + \exp(-\text{logit}(\pi_{\text{zero}, ij}))}$$

#### Process 3: Realised Occurrence ($P_{\text{realised}}$) & PA Likelihood
$$P_{\text{realised}, ij} = P_{\text{pool}, ij} \times (1 - \pi_{\text{zero}, ij})$$
$$Y_{\text{pa}, ij} \sim \text{Bernoulli}(P_{\text{realised}, ij})$$
*(or $\text{ZeroInflatedPoisson}$ if count data)*. The disruption gate $\pi_{\text{zero}}$ acts as an absolute mathematical veto over abiotic suitability.

---

### 3. Inhomogeneous Poisson Point Process (PPP) Model (Presence-Only Data)

For presence-only records and quadrature/background points $k \in \{1, \ldots, N_{\text{po}}\}$:

#### Log-Intensity Function ($\log \lambda_{\text{po}}$)
$$\log \lambda_{\text{po}, kj} = \alpha_{\text{po}, j} + f(\mathbf{X}_{\text{po}, k}, \boldsymbol{\theta}_j) + \mathbf{X}_{\text{bias}, k} \boldsymbol{\beta}_{\text{bias}, j}$$
where:
- $\alpha_{\text{po}, j} \sim \mathcal{N}(0, 1)$ is the baseline occurrence rate for species $j$ under presence-only sampling.
- $f(\mathbf{X}_{\text{po}, k}, \boldsymbol{\theta}_j)$ is the **shared** abiotic response evaluated at PO/background locations.
- $\mathbf{X}_{\text{bias}, k}$ are optional sampling effort / observer bias covariates with coefficients $\boldsymbol{\beta}_{\text{bias}, j} \sim \mathcal{N}(0, 1)$.

#### Point Process Likelihood
Under the Poisson Point Process approximation (e.g. Berman-Turner / quadrature / quadrat counting):
$$Y_{\text{po}, kj} \sim \text{Poisson}\big(a_k \lambda_{\text{po}, kj}\big) = \text{Poisson}\Big(a_k \exp\big(\eta_{\text{po}, kj}\big)\Big)$$
where $a_k$ are cell area / integration quadrature weights (defaulting to $1.0$).

---

### 4. Joint Likelihood Formulation

During inference, BID3M evaluates both likelihood components simultaneously:
$$\log p(Y_{\text{pa}}, Y_{\text{po}} \mid \boldsymbol{\theta}, \boldsymbol{\alpha}_{\text{pa}}, \boldsymbol{\alpha}_{\text{po}}, \boldsymbol{\gamma}_{\text{zero}}, \mathbf{W}, \mathbf{Z}, \boldsymbol{\beta}_{\text{bias}}) = \log p(Y_{\text{pa}} \mid \boldsymbol{\theta}, \boldsymbol{\alpha}_{\text{pa}}, \boldsymbol{\gamma}_{\text{zero}}, \mathbf{W}, \mathbf{Z}) + \log p(Y_{\text{po}} \mid \boldsymbol{\theta}, \boldsymbol{\alpha}_{\text{po}}, \boldsymbol{\beta}_{\text{bias}})$$

The shared parameters $\boldsymbol{\theta}_j$ receive posterior information from both datasets simultaneously, allowing high-density presence-only data to accurately constrain the abiotic response while presence-absence data isolates the disruption gate $\pi_{\text{zero}}$ and dark diversity.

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
pip install bid3m
```

### 2. CUDA GPU Acceleration (Optional)
To run computations on an NVIDIA GPU, install CUDA-enabled PyTorch:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124 --force
```

### 3. Development Installation
```bash
git clone https://github.com/davidyshen/bid3m.git
cd bid3m
pip install -e .
```

---

## Python API Usage

### 1. Joint Model Fitting (ZIB + PPP)

Fit both the Zero-Inflated Bernoulli (PA) model and the Inhomogeneous Poisson Point Process (PO) model simultaneously:

```python
import pandas as pd
from bid3m import BID3M

# Load Presence-Absence (PA) and Presence-Only (PO) datasets
pa_survey = pd.read_csv("sample_data/pa_survey.csv", index_col=0)
pa_env = pd.read_csv("sample_data/pa_env.csv", index_col=0)
po_obs = pd.read_csv("sample_data/po_obs.csv", index_col=0)
po_env = pd.read_csv("sample_data/po_env.csv", index_col=0)
po_bias = pd.read_csv("sample_data/po_bias.csv", index_col=0)
po_background = pd.read_csv("sample_data/po_background.csv", index_col=0)

# 1. Initialize and fit the joint BID3M model
model = BID3M(
    # Presence-Absence Survey Data (ZIB)
    y_pa=pa_survey,              # Species presence/absence matrix (n_sites, n_species)
    x_pa=pa_env,                 # Environmental predictors at PA sites (n_sites, n_env)
    
    # Presence-Only Occurrence Data (PPP)
    y_po=po_obs,                 # Occurrence records (n_obs rows: x, y, species)
    x_po=po_env,                 # Environmental predictors at observation points (n_obs, n_env)
    bias_po=po_bias,             # Observer / sampling effort bias covariate V (n_obs, 1)
    bg_po=po_background,         # Background / quadrature points over environmental space (n_bg, n_env)
    
    # Model Options
    model_type="gaussian",       # Shared response: "linear" | "gaussian" | "bnn"
    num_factors=2,               # Number of latent disruption factors (w * z)
    method="svi",                # Inference method: "svi" | "mcmc"
    num_iterations=2500,         # SVI training iterations
    num_samples=1000,            # Number of posterior draws
    batch_size=64,               # SVI mini-batch size for PA sites
)

# 2. Probability & Intensity Predictions
p_pool   = model.pool()              # Fundamental suitability matrix (P_pool)
pi_zero  = model.pi()                # Disruption gate matrix (pi_zero)
p_dark   = model.dark()              # Dark diversity matrix (P_pool * pi_zero)
p_real   = model.realised()          # Realised occurrence matrix (P_pool * (1 - pi_zero))
lambda_po = model.po_intensity()     # Predicted PO intensity rate lambda(s) across environmental background

# 3. Site-Level Degradation Metrics
df_site_metrics = model.derived_metrics()
print(df_site_metrics.head())
```

---

### 2. Standalone ZIB Model Fitting

When only presence-absence survey data is available:

```python
from bid3m import BID3M, env, survey

model = BID3M(
    y=survey,
    x=env.drop(columns=["landuse"]),
    model_type="gaussian",
    num_factors=2,
    method="svi"
)

# Site metrics
pot_div  = model.potential_diversity()
real_div = model.realised_diversity()
dark_div = model.dark_diversity_site()
deg_idx  = model.degradation_index()
```

---

### 3. Standalone Link Functions (`p_pool` & `pi_zero`)

Process 1 ($P_{\text{pool}}$) and Process 2 ($\pi_{\text{zero}}$) can be evaluated directly:

```python
from bid3m import p_pool, pi_zero

# Evaluate fundamental suitability from custom predictor or fitted parameters:
prob_pool = p_pool(eta_pool=custom_eta, y_type="presence_absence")
prob_pool = p_pool(alpha=alpha, mu=mu, tau=tau, X=env_df, model_type="gaussian")

# Evaluate disruption gate from parameters:
prob_zero = pi_zero(gamma_zero=gamma_zero_series, W=w_i_df, Z=z_j_df)
```

---

### 4. Parameter Export & Standalone GeoTIFF Calculation

Export disruption and niche parameters to CSV files and calculate GeoTIFF rasters:

```python
from bid3m import BID3M, compute_pi_zero_from_rasters, compute_p_pool_from_rasters

model = BID3M(y=survey, x=env, model_type="gaussian", num_factors=5)

# 1. Export disruption parameters (gamma_zero, w_i, z_j)
csv_files = model.pi_export(dir_path="output_csvs", prefix="study_area_")

# 2. Export shared abiotic parameters (alpha, mu, tau)
p_pool_csvs = model.p_pool_export(dir_path="output_p_pool_csvs", prefix="study_area_")

# 3. Calculate pi_zero rasters from interpolated W factor rasters
species_rasters = compute_pi_zero_from_rasters(
    w_tif_paths=["rasters/w_1.tif", "rasters/w_2.tif", "rasters/w_3.tif", "rasters/w_4.tif", "rasters/w_5.tif"],
    gamma_zero_csv="output_csvs/study_area_gamma_zero.csv",
    z_j_csv="output_csvs/study_area_z_j.csv",
    out_dir="species_pi_zero_rasters",
    mean_out_dir="mean_pi_zero_raster"
)

# 4. Calculate P_pool rasters from environmental predictor rasters
species_p_pool_rasters = compute_p_pool_from_rasters(
    x_tif_paths=["rasters/temp.tif", "rasters/precip.tif"],
    csv_dir="output_p_pool_csvs",
    out_dir="species_p_pool_rasters"
)
```

---

### 5. GeoTIFF Raster Export (`export_pi_zero_to_raster`)

Convert disruption predictions into single-band GeoTIFF rasters (one file per species):

```python
from bid3m import export_pi_zero_to_raster

species_rasters = export_pi_zero_to_raster(
    pi_zero_input=pi_zero_grid,
    out_path="species_rasters",
    height=200,
    width=300,
    epsg=4326,
    bounds=(-122.5, 37.5, -122.0, 38.0)
)
```

---

## License & Citation

This project is licensed under the MIT License. This project is an output of the [SustainScapes](https://bio.au.dk/en/research/research-centres/sustainscapes) project at Aarhus University, funded by the Novo Nordisk Foundation (grant NNF20OC0059595).