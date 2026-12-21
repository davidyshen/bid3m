# BID3M: Bayesian Integrated Dark Diversity Distribution Model

[GitHub](https://github.com/davidyshen/bid3m/) repository

## Overview

**BID3M** implements an integrated species distribution model using Bayesian Probabilistic Matrix Factorisation in Pyro/PyTorch. It combines a **Zero-Inflated Bernoulli (ZIB) model** (which uses presence-absence survey data) with an **Inhomogeneous Poisson Point Process (PPP) model** (which uses presence-only occurrence records). 

The purpose of the PPP model is to improve the estimation of the fundamental niche (abiotic suitability) for a species by leveraging the large volume of presence-only records available in global biodiversity databases (e.g. GBIF). The ZIB model uses this shared fundamental niche response to disentangle abiotic suitability from unmeasured anthropogenic disruption, allowing for the estimation of **dark diversity** (species that are absent due to local habitat degradation).

---

## Model Architecture & Mathematical Formulation

BID3M estimates the environmental response parameters for each species using a joint likelihood that evaluates both the **Zero-Inflated Bernoulli (ZIB)** model and the **Poisson Point Process (PPP)** model simultaneously.

```mermaid
graph TD
    A["Shared Abiotic Parameters θⱼ<br/>(Linear: βⱼ | Gaussian: μⱼ, τⱼ | BNN)"] --> B["PA Data<br/>ZIB Likelihood"]
    A --> C["PO Data<br/>PPP Likelihood"]
    
    B --> B1["Fundamental:<br/>cloglog(P_pool)<br/>= α_pa,j + f(X_pa,i, θⱼ)"]
    B --> B2["Disruption Gate:<br/>logit(π_zero)<br/>= γ₀ + WZᵀ"]
    B --> B3["Realised:<br/>P_real = P_pool × (1-π_zero)"]
    B --> B4["Likelihood:<br/>Y_pa,ij ~ Bernoulli(P_real)"]
    
    C --> C1["Intensity:<br/>log λ_po,ij<br/>= α_po,j + f(X_po,i, θⱼ)<br/>+ V_i δ_j"]
    C --> C2["Poisson Point Process Likelihood:<br/>Observation factor + Quadrature integral"]
    
    B1 --> D["Joint Likelihood Optimization"]
    B2 --> D
    B3 --> D
    B4 --> D
    C1 --> D
    C2 --> D
    
    D --> E["log p(Y_pa, Y_po | θ, α, W, Z, δ)"]
    
    style A fill:#e1f5ff
    style B fill:#f3e5f5
    style C fill:#e8f5e9
    style D fill:#fff3e0
    style E fill:#fce4ec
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

For presence-only occurrence records $m \in \{1, \ldots, N_{\text{obs}}\}$ and environmental background quadrature points $k \in \{1, \ldots, N_{\text{bg}}\}$:

#### Log-Intensity Function ($\log \lambda_{\text{po}}$)
$$\log \lambda_{\text{po}, ij} = \alpha_{\text{po}, j} + f(\mathbf{X}_{\text{po}, i}, \boldsymbol{\theta}_j) + V_i \delta_j$$
where:
- $\alpha_{\text{po}, j} \sim \mathcal{N}(0, 1)$ is the baseline occurrence rate for species $j$ under presence-only sampling.
- $f(\mathbf{X}_{\text{po}, i}, \boldsymbol{\theta}_j)$ is the **shared** abiotic response evaluated at observation location $i$.
- $V_i$ is the sampling effort / observer bias covariate at location $i$ (inputted with the `bias_po` argument).
- $\delta_j \sim \mathcal{N}(0, 1)$ is the species-specific response to observer sampling bias.

#### Point Process Likelihood
The log-likelihood consists of the sum of log-intensities at occurrence locations minus the spatial integral evaluated over $N_{\text{bg}}$ background quadrature points:
$$\log L_{\text{po}} = \sum_{m=1}^{N_{\text{obs}}} \log \lambda_{\text{po}}(s_m, j_m) - \sum_{j=1}^S \frac{1}{N_{\text{bg}}} \sum_{k=1}^{N_{\text{bg}}} \exp\Big(\alpha_{\text{po}, j} + f\big(\mathbf{X}_{\text{bg}, k}, \boldsymbol{\theta}_j\big)\Big)$$

---

### 4. Joint Likelihood Formulation & Dataset Balancing (`pa_po_weight`)

During inference, BID3M evaluates both likelihood components simultaneously:
$$\log p(Y_{\text{pa}}, Y_{\text{po}} \mid \boldsymbol{\theta}, \dots) = w_{\text{pa}} \cdot \log p(Y_{\text{pa}} \mid \boldsymbol{\theta}, \boldsymbol{\alpha}_{\text{pa}}, \boldsymbol{\gamma}_{\text{zero}}, \mathbf{W}, \mathbf{Z}) + w_{\text{po}} \cdot \log p(Y_{\text{po}} \mid \boldsymbol{\theta}, \boldsymbol{\alpha}_{\text{po}}, \boldsymbol{\delta})$$

The shared parameters $\boldsymbol{\theta}_j$ receive posterior information from both datasets simultaneously, allowing presence-only occurrence data to inform environmental niches while presence-absence survey data anchors niche limits with verified absences and isolates the disruption gate $\pi_{\text{zero}}$.

#### Sample-Size Scaled Balancing
Because opportunistic presence-only records often outnumber standardized survey plots by orders of magnitude ($N_{\text{po}} \gg N_{\text{pa}}$), unweighted joint likelihoods can suffer from "likelihood swamping"—where raw volume overrides survey precision.

BID3M provides the **`pa_po_weight`** parameter to explicitly balance scientific confidence between datasets. When target balance $(\alpha_{\text{pa}}, \alpha_{\text{po}})$ is specified (e.g. `(0.75, 0.25)` or `{"pa": 0.75, "po": 0.25}`):

$$w_{\text{pa}} = 1.0, \quad w_{\text{po}} = \left(\frac{N_{\text{pa}}}{N_{\text{po}}}\right) \cdot \left(\frac{\alpha_{\text{po}}}{\alpha_{\text{pa}}}\right)$$

This guarantees that the standardized survey data genuinely commands the desired proportion (e.g. 75%) of the total gradient trajectory during optimization regardless of the size of the PO dataset.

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
- Pandas, NumPy, Rasterio, scikit-learn, SciPy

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

## Example Notebooks & Tutorials

Interactive Jupyter notebooks demonstrating end-to-end workflows are available in the [`examples/`](examples/) directory:

| Notebook | Description | Key Topics |
| :--- | :--- | :--- |
| **[`demo_bid3m.ipynb`](examples/demo_bid3m.ipynb)** | **Model Fitting & Comparison Tutorial** | • Standalone PA vs Joint (PA + PO) model fitting<br/>• ELBO optimization loss curves<br/>• Niche optima ($\boldsymbol{\mu}$) shifts & parameter summaries<br/>• Site-level Potential, Realised, and Dark Diversity decomposition<br/>• Continuous landscape occurrence rate ($\lambda_{\text{po}}$) predictions |
| **[`spatial_interpolation_workflow.ipynb`](examples/spatial_interpolation_workflow.ipynb)** | **Spatial Extrapolation with AlphaEarth & GEE** | • Exporting disruption parameters ($\gamma_{\text{zero}}$, $\mathbf{w}_i$, $\mathbf{z}_j$) to CSV<br/>• Google Earth Engine / AlphaEarth satellite embedding extraction<br/>• ML regression interpolation of $\mathbf{w}_i \to W_k(s)$ GeoTIFF rasters<br/>• Reconstructing species $\pi_{\text{zero}}(s)$ rasters via `compute_pi_zero_from_rasters()`<br/>• Mapping continuous landscape Dark Diversity ($P_{\text{dark}}(s) = P_{\text{pool}}(s) \times \pi_{\text{zero}}(s)$) |

To run the notebooks:
```bash
jupyter lab examples/
```

---

## Input Data Structures & Column Specifications

The table below outlines the required DataFrame structures, expected column names, and matching rules for all input datasets:

### 1. Presence-Absence (PA) Data
| Argument | Dimensions | Column Names | Description & Matching Rules |
| :--- | :--- | :--- | :--- |
| **`y_pa`** | $(N_{\text{sites}} \text{ sites} \times S \text{ species})$ | **Species names** (e.g. `Pinus_sylvestris`, `Quercus_robur`) | Binary presence/absence ($0/1$) or non-negative count survey data. Column headers define the canonical species names. |
| **`x_pa`** | $(N_{\text{sites}} \text{ sites} \times P \text{ env vars})$ | **Environmental variable names** (e.g. `temp`, `precip`, `pH`) | Continuous or categorical abiotic environmental predictors at survey sites. |
| **`coords_pa`** *(optional)* | $(N_{\text{sites}} \text{ sites} \times 2 \text{ cols})$ | **`('x', 'y')`**, **`('lon', 'lat')`**, or **`('long', 'lat')`** | Spatial coordinates of survey sites. When provided, automatically enables the **Spatial Gaussian Random Field** prior on latent disruption factors $\mathbf{W}(s)$. |

### 2. Presence-Only (PO) Data
| Argument | Dimensions | Column Names | Description & Matching Rules |
| :--- | :--- | :--- | :--- |
| **`y_po`** | $(N_{\text{obs}} \text{ records} \times 3 \text{ cols})$ | **`'species'`**, **`'x'`**, **`'y'`** | • **`'species'`**: Species name for each record (every value must match a column name in `y_pa`).<br/>• **`'x'`** & **`'y'`**: Spatial coordinates (longitude/latitude or projected $X/Y$). |
| **`x_po`** | $(N_{\text{obs}} \text{ records} \times P \text{ env vars})$ | **Same environmental columns as `x_pa`** | Abiotic predictors extracted at each observation point. Column names must match `x_pa` exactly. |
| **`bias_po`** | $(N_{\text{obs}} \text{ records} \times 1 \text{ col})$ | **Any single column name** (e.g. `'V'` or `'bias'`) | Observer effort / accessibility bias term $V_i$ for each observation row in `y_po`. |
| **`bg_po`** | $(N_{\text{bg}} \text{ points} \times P \text{ env vars})$ | **Same environmental columns as `x_pa`** | Quadrature / background points across continuous environmental space. Columns must match `x_pa`. |

### 3. Dataset Balancing & Likelihood Weighting
| Argument | Type | Valid Formats | Description & Behavior |
| :--- | :--- | :--- | :--- |
| **`pa_po_weight`** | `tuple`, `list`, `dict`, or `None` | `(0.75, 0.25)`, `[75, 25]`, `{'pa': 0.75, 'po': 0.25}`, or `{'zib': 0.75, 'ppp': 0.25}` | Desired relative gradient balance between PA (ZIB) and PO (PPP) likelihoods. Automatically scaled by sample sizes ($N_{\text{pa}}$, $N_{\text{po}}$) to prevent likelihood swamping. Defaults to `None` (unweighted). |

```
PA Data:
  y_pa:          [ Species_1 | Species_2 | ... | Species_S ]  (Rows: PA Sites)
  x_pa:          [ Env_1     | Env_2     | ... | Env_P     ]  (Rows: PA Sites)

PO Data:
  y_po:          [ x         | y         | species         ]  (Rows: N_obs records)
  x_po:          [ Env_1     | Env_2     | ... | Env_P     ]  (Rows: N_obs records)
  bias_po:       [ V                                       ]  (Rows: N_obs records)
  bg_po:         [ Env_1     | Env_2     | ... | Env_P     ]  (Rows: N_bg background points)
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
    
    # Dataset Balancing (Sample-Size Scaled)
    pa_po_weight=(0.75, 0.25),   # 75% PA (ZIB) vs 25% PO (PPP) gradient influence
    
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

### 3. Spatial ZIB Model Fitting (Spatial Autocorrelation via `coords_pa`)

When site geographic coordinates are provided, BID3M automatically fits a **Spatial Gaussian Random Field** on the latent degradation factors $\mathbf{W}(s)$ using Hilbert Space Gaussian Process (HSGP) basis expansion:

```python
import pandas as pd
from bid3m import BID3M

# Load survey presence/absence, environmental predictors, and geographic coordinates
pa_survey = pd.read_csv("data/Y.csv", index_col=0)
pa_env = pd.read_csv("data/X.csv", index_col=0)
pa_coords = pd.read_csv("data/coords.csv", index_col=0)  # Columns: 'x', 'y' (or 'lon', 'lat')

# Fitting with coords_pa automatically activates the spatial model
model = BID3M(
    y_pa=pa_survey,
    x_pa=pa_env,
    coords_pa=pa_coords,         # <--- Automatically activates Spatial HSGP on W(s)
    model_type="gaussian",
    num_factors=5,
    method="svi",
    cuda=True,
)

print(f"Is spatial model: {model.is_spatial}")  # True

# Export clean, spatially regularized W factors for downstream AlphaEarth training:
disruption_csvs = model.disruption_export(dir_path="exported_params/")
```

---

## Spatial Autocorrelation (SAC) & Spatial Factor Analysis

### 1. Scientific Rationale & Ecological Motivation
In ecological community modeling, survey sites close to one another often exhibit correlated species absences due to unmeasured, spatially contiguous processes:
- **Spatial Clustering of Human Pressures:** Anthropogenic disturbances (e.g. logging roads, agricultural expansion, fragmentation, urban encroachment) are spatially continuous rather than independent point anomalies.
- **Eliminating Spatial Pseudo-Replication:** Treating nearby sites as independent observations ($i.i.d.$) leads to false statistical overconfidence (Type I error).
- **Preserving Pure Abiotic Niches:** In BID3M, spatial autocorrelation is placed **strictly on the latent degradation factors $\mathbf{W}(s)$**, rather than inside the abiotic niche $f(\mathbf{X})$. This prevents spatial confounding—ensuring that $f(\mathbf{X})$ captures genuine physiological environmental tolerances transferable under future climate scenarios, while $\mathbf{W}(s)$ absorbs spatial habitat degradation.

### 2. Mathematical Formulation (2D Hilbert Space Gaussian Process)
To scale efficiently to tens of thousands of survey sites and thousands of species without expensive $\mathcal{O}(N^3)$ Gaussian Process covariance inversions, BID3M employs a **2D Hilbert Space Gaussian Process (HSGP)** basis expansion:

1. **Domain Transformation:** Site coordinates $(x_i, y_i)$ are centered and bounded within $[ -L_1, L_1 ] \times [ -L_2, L_2 ]$ with a boundary inflation factor $c = 1.2$.
2. **Orthonormal Laplace-Beltrami Eigenfunctions:** A 2D sine basis matrix $\boldsymbol{\Phi} \in \mathbb{R}^{N_{\text{sites}} \times M}$ is precomputed in closed form:
   $$\phi_{m_1, m_2}(x, y) = \frac{1}{\sqrt{L_1 L_2}} \sin\left(\frac{m_1 \pi (x + L_1)}{2 L_1}\right) \sin\left(\frac{m_2 \pi (y + L_2)}{2 L_2}\right)$$
   where $m_1 \in \{1, \dots, M_1\}$, $m_2 \in \{1, \dots, M_2\}$, yielding $M = M_1 \times M_2$ basis functions (default: $8 \times 8 = 64$).
3. **Spectral Weight Prior:** The model samples global spectral weights $\mathbf{B} \in \mathbb{R}^{K \times M} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:
   $$\mathbf{W}_{\text{batch}} = \boldsymbol{\Phi}_{\text{batch}} \mathbf{B}^T \in \mathbb{R}^{\text{batch\_size} \times K}$$
   $$\text{logit}(\boldsymbol{\pi}_{\text{zero, batch}}) = \boldsymbol{\gamma}_0 + \mathbf{W}_{\text{batch}} \mathbf{Z}^T$$

### 3. Integration with AlphaEarth Foundation Models
BID3M integrates seamlessly into a two-stage physical habitat degradation workflow:

```
┌──────────────────────────────────────────────────────────────┐
│ Stage 1: BID3M (Statistical Inference & Regularization)     │
│ - Learns species abiotic niches f(X) from survey data.       │
│ - Uses HSGP prior to extract clean, spatially regularized W. │
└──────────────────────────────┬───────────────────────────────┘
                               │ w_i.csv (spatially coherent site factors)
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ Stage 2: AlphaEarth (Geophysical Mapping)                    │
│ - Trains on BID3M's W using satellite/geophysical embeddings.│
│ - Projects W across the landscape with sharp field boundaries│
│   and habitat patch geometry.                                │
└──────────────────────────────┬───────────────────────────────┘
                               │ w_factor_1.tif, ..., w_factor_K.tif
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ Stage 3: Spatial Disruption & Dark Diversity Maps            │
│ - compute_pi_zero_from_rasters() creates species disruption  │
│   maps reflecting physical landscape reality.                │
└──────────────────────────────────────────────────────────────┘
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

## Statistical Validation & Spatial Cross-Validation

BID3M includes site-level model evaluation metrics and $k$-fold spatial block cross-validation in [`bid3m.evaluate`](src/bid3m/evaluate.py), with a runnable CLI workflow in [`validation/`](validation/README.md).

### 1. Spatial Block Cross-Validation (`spatial_block_cv`)

```python
from bid3m import spatial_block_cv

cv_results = spatial_block_cv(
    # PA ZIB model
    y_pa=y_pa,
    x_pa=x_pa,
    coords=site_coords,      # use coords for spatial blocking (or coords_pa to also enable HSGP)
    # PO PPP model (optional)
    y_po=y_po,
    x_po=x_po,
    bias_po=bias_po,
    bg_po=bg_po,
    coords_po=coords_po,     # DataFrame with (x, y) or (lon, lat) for PO records
    coords_bg=coords_bg,     # optional DataFrame with (x, y) or (lon, lat) for bg_po
    pa_po_weight=[0.5, 0.5],
    # Model & CV options
    model_type="gaussian",
    num_factors=5,
    num_iterations=2500,
    num_samples=100,
    cuda=True,
    n_folds=5,
    block_size=25000.0,      # 25 km x 25 km spatial blocks (metre-based CRS)
)

cv_results["overall_summary"]   # Mean +/- SD across folds + pooled OOF & community metrics
cv_results["fold_summaries"]    # Per-fold summary DataFrame
cv_results["per_species_oof"]   # Per-species AUC-ROC, AUC-PR, Boyce, TSS, Sensitivity, Specificity, Brier
cv_results["calibration"]       # Pooled 10-bin reliability / calibration deciles
cv_results["po_boyce_oof"]      # Per-species PO Boyce Index (when y_po & bg_po are supplied)
```

### 2. Evaluating a Fitted Model (`evaluate_site_predictions`)

```python
from bid3m import evaluate_site_predictions

# In-sample or held-out site evaluation on P_realised
y_pred_test = model.realised(x=x_test, coords=coords_test)
eval_res = evaluate_site_predictions(y_test, y_pred_test)

eval_res["summary"]     # Macro-averaged species metrics + JSDM community metrics
eval_res["community"]   # Site richness r, rho, R^2, RMSE, MAE, and mean Sorensen similarity
```

See [`validation/README.md`](validation/README.md) for full details on all metrics, formulas, interpretation, and CLI usage (`validation/run_spatial_cv.py`).

---

## License & Citation

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). This project is an output of the [SustainScapes](https://bio.au.dk/en/research/research-centres/sustainscapes) project at Aarhus University, funded by the Novo Nordisk Foundation (grant NNF20OC0059595).