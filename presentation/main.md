# An Integrated Bayesian Framework for Dark Diversity: Fusing Presence–Absence and Presence–Only Data for Spatial Prioritisation

> **Presenter:** David Y. Shen  
> **Format:** 15–20 Minute Oral Presentation  
> **Target Audience:** Quantitative Ecologists, Statistical Modellers, and Spatial Biogeographers  
> **Core Focus:** The statistical architecture, joint likelihood formulation, dataset weighting, and inference of the integrated model (BID3M).

---

## Slide Overview & Timing Guide (15–20 Mins)

| Slide | Title | Suggested Timing | Presentation Segment | Core Focus & Feedback Targets |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Title Slide | 1.0 min | Introduction | The integrated modeling framework |
| **2** | Motivation: Spatial Prioritisation Needs Dark Diversity | 1.0 min | Problem Hook | Why we need continuous surfaces of missing species |
| **3** | The Data Dilemma: Sparse Surveys vs. Biased Big Data | 1.5 min | Methodological Dilemma | Why neither dataset can solve this alone |
| **4** | The Integrated Solution: Joint ZIB + PPP Architecture | 1.5 min | **Joint Architecture** | High-level data fusion overview |
| **5** | Submodel 1: Presence–Absence via Zero-Inflated Bernoulli | 1.5 min | **Statistical Formulation** | Decomposing $P_{\text{pool}}$ and disruption gate $\pi_{\text{zero}}$ |
| **6** | Submodel 2: Presence–Only via Inhomogeneous Poisson Process | 1.5 min | **Statistical Formulation** | Point-process intensity & background quadrature |
| **7** | The Shared Parameter Bridge: Coupling the Submodels | 1.5 min | **Joint Integration** | How the abiotic niche $\boldsymbol{\theta}_j$ ties the models |
| **8** | Joint Likelihood Formulation & Likelihood Swamping | 2.0 min | **Joint Integration** | **[Key Feedback Area]** Sample-size scaled weighting ($w_{\text{pa}}, w_{\text{po}}$) |
| **9** | Latent Factor Disruption & Residual Attribution | 1.5 min | **Statistical Formulation** | Matrix factorisation ($W Z^T$) & why anchoring prevents cheating |
| **10** | Bayesian Inference via Stochastic Variational Inference (SVI) | 1.5 min | **Inference Engine** | AutoNormal variational family, ELBO & mini-batching |
| **11** | From Inferred Parameters to Spatial Prioritisation | 1.5 min | Practical Payoff | AlphaEarth satellite embeddings & Marxan/Zonation layers |
| **12** | Model Behavior & Empirical Validation | 1.0 min | Results | How joint modeling shifts niche optima & isolates loss |
| **13** | **Open Methodological Questions for Feedback** | 2.0 min | **Audience Discussion** | **Primary discussion slide for expert critique** |
| **14** | Summary & Acknowledgments | 0.5 min | Wrap-up | Project details & repo |

---

<!-- SLIDE 1 -->
## Slide 1: Title Slide

### **Integrating Presence–Absence and Presence–Only Data to Model Dark Diversity: A Joint Bayesian Approach**
*Fusing Field Surveys and Opportunistic Records for Continuous Landscape Prioritisation*

* **Presenter:** David Y. Shen
* **Affiliation:** SustainScapes, Department of Biology, Aarhus University
* **Talk Goal:** Presenting the integrated statistical framework of BID3M, detailing the joint likelihood architecture, and seeking expert feedback on likelihood weighting, latent factor attribution, and validation.

> **Speaker Notes:**  
> "Good morning, everyone. Today, I am presenting our work on BID3M—a Bayesian Integrated Dark Diversity Distribution Model. While our ultimate application is spatial prioritisation in nature restoration, the core scientific innovation of this work lies in how we statistically integrate two fundamentally different types of ecological data: structured presence–absence surveys and unstructured presence-only records. I am particularly eager to dive into our joint likelihood formulation, our dataset weighting scheme, and our inference engine, and I look forward to your critical feedback on these modeling choices."

---

<!-- SLIDE 2 -->
## Slide 2: Motivation: Spatial Prioritisation Needs Dark Diversity

### The Practical Hook: Continuous Maps of Missing Species
* **The Goal:** Systematically identify where habitat restoration will yield the highest biodiversity uplift.
* **The Missing Metric:** **Dark Diversity**—species that are abiotically and biogeographically suitable for a site, but are absent due to local anthropogenic disturbance.
* **The Spatial Bottleneck:**
  * Spatial prioritisation tools (e.g. **Marxan**, **Zonation**) require **continuous, wall-to-wall GIS surfaces**.
  * Previous dark diversity approaches (e.g. Beals' index, empirical co-occurrences) are **strictly site-bound points** requiring exhaustive surveys at that exact location.
  * We cannot prioritise land if 99% of candidate parcels (arable fields, degraded forests) are invisible to our models.
* **The Objective:** Build an integrated model capable of estimating both **Abiotic Potential** and **Local Degradation**, projecting them continuously across entire landscapes.

> **Speaker Notes:**  
> "To set the stage briefly: nature restoration relies on spatial prioritisation algorithms to allocate conservation funding. But those algorithms currently ignore dark diversity. Why? Because existing dark diversity methods are purely post-hoc co-occurrence metrics calculated on surveyed plots. They cannot project into space. To solve this, we needed to reformulate dark diversity from scratch as a predictive statistical model. And that immediately brought us face-to-face with a classic ecological data integration challenge."

---

<!-- SLIDE 3 -->
## Slide 3: The Data Dilemma: Sparse Surveys vs. Biased Big Data

### Two Imperfect Datasets with Complementary Strengths
| Property | Presence–Absence Surveys (PA) | Presence-Only Records (PO / GBIF) |
| :--- | :--- | :--- |
| **Volume** | Small ($N \sim 10^2 - 10^3$ sites) | Massive ($N \sim 10^5 - 10^7$ occurrences) |
| **Absences** | **Verified absences** (essential to detect degradation) | **No absences** (cannot distinguish unsuitability from disruption) |
| **Spatial Coverage** | Limited to designated monitoring plots | Broad, continuous landscape coverage |
| **Observer Bias** | Low (standardized survey protocol) | **Severe** (roads, cities, observer preferences) |
| **Niche Estimation** | Weak across full macro-environmental gradients | **Strong** across broad environmental space |

$$\text{\bf Question: } \text{How can we fuse both datasets so PO anchors the niche, while PA isolates degradation?}$$

> **Speaker Notes:**  
> "Here is the fundamental data dilemma. In ecology, we have standardized presence–absence survey plots. They are gold standard because they record verified absences—which is the only way you can detect that a species was excluded by habitat degradation. But they are tiny in sample size and spatially sparse. On the other hand, we have opportunistic presence-only records from GBIF and citizen science. They provide millions of data points across the whole environmental gradient, but they have zero absences and severe observer bias. If we want continuous spatial prediction of dark diversity, neither dataset can do it alone. We must integrate them."

---

<!-- SLIDE 4 -->
## Slide 4: The Integrated Solution: Joint ZIB + PPP Architecture

### Unifying Two Ecological Processes Under a Shared Niche

```
       ┌─────────────────────────────────────────────────────────────┐
       │             Shared Abiotic Parameters θ_j                   │
       │     (Quadratic Gaussian: Optima μ_j, Precision τ_j)         │
       └──────────────┬───────────────────────────────┬──────────────┘
                      │                               │
       Presence–Absence (PA) Data             Presence–Only (PO) Data
                      │                               │
       ┌──────────────▼──────────────┐ ┌──────────────▼──────────────┐
       │   Process 1: Abiotic Niche  │ │  PO Intensity log λ_po,ij   │
       │  cloglog(P_pool) = α_pa + f │ │    = α_po,j + f + V_i δ_j   │
       │                             │ └──────────────┬──────────────┘
       │   Process 2: Disruption     │                │
       │   logit(π_zero) = γ_0 + WZᵀ │                ▼
       │                             │ ┌─────────────────────────────┐
       │   Realised Probability      │ │   PPP Log-Likelihood        │
       │   P_real = P_pool(1-π_zero) │ │ (Observed points + Integral │
       │                             │ │  over background quadrature)│
       │   Observation Likelihood    │ └──────────────┬──────────────┘
       │   Y_pa,ij ~ Bern(P_real)    │                │
       └──────────────┬──────────────┘                │
                      │                               │
                      └───────────────┬───────────────┘
                                      ▼
                      ┌───────────────────────────────┐
                      │  Joint Likelihood Balancing   │
                      │   w_pa · log L_pa +           │
                      │   w_po · log L_po             │
                      │  (Sample-size scaled weights) │
                      └───────────────────────────────┘
```

> **Speaker Notes:**  
> "This diagram outlines our joint architecture. We construct an integrated model with two distinct likelihood branches. On the left is a Zero-Inflated Bernoulli (ZIB) model operating on survey plots. It models both abiotic suitability and an unmeasured disruption gate. On the right is an Inhomogeneous Poisson Point Process (PPP) operating on presence-only occurrences, modeling occurrence intensity while controlling for observer effort. The crucial linchpin is at the top: the abiotic environmental niche function, f(X, theta), is mathematically shared across both branches."

---

<!-- SLIDE 5 -->
## Slide 5: Submodel 1: Presence–Absence via Zero-Inflated Bernoulli

### Disentangling Potential Suitability from Disruption
For survey site $i \in \{1, \dots, N_{\text{pa}}\}$ and species $j \in \{1, \dots, S\}$:

* **Process 1: Fundamental Suitability ($P_{\text{pool}}$)**
  * Evaluated via an asymmetric **complementary log-log (`cloglog`)** link:
    $$\text{cloglog}(P_{\text{pool}, ij}) = \alpha_{\text{pa}, j} + f(\mathbf{X}_{\text{pa}, i}, \boldsymbol{\theta}_j)$$
    $$P_{\text{pool}, ij} = 1 - \exp\Big(-\exp\big(\alpha_{\text{pa}, j} + f(\mathbf{X}_{\text{pa}, i}, \boldsymbol{\theta}_j)\big)\Big)$$
  * $\alpha_{\text{pa}, j} \sim \mathcal{N}(0, 1)$: Species baseline suitability under survey sampling.

* **Process 2: Disruption Gate ($\pi_{\text{zero}}$)**
  * Latent matrix factorisation on the **logit** scale:
    $$\text{logit}(\pi_{\text{zero}, ij}) = \gamma_{\text{zero}, j} + \mathbf{w}_i^T \mathbf{z}_j, \quad \mathbf{w}_i \in \mathbb{R}^K, \; \mathbf{z}_j \in \mathbb{R}^K$$
  * $\mathbf{w}_i$: Latent site degradation score; $\mathbf{z}_j$: Species vulnerability loadings.

* **Realised Likelihood:**
  $$P_{\text{realised}, ij} = P_{\text{pool}, ij} \times (1 - \pi_{\text{zero}, ij})$$
  $$Y_{\text{pa}, ij} \sim \text{Bernoulli}(P_{\text{realised}, ij})$$

> **Speaker Notes:**  
> "In Submodel 1, we use a Zero-Inflated Bernoulli. Notice how it mirrors ecological reality: a species occurs at a survey plot only if it is abiotically suitable (Process 1) AND it escapes local degradation (Process 2). The disruption gate, pi_zero, acts as an absolute mathematical veto over abiotic suitability. If a site has the right climate and soil (P_pool = 1), but high disturbance locks it out (pi_zero = 1), the realised probability collapses to zero. That species mathematically becomes part of Dark Diversity."

---

<!-- SLIDE 6 -->
## Slide 6: Submodel 2: Presence–Only via Inhomogeneous Poisson Process

### Modeling Occurrence Density while Correcting for Observer Effort
For occurrence records $m \in \{1, \dots, N_{\text{obs}}\}$ and background quadrature points $k \in \{1, \dots, N_{\text{bg}}\}$:

* **Log-Intensity Function ($\log \lambda_{\text{po}}$):**
  $$\log \lambda_{\text{po}, ij} = \alpha_{\text{po}, j} + f(\mathbf{X}_{\text{po}, i}, \boldsymbol{\theta}_j) + V_i \delta_j$$
  * $\alpha_{\text{po}, j} \sim \mathcal{N}(0, 1)$: Species reporting baseline in opportunistic data.
  * $f(\mathbf{X}_{\text{po}, i}, \boldsymbol{\theta}_j)$: **Shared** abiotic response evaluated at observation location.
  * $V_i$: Observer effort / accessibility bias covariate (e.g. distance to roads, population density).
  * $\delta_j \sim \mathcal{N}(0, 1)$: Species-specific sensitivity to observer bias.

* **Quadrature Point Process Likelihood:**
  $$\log L_{\text{po}} = \underbrace{\sum_{m=1}^{N_{\text{obs}}} \log \lambda_{\text{po}}(s_m, j_m)}_{\text{Reward: high intensity at observed points}} - \underbrace{\sum_{j=1}^S \frac{1}{N_{\text{bg}}} \sum_{k=1}^{N_{\text{bg}}} \exp\Big(\alpha_{\text{po}, j} + f(\mathbf{X}_{\text{bg}, k}, \boldsymbol{\theta}_j)\Big)}_{\text{Penalty: integrated background intensity across landscape}}$$

> **Speaker Notes:**  
> "In Submodel 2, we treat the presence-only records as an Inhomogeneous Poisson Point Process. The intensity function has three parts: species reporting baseline, the shared abiotic niche, and an observer bias term, V * delta, which controls for the fact that citizen scientists mostly look near roads and cities. The log-likelihood sums the log-intensity at observed points, minus the spatial integral across background quadrature points. This prevents the model from trivially predicting infinite intensity everywhere."

---

<!-- SLIDE 7 -->
## Slide 7: The Shared Parameter Bridge: Coupling the Submodels

### How Information Flows Across Datasets
The two submodels are strictly coupled through the abiotic niche function $f(\mathbf{X}, \boldsymbol{\theta}_j)$.

* **Primary Specification: Quadratic Gaussian Unimodal Response**
  $$f(\mathbf{X}_i, \boldsymbol{\mu}_j, \boldsymbol{\tau}_j) = -\sum_{m=1}^P \tau_{mj} \big(X_{im} - \mu_{mj}\big)^2$$
  * $\boldsymbol{\mu}_j \in \mathbb{R}^P \sim \mathcal{N}(0, 1)$: Environmental optima along $P$ predictors.
  * $\boldsymbol{\tau}_j \in \mathbb{R}^P_{>0} \sim \text{LogNormal}(0, 1)$: Niche precision (inverse breadth, $\tau = \frac{1}{2\sigma^2}$).
* **Why Gaussian Unimodal?**
  * Grounded in Hutchinsonian niche theory (symmetrical decay around an optimum).
  * Smooth, globally concave in parameter space, highly identifiable in joint estimation.
* **Alternative Forms Supported:** Linear ($\mathbf{X} \boldsymbol{\beta}$) and 2-layer Bayesian Neural Networks (BNN).

> **Speaker Notes:**  
> "How are the two submodels bound together? Through the parameter vector theta. We use a Quadratic Gaussian unimodal response. Each species has an optimum, mu, and a precision, tau, for each environmental variable. In Pyro, mu and tau are sampled once from global priors, and then plugged simultaneously into both the ZIB likelihood and the PPP likelihood. When backpropagation runs during inference, gradients flow into mu and tau from both the presence-absence survey plots and the presence-only observation records."

---

<!-- SLIDE 8 -->
## Slide 8: Joint Likelihood Formulation & Likelihood Swamping

### [Key Feedback Area] Balancing Gradient Trajectories Across Disparate Sample Sizes

$$\log L_{\text{joint}}(\boldsymbol{\Theta}) = w_{\text{pa}} \cdot \log L_{\text{ZIB}}(Y_{\text{pa}} \mid \boldsymbol{\theta}, \mathbf{W}, \mathbf{Z}) + w_{\text{po}} \cdot \log L_{\text{PPP}}(Y_{\text{po}} \mid \boldsymbol{\theta}, \boldsymbol{\delta})$$

* **The Problem of "Likelihood Swamping":**
  * If unweighted ($w_{\text{pa}} = 1, w_{\text{po}} = 1$), because $N_{\text{obs}} \sim 10^5 \gg N_{\text{pa}} \sim 10^3$, the raw number of terms in $\log L_{\text{po}}$ completely dominates the gradient.
  * The optimizer effectively ignores survey absences and optimizes purely for the presence-only data!
* **Our Sample-Size Scaled Balancing Scheme:**
  $$w_{\text{pa}} = 1.0, \qquad w_{\text{po}} = \left(\frac{N_{\text{pa}}}{N_{\text{obs}}}\right) \cdot \left(\frac{r_{\text{po}}}{r_{\text{pa}}}\right)$$
  * $r_{\text{pa}}, r_{\text{po}}$: User-specified target gradient balance (e.g. $50:50$ balance $\implies r_{\text{pa}} = r_{\text{po}} = 0.5$).
  * Ensures that a single survey plot carries proportionally higher unit weight, guaranteeing true equality in gradient influence.

$$\text{\bf Feedback Question: } \text{How should } (r_{\text{pa}}, r_{\text{po}}) \text{ be tuned? Cross-validation? Pareto efficiency?}$$

> **Speaker Notes:**  
> "Now I come to one of our primary methodological questions for you today: joint likelihood balancing. If you simply sum the log-likelihoods, you suffer from 'likelihood swamping'. When you have 500,000 GBIF records and 500 survey plots, the optimizer follows the gradient of the 500,000 points and completely ignores the survey plots. To fix this, we implemented a sample-size scaled weighting scheme. We down-weight the point-process likelihood by the ratio of sample sizes, multiplied by a target balance ratio. If we set r_pa = r_po = 0.5, the total gradient force of the survey dataset equals the total gradient force of the presence-only dataset. I would love to hear your thoughts on whether this target ratio should be calibrated via cross-validation or Pareto frontiers."

---

<!-- SLIDE 9 -->
## Slide 9: Latent Factor Disruption & Residual Attribution

### Why Anchoring the Niche Prevents the Model from "Cheating"
* **The Disruption Formulation:** $\text{logit}(\pi_{\text{zero}, ij}) = \gamma_{\text{zero}, j} + \sum_{k=1}^K w_{ik} z_{jk} \quad (K=5)$
* **Residual Latent Factor Attribution:**
  * The model tests what measured abiotic predictors ($\mathbf{X}$) explain.
  * Coordinated, unexplained absences across sensitive species are captured in $\mathbf{W} \mathbf{Z}^T$ as site hostility.
* **Why the Integrated Model is Essential for Disruption:**
  * In a standalone ZIB model, if a species is missing from many plots, the model might just "cheat" by artificially narrowing the abiotic niche: *"maybe this species just hates this soil."*
  * **The PPP Anchor:** Because the presence-only data anchors the physiological niche across broad geographic space, the abiotic response $f(\mathbf{X})$ cannot shrink to fit localized survey zeros.
  * **The Result:** The model is forced to dump true local absences into the disruption gate $\pi_{\text{zero}}$.

> **Speaker Notes:**  
> "Here is why the joint model is statistically essential for dark diversity. If you fit a ZIB model on survey data alone, the model can 'cheat'. If a sensitive plant is missing from twenty degraded plots, the optimizer might simply say: 'let's make its temperature niche narrower so P_pool drops to zero.' But in our integrated model, the presence-only data prevents that. The PPP likelihood says: 'No, this plant thrives at that temperature across the rest of the continent.' Because the niche is anchored, the survey zeros have nowhere to go except into the latent disruption gate. Fusing the datasets forces the model to separate true physiological unsuitability from human degradation."

---

<!-- SLIDE 10 -->
## Slide 10: Bayesian Inference via Stochastic Variational Inference (SVI)

### Scaling to Hundreds of Sites and Species in Pyro
* **Why Not MCMC (NUTS)?**
  * Full-rank MCMC on joint models with $K=5$ latent factors, thousands of sites, and hundreds of species requires days to run and cannot handle mini-batching.
* **Our SVI Engine:**
  * Implemented in **Pyro / PyTorch** with GPU acceleration.
  * **Variational Family:** `AutoNormal` (mean-field Gaussian guide over unconstrained latent space).
  * **Custom Plate Mini-Batching:** We structured `create_plates` to allow site-level mini-batching on PA survey sites without breaking latent factor dimensions.
  * **Objective:** Maximizing the Evidence Lower Bound (ELBO):
    $$\text{ELBO}(\phi) = \mathbb{E}_{q_\phi(\boldsymbol{\Theta})}\Big[ w_{\text{pa}} \log L_{\text{pa}} + w_{\text{po}} \log L_{\text{po}} + \log p(\boldsymbol{\Theta}) - \log q_\phi(\boldsymbol{\Theta}) \Big]$$
  * Converges within $\sim 2{,}500$ iterations using the Adam optimizer ($\eta = 0.01$).

> **Speaker Notes:**  
> "For inference, we use Stochastic Variational Inference in Pyro. A joint model of this scale—hundreds of species, multiple latent factors, and thousands of points—is computationally prohibitive for NUTS MCMC. By defining an AutoNormal variational guide and structuring site-level mini-batch plates, we maximize the ELBO using Adam on modern GPUs in under twenty minutes. Following convergence, we draw 1,000 posterior parameter samples for prediction."

---

<!-- SLIDE 11 -->
## Slide 11: From Inferred Parameters to Spatial Prioritisation

### Ground-Truthing and Continuous Landscape Projection
* **Stage 1 (Inference):** BID3M estimates $\boldsymbol{\mu}_j, \boldsymbol{\tau}_j, \gamma_{\text{zero}, j}, \mathbf{z}_j$ globally, and $\mathbf{w}_i$ at surveyed plots.
* **Stage 2 (Spatial Extrapolation via AlphaEarth):**
  * We extract 64-band multimodal satellite embeddings from **Google DeepMind’s AlphaEarth** on GEE.
  * Regress latent disruption scores against satellite embeddings:
    $$W_k(s) = \text{RandomForest}_k\Big(\mathbf{E}_{\text{AlphaEarth}}(s)\Big)$$
* **Stage 3 (Prioritisation Outputs):**
  * **Potential Richness:** $R_{\text{potential}}(s) = \sum_j P_{\text{pool}, j}(s)$
  * **Dark Diversity Richness:** $R_{\text{dark}}(s) = \sum_j P_{\text{pool}, j}(s) \times \pi_{\text{zero}, j}(s)$
  * **Degradation Index Surface:** $D(s) = \frac{R_{\text{dark}}(s)}{R_{\text{potential}}(s)} = \sum_j w_j(s) \pi_{\text{zero}, j}(s)$
  * Ready for direct ingestion into **Marxan** and **Zonation**.

> **Speaker Notes:**  
> "Once the joint model is fitted, how do we get to spatial prioritisation? In Stage 2, we take the latent disturbance scores, w_i, from our survey plots and predict them across continuous space using 64-band satellite embeddings from Google DeepMind's AlphaEarth. In Stage 3, we reconstruct continuous rasters of Potential Richness, Dark Diversity, and the Degradation Index. These wall-to-wall layers are formatted as standard GeoTIFFs, ready to be dropped straight into Marxan or Zonation."

---

<!-- SLIDE 12 -->
## Slide 12: Model Behavior & Empirical Validation

### What Happens When We Turn the Joint Likelihood On?
```
  Niche Optima (μ) Estimation:
  ┌────────────────────────────────────────────────────────┐
  │  Standalone ZIB (PA only): Wide posterior uncertainty  │
  │  Joint Model (PA + PO):   Sharp, stabilized posterior  │
  └────────────────────────────────────────────────────────┘

  Disruption Gate (π_zero) Separation:
  ┌────────────────────────────────────────────────────────┐
  │  Standalone ZIB: Niche shrinks to explain absences     │
  │  Joint Model:    Niche held firm; absences correctly   │
  │                  attributed to latent hostility        │
  └────────────────────────────────────────────────────────┘
```
* **Niche Stability:** Rare species in survey plots that only occurred 3 times have well-resolved niche optima ($\mu$) thanks to PO occurrence records.
* **Hostility Ground-Truthing:** Inferred latent hostility $W_1(s)$ strongly correlates with agricultural field borders, ditch networks, and intensive forestry in Denmark.

> **Speaker Notes:**  
> "What does the empirical comparison show? When we compare a standalone ZIB model to our joint model, two things happen. First, niche parameter uncertainty shrinks dramatically, especially for species that were rare in the survey plots. Second, the disruption gate isolates true human degradation. When we map our latent factors against Danish land use, the hostility surface aligns beautifully with historical ditch networks, drained fens, and intensive agricultural borders."

---

<!-- SLIDE 13 -->
## Slide 13: Open Methodological Questions for Feedback

### Where We Would Value Your Input
1. **Calibrating Dataset Weights ($w_{\text{pa}}$ vs. $w_{\text{po}}$):**
   * Currently, we set target balance $r_{\text{pa}} = r_{\text{po}} = 0.5$ and scale by sample sizes.
   * *Question:* Should this ratio be tuned dynamically via blocked spatial cross-validation, Pareto front optimization, or pseudo-marginal likelihoods?
2. **Accounting for Spatial Autocorrelation vs. Latent Hostility:**
   * If survey sites close to one another share unmeasured disturbance, does that belong in a spatial random field prior (e.g. HSGP on $\mathbf{W}$) or in the downstream satellite regression?
3. **Identifiability in Latent Matrix Factorisation:**
   * With $K=5$, factor loading signs are invariant: $(w)(z) = (-w)(-z)$. We resolve this via $\pi_{\text{zero}}$ probability mapping, but what structural constraints would you recommend?
4. **Evaluating Hold-Out Presence-Only Data:**
   * How should we best evaluate joint predictive accuracy: PA AUC/Brier score, PO spatial point-process deviance, or joint marginal log-likelihood?

> **Speaker Notes:**  
> "This brings me to the core reason I am presenting to you today: we want your methodological critique. First, on our dataset weighting scheme: how should we choose the optimal balance between survey plots and citizen science records? Second, on spatial autocorrelation: should spatial priors sit inside Pyro on the latent factors, or is handling spatial correlation in the downstream satellite model sufficient? Third, factor identifiability and rotational constraints in matrix factorisation. And finally, what validation metrics would you find most convincing for evaluating a joint model of this type?"

---

<!-- SLIDE 14 -->
## Slide 14: Summary & Acknowledgments

### Summary of Contributions
* **Integrated Statistical Reformulation:** Coupled a Zero-Inflated Bernoulli survey model with a Poisson Point Process occurrence model.
* **Balanced Joint Likelihood:** Solved likelihood swamping via sample-size scaled weighting ($w_{\text{po}} \propto N_{\text{pa}} / N_{\text{po}}$).
* **Anchored Disruption Attribution:** Used presence-only data to anchor physiological niches, forcing unexplained absences into latent degradation.
* **Operational Spatial Prioritisation:** Generates the first continuous, wall-to-wall rasters of Dark Diversity for conservation planning.

* **Open-Source Code:** `pip install bid3m` | `github.com/davidyshen/bid3m`
* **Funding & Support:** Novo Nordisk Foundation (SustainScapes, NNF20OC0059595) & Aarhus University.

**Thank you! Open for Questions & Discussion.**

> **Speaker Notes:**  
> "To summarize: by building a joint Bayesian framework that unites presence-absence surveys with presence-only biodiversity records, we have solved the data integration challenge and unlocked continuous dark diversity maps for spatial prioritisation. The package is fully open-source as 'bid3m'. Thank you for your time, and I look forward to our discussion."
