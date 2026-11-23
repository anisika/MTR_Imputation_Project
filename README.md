# Multi-Target Regression for Missing Value Imputation

<p align="left">
  <a href="https://github.com/anisika/MTR_Imputation_Project/releases/tag/v1.0"><img src="https://img.shields.io/badge/Release-v1.0-0F766E?style=flat-square" alt="Release v1.0"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/scikit--learn-%3E%3D1.6.1-F7931E?style=flat-square" alt="scikit-learn">
  <img src="https://img.shields.io/badge/PyTorch-%3E%3D2.3-EE4C2C?style=flat-square" alt="PyTorch">
  <img src="https://img.shields.io/badge/Optuna-%3E%3D4.0-4F46E5?style=flat-square" alt="Optuna">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-334155?style=flat-square" alt="MIT License"></a>
</p>

Official codebase, tuned hyperparameters, cross-dataset tables, and publication figures for:

> **A Study on Multi-Target Regression for Missing Value Imputation: Survey, Taxonomy, Meta-Imputation Framework, and Benchmark**  
> Anis Kazerooni, Ali Namazifar, and Mohammad Taheri  
> *Department of Computer Science, Engineering, and Information Technology, Shiraz University, Shiraz, Iran*

<p align="center">
  <a href="#overview">Overview</a> &middot;
  <a href="#how-supervised-mtr-models-become-imputers">Architecture</a> &middot;
  <a href="#model-taxonomy--categorization">Models</a> &middot;
  <a href="#evaluation-metrics--scopes">Metrics</a> &middot;
  <a href="#benchmark-datasets--missingness-simulation">Datasets</a> &middot;
  <a href="#main-results--key-outputs">Results</a> &middot;
  <a href="#repository-structure">Structure</a> &middot;
  <a href="#full-experimental-outputs-releases">Releases</a> &middot;
  <a href="#setup--usage">Usage</a> &middot;
  <a href="#citation">Citation</a>
</p>

---

## Overview

This repository evaluates Multi-Target Regression (MTR) as a unified framework for tabular Missing Value Imputation (MVI) under MCAR, MAR, and MNAR missingness (20% masking rate). Rather than predicting one incomplete column at a time, joint MTR learners share internal structure across correlated attributes.

- **154 Evaluated Configurations:** 69 benchmarked MTR and wrapper families (+2 auxiliary models: `GLOCAL`, `MRQ`) alongside 11 standard, deep generative, and fair-wrapped ablation controls.
- **26 Multi-Target Benchmarks:** Continuous tabular datasets spanning small-sample (*n* = 39), high-dimensional (*p* = 576), and large-scale (*n* = 9,803) scientific domains.
- **10 Metrics Across 4 Scopes:** Pointwise error, scale-invariant relative error, variance recovery, correlation, distributional divergence, and outlier-bounded loss across *Impute Only*, *Target Space*, *Per-Feature*, and *Total Matrix* scopes.
- **Leakage-Free Tuning:** Self-supervised Optuna TPE tuning of base learners (`rf`, `dt`, `hgb`, `svr`) strictly on the 80% training split under composite MCAR+MAR+MNAR masking.

---

## How Supervised MTR Models Become Imputers

Supervised MTR architectures require complete `(X, Y)` training pairs and cannot process `NaN` entries directly. To adapt all 60+ adaptation and transformation models uniformly, we build [`MTRImputerWrapper`](src/mtr_models/imputation_wrappers/mtr_imputer.py) alongside the dedicated missingness-ordered cascade [`CIMImputer`](src/mtr_models/imputation_wrappers/cim_imputer.py):

<p align="center">
  <img src="assets/mtr_meta_imputation_architecture.png" alt="MTRImputerWrapper and CIMImputer Architecture" width="100%">
</p>

1. **Column-Mean Warm Start:** Missing entries are initialized from training-split column means (or optional KNN warm start), removing `NaN` values without test-set leakage.
2. **Variance-Filtered Correlation Clustering:** Active columns (&sigma;<sub>j</sub> &gt; 10<sup>&minus;8</sup>) are grouped into *K* = 3 correlated target blocks `{B1, B2, B3}` via K-Means on the absolute correlation matrix `|R|`.
3. **Cross-Block Supervised MTR Training:** For each block `Bk`, the remaining columns `X_{-Bk}` predict all attributes of `X_{Bk}` jointly via an independent deep-copied MTR regressor `f_k`.
4. **Hadamard-Masked Iterative Refinement:** Over up to *T* = 5 iterations, clipped `[0, 1]` predictions overwrite **only** missing entries (`M = 0`) while keeping observed entries (`M = 1`) intact, terminating early when `||X_mis^(t) - X_mis^(t-1)||_2 < 1e-4`.

In parallel, [`CIMImputer`](src/mtr_models/imputation_wrappers/cim_imputer.py) sorts incomplete columns in ascending order of missingness and trains an Optuna-tuned sequential cascade that replays cleanly on test data without leakage.

---

## Model Taxonomy & Categorization

All **154 evaluated configurations** (71 MTR/wrapper architectures + 11 baselines and controls) are organized into four macro-paradigms reflecting how each method models inter-attribute dependencies and handles missing data:

- **Baselines & Ablations (11 configs):** Spans univariate baselines (`Constant`, `Mean`), low-rank matrix completion (`SVD`, `SoftImpute`), iterative single-target solvers (`MICE`, `MissForest`), neighbor-based imputation (`KNN`), deep generative models (`DAE`, `GAIN`), and two fair-wrapped controls (`Wrapped KNN`, `Wrapped MICE-Ridge`) evaluated inside the exact *K* = 3 wrapper to separate wrapper overhead from joint MTR gains.
- **Direct & Chained Imputation Wrappers (9 configs + `GLOCAL` aux.):** Methods designed directly for incomplete matrices without an external block wrapper, including missingness-ordered Chained Imputation Models (`CIM` paired with tuned `rf`, `dt`, `hgb`, `svr`), autoreplicative forests (`pARF`, `itARF`, `ditARF`, `ChARF`), and local embedding imputers (`SLEEC`).
- **Algorithm Adaptation MTR (38 configs across 9 families):** Learners that natively predict multiple continuous targets in a single architecture—Instance-Based, Multi-Objective Trees, Rule Ensembles, Meta-Heuristics/Swarm, Probabilistic Graphical, Statistical Shrinkage, Neural Networks, Regularized Multi-Task, and Structured Kernel SVM—converted into imputers via `MTRImputerWrapper`.
- **Problem Transformation MTR (96 configs across 4 families):** Meta-strategies that decompose multi-output regression into coupled single-target, chained, stacked, or subspace subproblems—One-vs-All (`BinaryRelevance`, `BRPlus`; `MRQ` aux.), Sequential & Probabilistic Chains, Ensembles & Stacking, and Label-Space Embeddings (`LIFTMTR`)—paired with Optuna-tuned base learners (`rf`, `dt`, `hgb`, `svr`).

| Macro-Paradigm | Subcategories Included | Configs | Datasets |
| :--- | :--- | :---: | :---: |
| **Baselines & Ablations** | Standard (5), Fair Standard (2), Deep Generative (2), Fair-Wrapped Ablations (2) | 11 | 26 / 21<sup>*</sup> |
| **Direct & Chained Wrappers** | Chained Imputation Models (4), Autoreplicative & Embedded (5; `GLOCAL` aux.) | 9 | 26 |
| **Algorithm Adaptation MTR** | Trees (9), Meta-Heuristics (6), Instance (5), Rules (4), Probabilistic (4), Regularized (4), Neural (3), Statistical (2), SVM (1) | 38 | 26 / 21<sup>*</sup> |
| **Problem Transformation MTR** | Ensembles & Stacking (58), Sequential & Prob. Chains (26), One-vs-All (8; `MRQ` aux.), Local Embeddings (4) | 96 | 24–26 |

<sup>*</sup> Deep generative and GPU/spectral adaptation models (11 configurations) are evaluated on 21 datasets, omitting `atp1d`, `rf1`, `rf2`, `scm1d`, and `scm20d` due to quadratic kernel/Laplacian memory scaling.

<details>
<summary>Full 19-subcategory model catalog and source paths (all 154 configurations)</summary>

| Paradigm | Subcategory | Models | Source Directory | Configs |
| :--- | :--- | :--- | :--- | :---: |
| Baselines | Standard & Fair | `Constant`, `Mean`, `SVD`, `SoftImpute`, `MICE`, `KNN`, `MissForest` | [`src/baselines.py`](src/baselines.py) | 7 |
| Baselines | Deep & Fair-Wrapped | `DAE`, `GAIN`, `Wrapped KNN`, `Wrapped MICE-Ridge` | [`src/baselines.py`](src/baselines.py) | 4 |
| Wrappers | Chained & Embedded | `CIM` (`rf`, `dt`, `hgb`, `svr`), `pARF`, `itARF`, `ditARF`, `ChARF`, `SLEEC` (`GLOCAL` aux.) | [`src/mtr_models/imputation_wrappers/`](src/mtr_models/imputation_wrappers/) | 9 |
| Adaptation | Instance-Based | `BRKNNMTR`, `BRWDkNN`, `IBLRMTR`, `LPKKNNMTR`, `NativeMTRKNN` | [`src/mtr_models/adaptation_based/instance_based/`](src/mtr_models/adaptation_based/instance_based/) | 5 |
| Adaptation | Multi-Objective Trees | `ADTBoostMTR`, `CovAwareMTRT/RF`, `FMTRT`, `LACOVAMTR`, `MLTreeMTR`, `MOBMTR`, `MORFMTR`, `PCTMTR` | [`src/mtr_models/adaptation_based/trees/`](src/mtr_models/adaptation_based/trees/) | 9 |
| Adaptation | Rule Ensembles | `FIREMTR`, `FIREPlusPlusMTR`, `FIREROSMTR`, `PCRMTR` | [`src/mtr_models/adaptation_based/rules/`](src/mtr_models/adaptation_based/rules/) | 4 |
| Adaptation | Meta-Heuristics | `CLACMTR`, `GACCMTR`, `HGMTR`, `MLCACLMTR`, `MLKMPSOMTR`, `MULAMMTR` | [`src/mtr_models/adaptation_based/meta_heuristics/`](src/mtr_models/adaptation_based/meta_heuristics/) | 6 |
| Adaptation | Probabilistic | `CMLMTR`, `PMMMTR`, `TNBCCMTR`, `CRBMMTR` | [`src/mtr_models/adaptation_based/probabilistic/`](src/mtr_models/adaptation_based/probabilistic/) | 4 |
| Adaptation | Statistical | `CWMTR`, `RRRMTR` | [`src/mtr_models/adaptation_based/statistical/`](src/mtr_models/adaptation_based/statistical/) | 2 |
| Adaptation | Neural Networks | `BPMLLRegressor`, `MLPMTRRegressor`, `MLRBFRegressor` | [`src/mtr_models/adaptation_based/neural_networks/`](src/mtr_models/adaptation_based/neural_networks/) | 3 |
| Adaptation | Regularized & Latent | `CMTLMTR`, `FCMTLMTR`, `LSML`, `MCUL` | [`src/mtr_models/adaptation_based/regularized/`](src/mtr_models/adaptation_based/regularized/) | 4 |
| Adaptation | Kernel SVM | `MTRSVR` | [`src/mtr_models/adaptation_based/svm/`](src/mtr_models/adaptation_based/svm/) | 1 |
| Transformation | One-vs-All | `BinaryRelevance`, `BRPlus` &times; 4 (`MRQ` aux.) | [`src/mtr_models/transformation_based/ova/`](src/mtr_models/transformation_based/ova/) | 8 |
| Transformation | Chains | `RC`, `ERC`, `mmERC`, `MhsERC`, `MCRC`, `PFRC` &times; 4; `SVRCC`, `SVRRC` | [`src/mtr_models/transformation_based/chains/`](src/mtr_models/transformation_based/chains/) | 26 |
| Transformation | Ensembles & Stacking | `MTS`, `MTR_WD_Stack`, `DRS`, `DSTARS`, `MOTC`, `MTAS`, `PTS`, `SST`, `TSF`, `EROS`, `RTS`, `RLTC`, `Trellis`, `SCMTR` &times; 4; `ETROS`, `ROTF` | [`src/mtr_models/transformation_based/ensembles/`](src/mtr_models/transformation_based/ensembles/) | 58 |
| Transformation | Local Embeddings | `LIFTMTR` &times; 4 | [`src/mtr_models/transformation_based/local/`](src/mtr_models/transformation_based/local/) | 4 |

</details>

---

## Evaluation Metrics & Scopes

Squared error alone can hide variance collapse, distributional drift, outliers, and correlation distortion. Every model is scored in [`src/evaluation.py`](src/evaluation.py) with **10 complementary metrics**:

| Metric | Symbol | Optimum | What It Measures |
| :--- | :---: | :---: | :--- |
| **Mean Squared Error** | `MSE` | &darr; (0) | Second-order pointwise fidelity; strongly penalizes large residuals |
| **Mean Absolute Error** | `MAE` | &darr; (0) | Linear-scale residual precision; less sensitive to heavy-tailed outliers |
| **Normalized RMSE (Missing)** | `NRMSE`<sub>`mis`</sub> | &darr; (0) | Missing-cell RMSE divided by reference block std; enables cross-dataset comparison |
| **Avg. Relative RMSE** | `aRRMSE` | &darr; (0) | Column-averaged RMSE relative to column-mean prediction; prevents high-variance dominance |
| **Avg. Relative Error** | `aRE` | &darr; (0) | Column-averaged scale-invariant relative deviation across heterogeneous features |
| **Coefficient of Determination** | `R`<sup>`2`</sup> | &uarr; (1) | Share of feature variance recovered (`< 0` indicates worse than mean substitution) |
| **Avg. Correlation Coefficient** | `aCC` | &uarr; (1) | Column-averaged Pearson correlation assessing linear structural alignment |
| **1-Wasserstein Distance** | `W`<sub>`1`</sub> | &darr; (0) | Column-averaged quantile/CDF distance; detects distribution shift and variance shrinkage |
| **Uncorrected Fraction** | `UCF` | &darr; (0) | Fraction of records whose Euclidean error breaches tolerance (&delta;/2 = 0.25) |
| **Correntropy-Induced Loss** | `CIL` | &darr; (0) | Bounded kernel loss `1 - exp(-e^2)` emphasizing inlier consistency under outliers |

Because observed cells dilute error over the full matrix, all 10 metrics are computed across **four evaluation scopes**:

- **Impute Only:** Evaluates strictly on masked missing cells (`M = 0`), isolating pure imputation accuracy.
- **Target Space:** Evaluates the *m* benchmark target columns to measure downstream multi-target predictive utility.
- **Per-Feature:** Computes feature-by-feature metrics to expose localized attribute failures hidden by aggregate means.
- **Total Matrix:** Evaluates the complete reconstructed matrix (observed + imputed) to check whole-matrix statistical consistency.

---

## Benchmark Datasets & Missingness Simulation

All **26 continuous multi-target datasets** are publicly hosted at:
- **Mulan MTR Repository:** https://mulan.sourceforge.net/datasets-mtr.html
- **KU Leuven ITEC Benchmark Collection:** https://itec.kuleuven-kulak.be/pattern-recognition-2021/

### Standardized Preprocessing & Missingness Regimes

In [`src/data_loader.py`](src/data_loader.py), each CSV file (predictors first, *m* targets last) undergoes an **80%/20% train/test split** (`random_state=42`), ordinal encoding of any non-numeric features, removal of zero-variance constant columns (leaving *p* active predictors), and **leakage-free Min-Max `[0, 1]` scaling** fit solely on the training split. Missingness is then injected independently at a **20% masking rate** under three Rubin mechanisms:

- **MCAR (Missing Completely at Random):** Uniform independent masking across all matrix entries.
- **MAR (Missing at Random):** For each feature, entries are masked conditionally when a randomly paired observed feature exceeds its median.
- **MNAR (Missing Not at Random):** Entries are self-masked when the feature's own values exceed its median, creating strong selection bias.

The 26 benchmarks span three scale regimes:
- **Small-Sample (*n* &lt; 350):** `arctic-lake` (*n* = 39), `andro` (*n* = 49), `polymer` (*n* = 61), `slump` (*n* = 103), `edm` (*n* = 154), and `sf1` (*n* = 323) test stability under scarce training data.
- **Medium-Scale Spectral & Socio-Economic (330 &le; *n* &le; 1,200):** `atp1d`/`atp7d` (*p* = 370), `oes97`/`oes10` (*p* = 263–298), `osales` (*p* = 401), `mp5spec`/`mp6spec`, `musicOrigin1`/`2`, `scpf`, `sf2`, `wq`, `enb`, `jura`, `friedman`, and `yacon` test *p* &approx; *n* regimes and collinear spectral bands.
- **Large-Scale Environmental & Supply-Chain (*n* &gt; 8,900):** `rf1` (*n* = 9,125, *p* = 64), `rf2` (*n* = 9,125, *p* = 576), `scm1d` (*n* = 9,803, *p* = 280), and `scm20d` (*n* = 8,966, *p* = 61) stress runtime and memory scaling.

Place downloaded CSVs inside a local `datasets/` directory (`datasets/andro.csv` through `datasets/yacon.csv`).

<details>
<summary>Complete table of all 26 benchmark datasets (n, active p, targets m, m/p ratio, and domain)</summary>

| Dataset | *n* | Active *p* | *m* | *m*/*p* | Scientific Domain |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `andro` | 49 | 30 | 6 | 0.200 | Cyber-Physical & Computer Systems |
| `arctic-lake` | 39 | 3 | 3 | 1.000 | Geological Sedimentology |
| `atp1d` | 337 | 370 (411 raw) | 6 | 0.016 | Transportation Econometrics |
| `atp7d` | 296 | 370 (411 raw) | 6 | 0.016 | Transportation Econometrics |
| `edm` | 154 | 16 | 2 | 0.125 | Industrial Manufacturing Engineering |
| `enb` | 768 | 8 | 2 | 0.250 | Architectural Engineering & Energetics |
| `friedman` | 500 | 22 | 4 | 0.182 | Synthetic Non-Linear Benchmarks |
| `jura` | 359 | 15 | 3 | 0.200 | Environmental Geostatistics & Pedology |
| `mp5spec` | 699 | 82 | 2 | 0.024 | Near-Infrared Chemometrics |
| `mp6spec` | 699 | 82 | 2 | 0.024 | Near-Infrared Chemometrics |
| `musicOrigin1` | 1,059 | 68 | 2 | 0.029 | Acoustic Signal Processing |
| `musicOrigin2` | 1,059 | 116 | 2 | 0.017 | Acoustic Signal Processing |
| `oes10` | 403 | 298 | 16 | 0.054 | Socio-Economics & Labor Statistics |
| `oes97` | 334 | 263 | 16 | 0.061 | Socio-Economics & Labor Statistics |
| `osales` | 639 | 401 | 12 | 0.030 | E-Commerce & Retail Forecasting |
| `polymer` | 61 | 12 | 2 | 0.167 | Chemical Process Engineering |
| `rf1` | 9,125 | 64 | 8 | 0.125 | Environmental Hydrology |
| `rf2` | 9,125 | 576 | 8 | 0.014 | Environmental Hydrology |
| `scm1d` | 9,803 | 280 | 16 | 0.057 | Logistics & Supply Chain Operations |
| `scm20d` | 8,966 | 61 | 16 | 0.262 | Logistics & Supply Chain Operations |
| `scpf` | 1,137 | 23 | 3 | 0.130 | Macro-Economics & Financial Wealth |
| `sf1` | 323 | 26 (28 raw) | 3 | 0.115 | Astrophysics & Space Weather |
| `sf2` | 1,066 | 26 (28 raw) | 3 | 0.115 | Astrophysics & Space Weather |
| `slump` | 103 | 7 | 3 | 0.429 | Civil & Structural Materials Engineering |
| `wq` | 1,060 | 16 | 14 | 0.875 | Aquatic Ecology & Water Chemistry |
| `yacon` | 432 | 16 | 3 | 0.188 | Agronomy & Food Crop Science |

</details>

---

## Main Results & Key Outputs

### 1. Global Top-5 Rankings (26 Benchmarks, Total Matrix Scope)

Ranked by cross-dataset mean ordinal rank across all 10 evaluation metrics:

| Rank | MCAR (Avg Rank / NRMSE<sub>mis</sub>) | MAR (Avg Rank / NRMSE<sub>mis</sub>) | MNAR (Avg Rank / NRMSE<sub>mis</sub>) |
| :---: | :--- | :--- | :--- |
| **1** | **MissForest** (`13.79` / `0.4643`) | **MICE** (`10.28` / `0.4934`) | **MICE** (`10.62` / `0.9186`) |
| **2** | **MICE** (`13.97` / `0.4411`) | **MissForest** (`15.11` / `0.5182`) | **MissForest** (`11.24` / `0.9016`) |
| **3** | **KNN** (`15.88` / `0.4960`) | **KNN** (`15.54` / `0.5572`) | **CIM (hgb)** (`12.83` / `0.9655`) |
| **4** | **CIM (rf)** (`16.45` / `0.5151`) | **CIM (rf)** (`16.95` / `0.5784`) | **CIM (rf)** (`15.43` / `0.9851`) |
| **5** | **itARF** (`18.97` / `0.5137`) | **CIM (hgb)** (`20.00` / `0.5872`) | **KNN** (`17.59` / `0.9583`) |

### 2. Cross-Paradigm Champions Across Mechanisms

Best-performing representative from each major paradigm (**Total Matrix** scope, Global Rank out of 154 and mean NRMSE<sub>mis</sub>):

| Paradigm | Leading Model | MCAR (Rank / NRMSE) | MAR (Rank / NRMSE) | MNAR (Rank / NRMSE) |
| :--- | :--- | :---: | :---: | :---: |
| Standard Baseline | `MICE` | #2 / `0.4411` | **#1** / `0.4934` | **#1** / `0.9186` |
| Fair Baseline | `MissForest` | **#1** / `0.4643` | #2 / `0.5182` | #2 / `0.9016` |
| Chained Wrapper | `CIM (hgb)` | #6 / `0.5243` | #5 / `0.5872` | **#3** / `0.9655` |
| Autoreplicative Wrapper | `itARF` | #5 / `0.5137` | #6 / `0.6086` | #7 / `1.0351` |
| Transformation Ensemble | `DSTARSMTR (rf)` | #7 / `0.6014` | #15 / `0.7648` | #9 / `1.1481` |
| Deep Generative | `DAE`<sup>*</sup> | #19 / `0.5961` | #9 / `0.6490` | #15 / `1.1462` |
| Adaptation (Instance) | `IBLRMTR` | #17 / `0.5822` | #10 / `0.7180` | #29 / `1.1349` |
| Adaptation (Rules) | `FIREPlusPlusMTR` | #25 / `0.6234` | #28 / `0.7430` | #24 / `1.1484` |
| Fair-Wrapped Control | `Wrapped KNN` | #59 / `0.6426` | #81 / `0.7959` | #97 / `1.2098` |

### 3. Selected Visual Outputs

**Multi-Metric Global Champion Profiles (26 Datasets, 10 Metrics + Log-Speed):**

<p align="center">
  <img src="plots_aggregated/fig_global_radar_champions.jpg" alt="Global 11-Axis Radar Profiles Across MCAR, MAR, and MNAR" width="98%">
</p>

**Speed–Accuracy Pareto Frontier (26-Dataset Mean vs. High-Dimensional `scm1d`):**

<p align="center">
  <img src="plots_aggregated/fig_global_pareto_frontier.jpg" alt="Global and High-Dimensional Speed-Accuracy Pareto Frontier" width="98%">
</p>

**Key Takeaways:**
- Classical iterative solvers (`MICE`, `MissForest`) and `KNN` lead overall on low- and moderate-dimensional datasets, while `CIMImputer` stays in the global top five and climbs to **Rank 3 under MNAR** (`CIM (hgb)`).
- On the speed–accuracy frontier, `SLEEC` anchors the sub-second regime (`< 1s`), `IBLRMTR` and `CIM (hgb)` occupy the middle trade-off zone, and `MICE` / `MissForest` anchor peak accuracy.
- Inside the controlled *K* = 3 wrapper ablation, joint MTR lowers mean MSE by **26.6%–37.8%** over `Wrapped KNN` (**43.5%–53.9%** when including specialized wrappers and deep models).

### 4. Complete Figure Gallery

Click any section below to inspect the full set of benchmark plots included in this repository (`plots_aggregated/` and `Q1_Advanced_Global_Plots/`):

<details>
<summary><strong>Global Stability, Controlled Ablation & Cross-Mechanism Degradation (3 figures)</strong></summary>

<p align="center">
  <img src="plots_aggregated/fig_global_best_stability_mcar.jpg" alt="Global Top-15 and 18 Subcategory Champions Stability under MCAR" width="96%"><br>
  <em>Top-15 global models and all 18 subcategory champions across 26 benchmarks under MCAR.</em>
</p>

<p align="center">
  <img src="plots_aggregated/fig_ablation_gains.jpg" alt="Controlled Fair-Wrapped Ablation Gains" width="96%"><br>
  <em>Controlled fair-wrapped ablation error and relative reductions over Wrapped KNN across MCAR, MAR, and MNAR.</em>
</p>

<p align="center">
  <img src="Q1_Advanced_Global_Plots/Global_Mechanism_Degradation_Slope.jpg" alt="Cross-Mechanism Degradation Slope" width="88%"><br>
  <em>Peer-relative normalized NRMSE slope across increasing missingness difficulty (MCAR &rarr; MAR &rarr; MNAR).</em>
</p>

</details>

<details>
<summary><strong>High-Dimensional Case Study: scm1d (n = 9,803, p = 280) (3 figures)</strong></summary>

<p align="center">
  <img src="plots_aggregated/fig_scm1d_top_champions_mechanisms.jpg" alt="scm1d Top Champions Across MCAR, MAR, and MNAR" width="98%"><br>
  <em>Cross-paradigm Top champions on scm1d across MCAR, MAR, and MNAR.</em>
</p>

<p align="center">
  <img src="plots_aggregated/fig_scm1d_multimetric_bars_mechanisms.jpg" alt="scm1d 11-Metric Grouped Comparison Bars" width="98%"><br>
  <em>Six cross-paradigm leaders on scm1d across all 10 metrics plus global log-scale speed (Total Matrix scope).</em>
</p>

<p align="center">
  <img src="plots_aggregated/fig_scm1d_best_radar_mechanisms.jpg" alt="scm1d 11-Axis Multi-Metric Radar Profiles" width="98%"><br>
  <em>Eleven-axis radar profiles for the six cross-paradigm leaders on scm1d (Total Matrix scope).</em>
</p>

</details>

<details>
<summary><strong>Raincloud Stability Distributions: MCAR, MAR & MNAR (3 figures)</strong></summary>

<p align="center">
  <img src="Q1_Advanced_Global_Plots/MCAR/1_Raincloud_Stability_MCAR.jpg" alt="Raincloud Stability MCAR" width="94%"><br>
  <em>MCAR Raincloud stability across 26 datasets.</em>
</p>

<p align="center">
  <img src="Q1_Advanced_Global_Plots/MAR/1_Raincloud_Stability_MAR.jpg" alt="Raincloud Stability MAR" width="94%"><br>
  <em>MAR Raincloud stability across 26 datasets.</em>
</p>

<p align="center">
  <img src="Q1_Advanced_Global_Plots/MNAR/1_Raincloud_Stability_MNAR.jpg" alt="Raincloud Stability MNAR" width="94%"><br>
  <em>MNAR Raincloud stability across 26 datasets.</em>
</p>

</details>

<details>
<summary><strong>Hierarchically Clustered Ordinal Rank Heatmaps: MCAR, MAR & MNAR (3 figures)</strong></summary>

<p align="center">
  <img src="Q1_Advanced_Global_Plots/MCAR/2_Clustered_Rank_Heatmap_MCAR.jpg" alt="Clustered Rank Heatmap MCAR" width="94%"><br>
  <em>MCAR dataset-specific ordinal rank heatmap (Rank 1 = best).</em>
</p>

<p align="center">
  <img src="Q1_Advanced_Global_Plots/MAR/2_Clustered_Rank_Heatmap_MAR.jpg" alt="Clustered Rank Heatmap MAR" width="94%"><br>
  <em>MAR dataset-specific ordinal rank heatmap (Rank 1 = best).</em>
</p>

<p align="center">
  <img src="Q1_Advanced_Global_Plots/MNAR/2_Clustered_Rank_Heatmap_MNAR.jpg" alt="Clustered Rank Heatmap MNAR" width="94%"><br>
  <em>MNAR dataset-specific ordinal rank heatmap (Rank 1 = best).</em>
</p>

</details>

<details>
<summary><strong>Friedman–Nemenyi Critical Difference Diagrams: MCAR, MAR & MNAR (6 figures)</strong></summary>

| Mechanism | &alpha; = 0.05 | &alpha; = 0.10 |
| :---: | :---: | :---: |
| **MCAR** | <img src="Q1_Advanced_Global_Plots/MCAR/3_Nemenyi_CD_Alpha_005_MCAR.jpg" alt="Nemenyi CD MCAR 0.05" width="100%"> | <img src="Q1_Advanced_Global_Plots/MCAR/3_Nemenyi_CD_Alpha_01_MCAR.jpg" alt="Nemenyi CD MCAR 0.10" width="100%"> |
| **MAR** | <img src="Q1_Advanced_Global_Plots/MAR/3_Nemenyi_CD_Alpha_005_MAR.jpg" alt="Nemenyi CD MAR 0.05" width="100%"> | <img src="Q1_Advanced_Global_Plots/MAR/3_Nemenyi_CD_Alpha_01_MAR.jpg" alt="Nemenyi CD MAR 0.10" width="100%"> |
| **MNAR** | <img src="Q1_Advanced_Global_Plots/MNAR/3_Nemenyi_CD_Alpha_005_MNAR.jpg" alt="Nemenyi CD MNAR 0.05" width="100%"> | <img src="Q1_Advanced_Global_Plots/MNAR/3_Nemenyi_CD_Alpha_01_MNAR.jpg" alt="Nemenyi CD MNAR 0.10" width="100%"> |

</details>

<details>
<summary><strong>Computational Scalability Trends: MCAR, MAR & MNAR (3 figures)</strong></summary>

<p align="center">
  <img src="Q1_Advanced_Global_Plots/MCAR/4_Scalability_Trends_MCAR.jpg" alt="Scalability Trends MCAR" width="94%"><br>
  <em>MCAR log-scale execution time across datasets ordered by size and dimensionality.</em>
</p>

<p align="center">
  <img src="Q1_Advanced_Global_Plots/MAR/4_Scalability_Trends_MAR.jpg" alt="Scalability Trends MAR" width="94%"><br>
  <em>MAR log-scale execution time across datasets ordered by size and dimensionality.</em>
</p>

<p align="center">
  <img src="Q1_Advanced_Global_Plots/MNAR/4_Scalability_Trends_MNAR.jpg" alt="Scalability Trends MNAR" width="94%"><br>
  <em>MNAR log-scale execution time across datasets ordered by size and dimensionality.</em>
</p>

</details>

---

## Repository Structure

```text
MTR_Imputation_Project/
├── main.py
├── requirements.txt
├── LICENSE
├── assets/
│   └── mtr_meta_imputation_architecture.png
├── src/
│   ├── data_loader.py
│   ├── baselines.py
│   ├── evaluation.py
│   ├── tune_all_datasets_optuna.py
│   └── mtr_models/
│       ├── imputation_wrappers/
│       │   ├── mtr_imputer.py
│       │   ├── cim_imputer.py
│       │   ├── arf_imputers.py
│       │   ├── sleec_imputer.py
│       │   ├── lsml_imputer.py
│       │   ├── mcul_imputer.py
│       │   └── glocal_imputer.py
│       ├── adaptation_based/
│       │   ├── trees/
│       │   ├── instance_based/
│       │   ├── rules/
│       │   ├── meta_heuristics/
│       │   ├── probabilistic/
│       │   ├── statistical/
│       │   ├── neural_networks/
│       │   ├── regularized/
│       │   └── svm/
│       └── transformation_based/
│           ├── ova/
│           ├── chains/
│           ├── ensembles/
│           └── local/
├── hyperparameters/
├── Cross_Dataset_Rankings/
├── Ablation_Study_Results/
├── plots_aggregated/
└── Q1_Advanced_Global_Plots/
```

| Path | Description |
| :--- | :--- |
| [`main.py`](main.py) | End-to-end benchmark runner across datasets, mechanisms, and models |
| [`src/data_loader.py`](src/data_loader.py) | CSV loading, zero-variance filtering, scaling, and MCAR/MAR/MNAR simulation |
| [`src/baselines.py`](src/baselines.py) | Standard and deep generative baselines (`MICE`, `MissForest`, `KNN`, `SVD`, `SoftImpute`, `DAE`, `GAIN`) |
| [`src/evaluation.py`](src/evaluation.py) | 10-metric evaluation suite for `Total`, `Impute_Only`, `Per_Feature`, and `Target` scopes |
| [`src/tune_all_datasets_optuna.py`](src/tune_all_datasets_optuna.py) | Self-supervised Optuna TPE optimization of base learners (`rf`, `dt`, `hgb`, `svr`) |
| [`src/mtr_models/imputation_wrappers/mtr_imputer.py`](src/mtr_models/imputation_wrappers/mtr_imputer.py) | Four-stage `MTRImputerWrapper` converting any supervised MTR model into an imputer |
| [`src/mtr_models/imputation_wrappers/cim_imputer.py`](src/mtr_models/imputation_wrappers/cim_imputer.py) | Missingness-ordered Chained Imputation Model (`CIMImputer`) |
| [`hyperparameters/`](hyperparameters/) | Pre-tuned Optuna JSON files for all 26 datasets plus `best_hyperparameters_all_26_datasets.csv` |
| [`Cross_Dataset_Rankings/`](Cross_Dataset_Rankings/) | Aggregated 26-dataset ranking workbooks across MCAR, MAR, MNAR (9 `.xlsx` files) |
| [`Ablation_Study_Results/`](Ablation_Study_Results/) | Fair-wrapped ablation comparisons across 3 scopes (3 `.xlsx` files) |
| [`plots_aggregated/`](plots_aggregated/) | Consolidated paper figures (stability, Pareto front, multi-metric bars, 11-axis radars) |
| [`Q1_Advanced_Global_Plots/`](Q1_Advanced_Global_Plots/) | Raincloud distributions, clustered rank heatmaps, Nemenyi CD diagrams, scalability curves |

---

## Full Experimental Outputs (Releases)

Full raw outputs and per-dataset ranking archives are hosted under **[Release v1.0](https://github.com/anisika/MTR_Imputation_Project/releases/tag/v1.0)** to keep the Git repository lightweight:

- **`results_26datasets.zip`** (`147.08 MB`, 130 files): Raw per-dataset CSV tables across all four scopes (`IMPUTE_ONLY`, `TARGET`, `PER_FEATURE`, `TOTAL`) and combined 4-way Excel workbooks under `results/<dataset>_results/`.
- **`Rankings_26datasets.zip`** (`188.55 MB`, 7,218 files): Per-dataset global and subcategory ranking CSVs and Top-N bar charts across `MCAR`, `MAR`, and `MNAR` for `Impute_Only`, `Target`, and `Total` under `Rankings/<dataset>/<mechanism>/<scope>/`.

Extract either archive in the repository root to restore the local `results/` and `Rankings/` directories.

---

## Setup & Usage

Requires Python 3.10+. On Windows PowerShell, activate the environment via `.venv\Scripts\Activate.ps1`.

```bash
git clone https://github.com/anisika/MTR_Imputation_Project.git
cd MTR_Imputation_Project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Pre-tuned hyperparameters are included in [`hyperparameters/`](hyperparameters/). To re-run Optuna tuning or execute the benchmark suite:

```bash
python -m src.tune_all_datasets_optuna
python main.py
```

Wrapping any supervised MTR model with `MTRImputerWrapper` or running `CIMImputer` directly:

```python
from sklearn.ensemble import RandomForestRegressor
from src.data_loader import prepare_pipeline_data
from src.evaluation import evaluate_imputation_total, evaluate_imputation_only
from src.mtr_models.imputation_wrappers.cim_imputer import CIMImputer
from src.mtr_models.imputation_wrappers.mtr_imputer import MTRImputerWrapper
from src.mtr_models.transformation_based.ensembles.dstars_mtr import DSTARSMTR

X_tr_miss, X_te_miss, X_tr_full, X_te_full, _, _ = prepare_pipeline_data(
    "datasets/andro.csv", num_targets=6, missing_rate=0.2, missing_mechanism="MCAR"
)

rf = RandomForestRegressor(random_state=42, n_jobs=-1)

mtr = MTRImputerWrapper(DSTARSMTR(base_estimator=rf), n_blocks=3, max_iter=5)
X_imp_mtr = mtr.fit(X_tr_miss.values).transform(X_te_miss.values)
print(evaluate_imputation_only(X_te_full, X_imp_mtr, X_te_miss))

cim = CIMImputer(base_estimator=rf)
X_imp_cim = cim.fit(X_tr_miss.values).transform(X_te_miss.values)
print(evaluate_imputation_total(X_te_full, X_imp_cim, X_te_miss))
```

---

## Citation

```bibtex
@article{kazerooni2026mtr_imputation,
  author  = {Kazerooni, Anis and Namazifar, Ali and Taheri, Mohammad},
  title   = {A Study on Multi-Target Regression for Missing Value Imputation:
             Survey, Taxonomy, Meta-Imputation Framework, and Benchmark},
  year    = {2026},
  note    = {Under review}
}
```

## License

Released under the [MIT License](LICENSE).
