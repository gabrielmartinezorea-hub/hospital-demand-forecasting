# Adaptive Machine Learning Forecasting for Heterogeneous Pharmaceutical Demand in Hospital Pharmacy

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25240947.svg)](https://doi.org/10.5281/zenodo.25240947)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11.15](https://img.shields.io/badge/Python-3.11.15-3776AB.svg)](https://www.python.org/)
[![Deterministic](https://img.shields.io/badge/Reproducibility-random__state%3D42-success.svg)](#4-installation--step-by-step-reproduction)

Official open-source codebase and reproducibility pipeline for the research article:

> **Martínez Orea G, Merino Sanjuan V, Ruiz Picazo A, González Álvarez MI, González Álvarez M.** *Adaptive machine learning forecasting for heterogeneous pharmaceutical demand in hospital pharmacy* (*Predicción adaptativa mediante aprendizaje automático para la demanda heterogénea de medicamentos en farmacia hospitalaria*).

---

## 1. Overview & Methodological Architecture

Hospital pharmacy services manage thousands of pharmaceutical stock-keeping units (SKUs) spanning continuous high-volume therapies, volatile inpatient medications, intermittent specialty biologics, and dormant references. Conventional enterprise resource planning (ERP) systems rely on uncalibrated simple moving averages (SMA-4 to SMA-26 weeks), which underperform on non-stationary, erratic, and intermittent series.

This repository implements an end-to-end **Adaptive Specialized Forecasting Suite (`Suite_Especializada`)** validated strictly out-of-time across a full secondary-care public hospital catalog (**4,115 active SKUs; 213,980 weekly one-step-ahead predictions in calendar year 2025**):

1. **Three-Dimensional Stochastic, Economic, and Clinical Stratification**:
   - **Syntetos–Boylan Demand Regimes** calibrated exclusively on 2022–2024 training data ($\text{ADI}^* = 1.32$, $(CV^2)^* = 0.49$; edge case $k_i = 1 \Rightarrow CV_i^2 = 0$, assigned to `Intermittent`): `Smooth` ($N=282$), `Erratic` ($N=105$), `Intermittent` ($N=1,144$), `Lumpy` ($N=614$), and `Zero_Demand` ($N=1,970$).
   - **Economic Pareto ABC Zones** (80% / 15% / 5% cumulative spend cutoffs on 2022–2024): Zone A ($N=134$), Zone B ($N=247$), Zone C ($N=3,734$).
   - **Mutually Exclusive Clinical Hierarchy**: Oncology–Hematology (ATC group `L`, $N=716$) > High-Impact Outpatient Pharmacy / UFPE ($N=289$) > General Hospital Warehouse ($N=3,110$).

2. **Causal Feature Engineering (`FEATURE_COLUMNS`, 32 strictly causal features)**:
   - 12 contiguous weekly autoregressive lags ($y_{i,t-1}, \dots, y_{i,t-12}$),
   - 8 shifted rolling dispersion/level statistics (4/8/12-week rolling means and standard deviations, 8-week Median Absolute Deviation $\text{MAD}_{i,t}$, and dynamic volatility ratio $R_{\text{vol},i,t}$),
   - 12 calendar and Fourier seasonality indicators (month, quarter, week of year, year, sin/cos harmonics, summer and December flags).

3. **Quadrant-Specialized Forecasting Suite (`Suite_Especializada`)**:
   - **`Smooth` (`SmoothSpecialistModel`)**: Scale-normalized Huber-loss ($\delta = 1.35$) LightGBM regressor ($K=100$ trees, `learning_rate=0.03`, `num_leaves=15`) blended with `LightGBM_Global` for very high-volume SKUs.
   - **`Erratic` (`ErraticSpecialistModel`)**: Rolling XGBoost regressor incorporating $\text{MAD}_{i,t}$ and $R_{\text{vol},i,t}$ with frozen 2022–2024 weights and causal week-by-week feature updates during 2025.
   - **`Intermittent` (`TSBModel`)**: Teunter–Syntetos–Babai estimator ($\alpha = 0.10$, $\beta = 0.25$) over a causal 26-week rolling memory window.
   - **`Lumpy` (`LumpySpecialistModel`)**: Two-stage Hurdle architecture combining a LightGBM occurrence classifier ($P(y_{i,t} > 0)$) and an XGBoost pseudo-Huber conditional magnitude regressor ($E[y_{i,t} \mid y_{i,t} > 0]$).
   - **`Zero_Demand`**: Strict one-step causal reactivation rule predicting $0.0$ while dormant and transitioning to `TSB` strictly at $t^* + 1$ after the first positive dispensing week $t^*$.

4. **Strict Anti-Data-Leakage Protocol**:
   - **Training & 3-Fold Expanding-Window CV**: `2022-01-01` to `2024-12-31` ($T_{\text{train}} = 157$ contiguous 7-day blocks anchored at January 1; `semana_idx` $\in [0, 156]$, weeks `0–11` warm-up).
   - **Blind Out-of-Time Test**: `2025-01-01` to `2025-12-31` ($T_{\text{test}} = 52$ contiguous blocks; `semana_idx` $\in [157, 208]$). All model weights and quadrant assignments remain frozen throughout 2025 with zero intra-year retraining.
   - **Retrospective Mass-Balance Audit**: Backwards stock reconstruction ($S_{i,t-1} = S_{i,t} - I_{i,t} + O_{i,t} - A_{i,t}$) is used strictly for transaction-integrity auditing; neither $S_{i,t}$ nor any 2026 records enter demand features, segmentation, targets, or metrics.

---

## 2. Repository Structure

```text
├── src/
│   ├── data/
│   │   ├── catalog.py                # Master catalog ingestion & dosage-unit conversion
│   │   ├── transactions.py           # Historical movement & purchase normalizer
│   │   └── stock_reconstruction.py   # Retrospective daily mass-balance audit engine
│   ├── segmentation/
│   │   ├── syntetos_boylan.py        # ADI, CV² (with k=1 handling), Syntetos–Boylan quadrants
│   │   ├── pareto_clinical.py        # Pareto ABC (80/15/5%) & 3-level MECE clinical hierarchy
│   │   └── matrix_reporting.py       # 3D contingency matrix & Lorenz/SB diagnostic plots
│   ├── models/
│   │   ├── base.py                   # Abstract base demand model interface
│   │   ├── features.py               # Piecewise weekly index & 32 causal features
│   │   ├── baseline.py               # Causal ERP baselines (SMA-4, SMA-8, SMA-12, SMA-26)
│   │   ├── boosting.py               # LightGBM Global, SmoothSpecialistModel, RollingXGBoost, ErraticSpecialistModel
│   │   ├── intermittent.py           # Croston, SBA, and TSB estimators
│   │   ├── hurdle.py                 # TwoStageHurdleModel & LumpySpecialistModel
│   │   ├── cross_validation.py       # 3-fold expanding-window CV & final training (2022–2024)
│   │   ├── evaluation.py             # Rolling one-step 2025 inference, quantiles & benchmark tables
│   │   ├── metrics.py                # WAPE, MAE, RMSE, Pinball loss, and WAPE_EUR
│   │   ├── sensitivity.py            # 56-point (8x7) ADI/CV² grid & K-Means/GMM diagnostics
│   │   └── statistical_tests.py      # One-sided HLN Diebold–Mariano & Wilcoxon (theta=0.05) tests
│   ├── evaluation/
│   │   └── economic_impact.py        # Cost-weighted WAPE_EUR, gross financial mismatch & Fig. 3
│   ├── reports/
│   │   └── quality_report.py         # Data integrity & mass-balance quality audit generator
│   ├── utils/
│   │   ├── tsv_loader.py             # Robust ERP TSV parser
│   │   └── xml_excel.py              # SpreadsheetML 2003 XML parser
│   └── visualization/
│       └── figures_paper1.py         # Publication figures (300 DPI): Figs. 1, 2, 4, 5, S3
├── scripts/
│   ├── reproduce_paper1.py               # Master end-to-end reproduction orchestrator
│   ├── verify_temporal_partitions.py     # Chronological isolation & anti-leakage verification
│   ├── run_test_evaluation_2025.py       # 2025 benchmark, sensitivity sweep, hypothesis tests & figs
│   ├── run_economic_impact.py            # WAPE_EUR valuation, Top-5 SKUs & Fig. 3
│   ├── auditoria_economica_challenger.py # Independent row-level economic reconciliation check
│   ├── build_cdss_architecture_figure.py # Supplementary Fig. S1 generator (300 DPI)
│   ├── build_fig2_composite.py           # Supplementary Fig. S2 composite generator (300 DPI)
│   ├── gen_all_manuscript_tables.py      # LaTeX/Markdown table formatter from canonical CSVs
│   └── summarize_cv.py                   # 3-fold cross-validation summary reporter
├── tests/
│   ├── conftest.py                       # Portable pytest configuration
│   └── test_pipeline_synthetic.py        # Self-contained synthetic end-to-end verification suite
├── requirements.txt                      # Exact pinned dependencies (Python 3.11.15)
├── LICENSE                               # MIT License
├── CITATION.cff                          # Machine-readable citation metadata
└── .zenodo.json                          # Zenodo archival metadata
```

---

## 3. Mapping Between Scripts and Manuscript Tables & Figures

| Manuscript Item | Description | Primary Script / Entrypoint | Underlying Module(s) | Generated Output File(s) |
| :--- | :--- | :--- | :--- | :--- |
| **Table 1** | Global 2025 benchmark (WAPE, MAE, RMSE, Pinball $\tau \in \{0.10, 0.50, 0.90\}$) | `scripts/run_test_evaluation_2025.py` | `src/models/evaluation.py`, `src/models/metrics.py` | `outputs/tables/benchmark_test_2025_global.csv` |
| **Table 2** | Stratified 2025 performance (Demand Quadrants, Pareto ABC, Clinical Areas) | `scripts/run_test_evaluation_2025.py` | `src/models/evaluation.py` | `outputs/tables/benchmark_test_2025_estratificado.csv` |
| **Table 3** | Top 5 high-impact drugs in gross financial mismatch reduction | `scripts/run_economic_impact.py` | `src/evaluation/economic_impact.py` | `outputs/tables/top_skus_ahorro_economico_2025.csv` |
| **Table 4** | Paired one-sided Wilcoxon & HLN Diebold–Mariano tests (Panels A & B) | `scripts/run_test_evaluation_2025.py` | `src/models/statistical_tests.py` | `outputs/tables/tests_estadisticos_significacion.csv` |
| **Figure 1** | Global & quadrant WAPE benchmark bar chart (broken y-axis) | `scripts/run_test_evaluation_2025.py` | `src/visualization/figures_paper1.py` | `outputs/figures/fig_paper1_wape_benchmark.png` |
| **Figure 2** | 3D stratification heatmap (35 active cells, Suite vs. SMA-26, DM-HLN) | `scripts/run_test_evaluation_2025.py` | `src/visualization/figures_paper1.py` | `outputs/figures/fig_paper1_matriz_3d_heatmap.png` |
| **Figure 3** | Translational economic impact ($\Delta\text{EUR}$ and $\text{WAPE}_{\text{EUR}}$) | `scripts/run_economic_impact.py` | `src/evaluation/economic_impact.py` | `outputs/figures/fig_paper1_impacto_economico.png` |
| **Figure 4** | 56-point Syntetos–Boylan threshold sensitivity contour surface | `scripts/run_test_evaluation_2025.py` | `src/models/sensitivity.py`, `src/visualization/figures_paper1.py` | `outputs/figures/fig_paper1_sensibilidad_syntetos_boylan.png` |
| **Figure 5** | Probabilistic fan charts ($\tau_{0.10}$–$\tau_{0.90}$) for 4 representative drugs | `scripts/run_test_evaluation_2025.py` | `src/visualization/figures_paper1.py` | `outputs/figures/fig_paper1_fan_chart_quantiles.png` |
| **Figure S1** | End-to-end CDSS functional architecture diagram | `scripts/build_cdss_architecture_figure.py` | — | `outputs/figures/fig_paper1_cdss_architecture.png` |
| **Figure S2** | Empirical Syntetos–Boylan plane (ADI vs. $CV^2$) & Pareto Lorenz curve | `scripts/build_fig2_composite.py` | `src/segmentation/matrix_reporting.py` | `outputs/figures/fig_paper1_syntetos_pareto_composite.png` |
| **Figure S3** | 3D stratification heatmap for ERP SMA-26 baseline | `scripts/run_test_evaluation_2025.py` | `src/visualization/figures_paper1.py` | `outputs/figures/fig_paper1_matriz_3d_heatmap_erp_sma26.png` |
| **Table S1** | Training cohort descriptive profile by Syntetos–Boylan quadrant | `python -m src.segmentation.matrix_reporting` | `src/segmentation/matrix_reporting.py` | `outputs/tables/tabla_resumen_segmentacion.csv` |
| **Table S2** | Full 38-cell 3D matrix (all ERP baselines vs. Suite) | `scripts/run_test_evaluation_2025.py` | `src/visualization/figures_paper1.py` | `outputs/tables/matriz_cruzada_3d_test_2025.csv` |
| **Table S3** | Complete 56-coordinate ADI $\times$ $CV^2$ sensitivity grid | `scripts/run_test_evaluation_2025.py` | `src/models/sensitivity.py` | `outputs/tables/analisis_sensibilidad_umbrales.csv` |
| **Table S4** | Unsupervised clustering diagnostics (K-Means Silhouette/ARI/NMI & GMM BIC) | `scripts/run_test_evaluation_2025.py` | `src/models/sensitivity.py` | `outputs/tables/clustering_no_supervisado_diagnostico.csv` |
| **Table S5** | Additional hypothesis tests vs. SMA-8, SMA-12, LightGBM Global, Croston Global | `scripts/run_test_evaluation_2025.py` | `src/models/statistical_tests.py` | `outputs/tables/tests_estadisticos_significacion.csv` |

---

## 4. Installation & Step-by-Step Reproduction

### Step 1: Create a Python 3.11 environment and install exact dependencies

```bash
python -m venv .venv

# Linux / macOS:
source .venv/bin/activate

# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2: Verify installation immediately using the synthetic test suite (no hospital data required)

Because raw institutional pharmacy records contain commercially sensitive procurement prices and are not redistributed publicly, this repository includes a self-contained synthetic test suite verifying every algorithmic component (Syntetos–Boylan segmentation, causal feature engineering, all quadrant models, quantile calculation, mass-balance conservation, WAPE/Pinball metrics, and Wilcoxon/DM-HLN hypothesis tests):

```bash
pytest tests/ -v
```

### Step 3: Run the full pipeline on institutional or authorized anonymized data

Place the processed Parquet inputs under `data/processed/`:
- `data/processed/catalogo_segmentado.parquet` (required columns read by `src/models/features.py`, `src/models/evaluation.py`, and `src/evaluation/economic_impact.py`: `articulo_raw` [or `articulo`], `codigo_nacional_6`, `descripcion`, `atc_codigo`, `cuadrante_demanda`, `pareto_abc`, `categoria_clinica`, `coste_medio_unitario`, `stock_minimo_erp`, `stock_maximo_erp`, `dias_seguridad`, `dias_abastecimiento`, `adi`, `cv2`, `es_demanda_unica`)
- `data/processed/transacciones_normalizadas.parquet` (required columns: `articulo_raw` [or `articulo`], `fecha`, `categoria_canonica`, `cantidad_principal`)

Then execute the deterministic end-to-end pipeline (`random_state=42`):

```bash
# 1. Verify chronological boundaries and anti-leakage guarantees
python scripts/verify_temporal_partitions.py

# 2. Run 3-fold expanding-window CV and train frozen 2022–2024 models
python -m src.models.cross_validation

# 3. Evaluate 2025 out-of-time test set, 56-point sensitivity grid, Wilcoxon/DM-HLN tests, and Figs. 1, 2, 4, 5, S3
python scripts/run_test_evaluation_2025.py

# 4. Run cost-weighted WAPE_EUR economic valuation, Top-5 SKUs, and Fig. 3
python scripts/run_economic_impact.py

# 5. Generate supplementary architecture and segmentation composite figures (Figs. S1 & S2)
python scripts/build_cdss_architecture_figure.py
python scripts/build_fig2_composite.py

# 6. Run independent numerical reconciliation audit
python scripts/auditoria_economica_challenger.py
```

Or run the entire workflow with a single command:

```bash
python scripts/reproduce_paper1.py
```

If pre-trained model checkpoints are already present in `outputs/models/`, pass `--fast-eval` to skip Stage 2.

---

## 5. Summary of Key Out-of-Time Results (2025, $N = 4,115$ SKUs, 213,980 Observations)

- **Global Physical Forecasting Accuracy**:
  - `Suite_Especializada`: **WAPE = 49.59%**, MAE = 8.35 units, RMSE = 49.09 units (P90 empirical coverage = 96.51%).
  - ERP baselines: **SMA-4 = 53.35%** ($-3.76$ pp), **SMA-8 = 52.05%** ($-2.46$ pp), **SMA-12 = 51.73%** ($-2.14$ pp), **SMA-26 = 52.66%** ($-3.07$ pp).
  - Unsegmented global baselines: **LightGBM Global = 57.67%**, **Croston Global = 74.80%**.
- **Highest-Volatility Regimes**:
  - `Erratic` ($N = 105$): **64.65%** vs. 75.29% SMA-4 ($-10.64$ pp) and 72.47% SMA-26 ($-7.83$ pp).
  - `Lumpy` ($N = 614$): **79.71%** vs. 91.06% SMA-26 ($-11.35$ pp) and 85.91% SMA-4 ($-6.20$ pp).
- **Cost-Weighted Valuation ($\text{WAPE}_{\text{EUR}}$, Annual Spend = €46,703,440.73)**:
  - Global gross financial mismatch reduction: **€2,346,055.93** vs. SMA-4 ($\text{WAPE}_{\text{EUR}}$: 65.79% vs. 70.81%) and **€1,008,817.49** vs. SMA-26 (67.95%).
  - Pareto Zone A ($N = 134$, €32.30M spend): **€1,690,213.88** vs. SMA-4 and **€761,024.80** vs. SMA-26.
- **Sensitivity & Inference**:
  - Across the 56-coordinate ADI $\times$ $CV^2$ grid, global WAPE spans only **0.35 pp** (49.42%–49.77%), confirming a continuous stochastic demand landscape ($\text{ARI} = 0.1741$).
  - Paired one-sided HLN Diebold–Mariano tests confirm statistically significant error reductions in **12/12 strata** against both SMA-26 and SMA-4 under Holm–Bonferroni FWER control ($\le 0.01$).

---

## 6. Data Governance & Privacy

This repository contains **source code and synthetic verification tests only**. Raw hospital dispensing transactions, procurement invoices, and unit-price tables are excluded to protect institutional and commercial confidentiality. All underlying analyses processed exclusively aggregated logistics records at the pharmaceutical SKU level without patient-identifiable data, clinical intervention, or access to electronic health records, qualifying for ethics committee exemption under Spanish Biomedical Research Law 14/2007 and GDPR (EU) 2016/679. An anonymized dataset supporting reproduction of the published metrics is available from the corresponding author upon reasonable academic request.

---

## 7. Citation & License

Released under the [MIT License](LICENSE). If you use this codebase in academic or clinical operations research, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).
