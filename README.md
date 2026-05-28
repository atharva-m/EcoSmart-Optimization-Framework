# A Risk-Aware, Carbon-Constrained Optimization Framework for Sustainable E-Commerce Logistics

This capstone project builds an end-to-end data science pipeline for Brazilian e-commerce logistics using the Olist marketplace dataset, INMET weather observations, OSRM road-distance artifacts, and DEFRA freight-emissions factors.

The project evaluates a hybrid delivery policy framework:

- **Standard**: baseline delivery behavior observed in the Olist data.
- **Economy**: batched corridor consolidation that adds controlled dwell time to reduce cost and CO2.
- **Express**: priority dispatch and faster transit that reduces delivery-risk exposure at a cost premium.

The final optimizer assigns one policy to each delivered order to minimize transportation cost while satisfying aggregate service-risk tolerance and carbon-reduction constraints. At the report's reference operating point, the framework achieves a **15.5% CO2 reduction** and **2.2% cost reduction**, a strict Pareto improvement.

## Project Workflow

The submitted report and presentation describe a seven-stage core pipeline. This repository also includes an EDA notebook and an optional interactive-visualization script:

| Step | File | Purpose | Main output |
| --- | --- | --- | --- |
| EDA | `src/EDA.ipynb` | Unified exploratory analysis, data-quality audit, super-merge validation, logistics insights, and policy-architecture investigation. | `data/processed/final_dataset.csv` or equivalent merged dataset |
| 01 | `src/01_feature_engineering.py` | Cleans the merged Olist dataset and creates delivery, SLA, corridor, product, and temporal features. | `data/processed/features_engineered.csv` |
| 02 | `src/02_weather_data_integration.py` | Matches sellers to nearest weather stations and adds rainfall, wind, temperature, and humidity features. | Updated `features_engineered.csv`, `weather_daily.csv`, `station_lookup.csv` |
| 03 | `src/03_train_risk_model.py` | Trains an XGBoost model to predict delivery time/risk from order, corridor, and weather features. | `models/risk_model.pkl`, `models/risk_metrics.json` |
| 04 | `src/04_calibrate_policies.py` | Calibrates Economy and Express policy parameters from empirical Olist behavior. | `config_policy_factors.json`, corridor multiplier CSVs |
| 05 | `src/05_prepare_optimization_dataset.py` | Builds per-order Standard/Economy/Express cost, risk, and CO2 columns. | `data/processed/new_olist_optimization_ready.csv` |
| 06 | `src/06_run_optimization.py` | Runs the two-phase greedy optimizer and 280-scenario sensitivity sweep across risk, carbon, and dwell constraints. | `results/new_optimization_results.xlsx` |
| 07 | `src/07_visualize_results.py` | Generates the Pareto surfaces, feasibility maps, policy-mix figures, and tradeoff plots used in the report. | `results/figures/*.png` |
| Optional | `src/08_interactive_surfaces.py` | Generates interactive Plotly versions of the Pareto surfaces. | `results/figures/*.html` |

## Key Findings

The EDA and calibration workflow produced several operationally important findings:

- The merged Olist analytical dataset contains **112,642 order-item records** across 35 columns.
- The optimizer operates on **108,937 delivered orders** after quality control and filtering.
- The median SLA slack is about **12 days**, giving many orders room for controlled Economy batching.
- About **89.0% of delivered orders** are eligible for a 2-day dwell window.
- **21 high-volume corridors** with at least 10 orders/week cover about **80.7%** of order volume.
- The XGBoost risk model uses 10 features and reports **4.91 days test MAE**, **0.285 test R2**, and **79.6%** of test predictions within +/-7 days.
- Economy uses corridor-level cost multipliers with a volume-weighted average of **0.956**; Express uses distance-band risk multipliers with a weighted average of **0.392**.
- The sensitivity sweep finds **137 feasible scenarios out of 280**. Express activates in **18 of 137 feasible scenarios**, mainly as a reserve mechanism under tighter risk and carbon constraints.
- The reference scenario, with epsilon = 10% risk tolerance, tau = 10% carbon target, and 2-day dwell, assigns **66,600 Economy**, **42,337 Standard**, and **0 Express** orders.
- Baseline transportation emissions are about **16,491 kg CO2**; the reference scenario reduces them to about **13,928 kg CO2**.

## Repository Structure

```text
.
|-- data/
|   |-- raw/                 # Raw Olist, weather, emissions, and OSRM inputs
|   `-- processed/           # Generated intermediate datasets and routing artifacts
|-- models/                  # Trained model and model metrics
|-- results/
|   |-- figures/             # Static and interactive visualizations
|   `-- new_optimization_results.xlsx
|-- src/
|   |-- EDA.ipynb
|   |-- 01_feature_engineering.py
|   |-- 02_weather_data_integration.py
|   |-- 03_train_risk_model.py
|   |-- 04_calibrate_policies.py
|   |-- 05_prepare_optimization_dataset.py
|   |-- 06_run_optimization.py
|   |-- 07_visualize_results.py
|   |-- 08_interactive_surfaces.py
|   `-- _pipeline_utils.py
`-- README.md
```

Large raw data, generated datasets, routing artifacts, virtual environments, and cache files should stay out of Git.

## Data Requirements

The pipeline expects the following source data:

- Olist CSV files:
  - `olist_customers_dataset.csv`
  - `olist_geolocation_dataset.csv`
  - `olist_order_items_dataset.csv`
  - `olist_orders_dataset.csv`
  - `olist_products_dataset.csv`
  - `olist_sellers_dataset.csv`
  - `product_category_name_translation.csv`
- OSRM-derived road distances or a merged dataset containing `distance_km`.
- INMET weather files:
  - `weather_stations.csv`
  - `weather_2016.csv`
  - `weather_2017.csv`
  - `weather_2018.csv`
- Emissions/freight reference files used during analysis and calibration.

Place raw source files under `data/raw/`. The numbered scripts assume `data/processed/final_dataset.csv` already exists; this file is created during the merge/EDA stage from the seven Olist relational tables plus road-distance data.

## Environment Setup

Python 3.10+ is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install pandas numpy scipy scikit-learn xgboost joblib matplotlib plotly openpyxl jupyter
```

If your machine uses the Python launcher on Windows, replace `python` with `py`.

## Running the Pipeline

Run the scripts from the repository root so the relative paths resolve correctly.

```powershell
python src/01_feature_engineering.py
python src/02_weather_data_integration.py
python src/03_train_risk_model.py
python src/04_calibrate_policies.py
python src/05_prepare_optimization_dataset.py
python src/06_run_optimization.py
python src/07_visualize_results.py
```

Interactive Plotly surfaces are optional:

```powershell
python src/08_interactive_surfaces.py
```

Each script supports common logging flags:

```powershell
python src/06_run_optimization.py --verbose
python src/06_run_optimization.py --quiet
```

Most scripts also expose input/output path overrides. For example:

```powershell
python src/01_feature_engineering.py --input data/processed/final_dataset.csv --output data/processed/features_engineered.csv
```

## Outputs

Important generated artifacts include:

- `data/processed/features_engineered.csv`: cleaned and enriched order-level feature table.
- `models/risk_metrics.json`: XGBoost model performance and feature importance.
- `data/processed/config_policy_factors.json`: calibrated Standard, Economy, and Express policy assumptions.
- `data/processed/new_olist_optimization_ready.csv`: final optimizer input table.
- `results/new_optimization_results.xlsx`: sensitivity analysis, feasible scenarios, reference-scenario details, and policy config summary.
- `results/figures/`: Pareto surfaces, feasibility heatmaps, policy-mix plots, cost/CO2 tradeoff figures, and optional interactive HTML surfaces.

## Methodological Notes

The optimization problem is a per-order binary assignment over Standard, Economy, and Express policies. The report formulates it as a multi-choice knapsack problem with risk and carbon coupling constraints. The implemented solver uses a two-phase greedy algorithm:

- **Phase 1** assigns Economy orders by sorting eligible orders by cost savings while respecting the aggregate risk budget. Under uniform Economy dwell, this phase is LP-equivalent to the continuous relaxation of the cost-minimization subproblem, with an integrality gap bounded by one order at the risk-budget boundary.
- **Phase 2** introduces Express upgrades only when needed to free risk budget for additional CO2-reducing Economy assignments. This phase is a heuristic and is mainly active in tight-constraint scenarios.

## Notes for GitHub

This repository is intended to track source code, documentation, notebooks, and lightweight configuration. The raw data, processed datasets, OSRM routing artifacts, trained binary models, virtual environment, and Python cache files are excluded because they are too large or reproducible.

Before committing, check what Git will include:

```powershell
git status --short
```
