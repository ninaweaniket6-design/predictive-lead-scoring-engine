# Predictive Lead Scoring Engine

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-F7931E?logo=scikit-learn&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-Executive%20Dashboard-F2C811?logo=powerbi&logoColor=black)
![Tableau](https://img.shields.io/badge/Tableau-Interactive%20BI-E97627?logo=tableau&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end **Scikit-Learn classification pipeline** paired with **Power BI & Tableau dashboard assets** to score, segment, and prioritize high-intent B2B leads from CRM and web analytics signals.

---

## Business Problem & Impact
Sales teams waste significant outreach hours chasing low-intent prospects when all inbound leads are treated equally. This engine converts raw behavioral and firmographic signals into a calibrated **0–100 Lead Score** and actionable tiers (**Hot / Warm / Cold**):

* **2.30x Conversion Lift:** Targeting just the **top 20%** of ranked leads captures **46.0%** of all conversions (and the top 30% captures **61.1%**).
* **High-Precision Segmentation:** Leads classified as **Hot (Score 70–100)** convert at **84.3%**, compared to **53.6%** for Warm leads and **17.0%** for Cold leads (overall baseline: **36.2%**).
* **Revenue Prioritization:** Isolates **$20.68M** in high-probability expected pipeline within the top 15.9% of inbound lead volume.

---

## System Architecture

```text
Raw CRM & Web Analytics CSV (10,000 leads)
            │
            ▼
  Custom Feature Engineering (`src/features.py`)
  • Avg_Time_Per_Visit
  • High_Intent_Actions (Pricing Views + Downloads)
  • Recency_Engagement_Ratio
            │
            ▼
  Scikit-Learn ColumnTransformer (`src/train_pipeline.py`)
  • Numeric: Median Imputation + StandardScaler
  • Categorical: Mode Imputation + OneHotEncoder
            │
            ▼
  5-Fold Stratified CV Benchmarking
  (Logistic Regression vs. Gradient Boosting vs. Random Forest)
            │
            ├──▶ Saved Model Artifact (`models/lead_scoring_pipeline.joblib`)
            ├──▶ Batch CLI Scorer (`src/predict.py`)
            └──▶ BI-Ready Exports (`data/processed/*.csv`) ──▶ Power BI & Tableau Dashboards
```

---

## Model Benchmark Results

Evaluated on a stratified 80/20 train-test split (`10,000` leads, `36.2%` conversion rate) with 5-fold cross-validation:

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | **0.8306 ± 0.0049** | **0.8416** | 0.7783 | 0.7800 | 0.7367 | 0.6105 | 0.6677 |
| Gradient Boosting | 0.8254 ± 0.0058 | 0.8414 | **0.7791** | **0.7815** | 0.7364 | **0.6174** | **0.6717** |
| Random Forest | 0.8071 ± 0.0101 | 0.8270 | 0.7554 | 0.7750 | **0.7940** | 0.5110 | 0.6218 |

### Lead Tier Breakdown

| Lead Tier | Score Range | Lead Count | Actual Conversion Rate | Avg Lead Score | Expected Pipeline (USD) | Recommended Sales Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Hot** | 70.0 – 100.0 | 1,592 | **84.3%** | 83.7 | $20,684,839 | Immediate outreach (< 2 hrs) |
| **Warm** | 40.0 – 69.9 | 2,314 | **53.6%** | 54.0 | $19,907,470 | Automated case-study nurture |
| **Cold** | 0.0 – 39.9 | 6,094 | **17.0%** | 17.0 | $14,682,532 | Low-touch newsletter cadence |

---

## Visual Analytics & Model Diagnostics

### 1. ROC Curve Comparison
![ROC Curve Comparison](reports/figures/01_roc_curve_comparison.png)

### 2. Lead Score Separation & Actual Tier Conversion Rates
![Lead Score and Tiers](reports/figures/02_lead_score_and_tiers.png)

### 3. Top Predictive Conversion Drivers (Permutation Importance)
![Feature Importance](reports/figures/03_feature_importance.png)

### 4. Sales Prioritization Lift (Cumulative Gains Curve)
![Cumulative Gains Lift](reports/figures/04_cumulative_gains_lift.png)

---

## Repository Structure

```text
predictive-lead-scoring-engine/
├── data/
│   ├── raw/
│   │   └── leads_raw.csv                 # 10,000 realistic CRM + behavioral leads
│   └── processed/
│       ├── scored_leads.csv              # Model-scored leads ready for Power BI & Tableau
│       ├── feature_importance.csv        # Permutation importance rankings
│       └── model_comparison.csv          # Cross-validation & test benchmark metrics
├── dashboards/
│   ├── DASHBOARD_GUIDE.md                # Step-by-step Power BI & Tableau build guide
│   ├── powerbi_dax_measures.dax          # Ready-to-use DAX KPI measures
│   └── powerbi_theme.json                # Executive JSON visual theme for Power BI
├── models/
│   └── lead_scoring_pipeline.joblib      # Serialized end-to-end Scikit-Learn pipeline
├── notebooks/
│   └── 01_eda_and_modeling.ipynb         # Exploratory Data Analysis & pipeline audit
├── reports/
│   ├── metrics_summary.json              # Machine-readable evaluation metrics
│   └── figures/                          # High-resolution PNG charts
├── src/
│   ├── __init__.py
│   ├── features.py                       # Custom Scikit-Learn LeadFeatureEngineer transformer
│   ├── generate_data.py                  # Reproducible synthetic CRM data generator
│   ├── train_pipeline.py                 # Training, CV benchmarking & BI export script
│   └── predict.py                        # Batch CLI scoring script for new leads
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Quickstart (Run Locally)

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/predictive-lead-scoring-engine.git
cd predictive-lead-scoring-engine

# 2. Create and activate a virtual environment (Windows)
python -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate dataset & run full training/evaluation pipeline
python src/generate_data.py
python src/train_pipeline.py

# 5. Score a new batch of leads via CLI
python src/predict.py --input data/raw/leads_raw.csv --output data/processed/scored_batch.csv
```

---

## Power BI & Tableau Integration
Ready-to-import CSV outputs (`data/processed/scored_leads.csv`), custom DAX measures (`dashboards/powerbi_dax_measures.dax`), and an executive Power BI JSON theme (`dashboards/powerbi_theme.json`) are included. Follow [`dashboards/DASHBOARD_GUIDE.md`](dashboards/DASHBOARD_GUIDE.md) to launch the interactive dashboard in under 15 minutes.

---

## Author
**Aniket Ninawe** — Data Analytics & Machine Learning Portfolio
