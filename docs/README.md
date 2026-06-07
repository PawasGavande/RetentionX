# RetentionX — Predictive Customer Retention Framework

> Enterprise-grade customer retention intelligence platform powered by XGBoost, SHAP, and real-time simulation.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Tech Stack](#tech-stack)
4. [Project Structure](#project-structure)
5. [Modules](#modules)
6. [Quick Start](#quick-start)
7. [Pipeline Execution](#pipeline-execution)
8. [Streamlit Application](#streamlit-application)
9. [Database Setup](#database-setup)
10. [Model Performance](#model-performance)
11. [Resume-Ready Description](#resume-ready-description)

---

## Project Overview

RetentionX is a production-grade data science platform that helps businesses identify customers likely to churn, understand the reasons behind churn risk, segment customers by behaviour, recommend personalised retention actions, and quantify the financial impact of retention campaigns.

It mirrors tools used by SaaS, telecom, banking, and e-commerce companies at scale — combining machine learning, explainable AI, and financial simulation in a single deployable application.

**Key capabilities:**

- Predict churn probability (0–100%) for every customer using XGBoost
- Explain predictions with SHAP global and local feature importance
- Segment customers with RFM scoring and K-Means clustering
- Generate personalised retention recommendations via a rule engine
- Simulate revenue impact (ROI, net revenue saved, churn rate improvement) across multiple strategies
- Interactive Streamlit dashboard with 7 functional pages

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     RetentionX Platform                      │
├─────────────────┬───────────────────┬───────────────────────┤
│  Data Layer     │  ML Layer         │  Application Layer    │
│                 │                   │                        │
│ ┌─────────────┐ │ ┌───────────────┐ │ ┌──────────────────┐  │
│ │ Data        │ │ │ XGBoost Churn │ │ │ Streamlit App    │  │
│ │ Generator   │ │ │ Model         │ │ │  - Dashboard     │  │
│ └──────┬──────┘ │ └───────┬───────┘ │ │  - Customer 360° │  │
│        │        │         │         │ │  - Churn Model   │  │
│ ┌──────▼──────┐ │ ┌───────▼───────┐ │ │  - Segmentation  │  │
│ │ ETL Pipeline│ │ │ SHAP          │ │ │  - Explainability│  │
│ │ Feature Eng.│ │ │ Explainer     │ │ │  - Recommender   │  │
│ └──────┬──────┘ │ └───────────────┘ │ │  - Simulator     │  │
│        │        │                   │ └──────────────────┘  │
│ ┌──────▼──────┐ │ ┌───────────────┐ │                        │
│ │ PostgreSQL  │ │ │ Segmentation  │ │ ┌──────────────────┐  │
│ │ Feature     │ │ │ RFM + KMeans  │ │ │ Power BI         │  │
│ │ Store       │ │ └───────────────┘ │ │ Dashboard        │  │
│ └─────────────┘ │                   │ └──────────────────┘  │
│                 │ ┌───────────────┐ │                        │
│                 │ │ Recommendation│ │                        │
│                 │ │ Engine        │ │                        │
│                 │ └───────────────┘ │                        │
│                 │                   │                        │
│                 │ ┌───────────────┐ │                        │
│                 │ │ Revenue       │ │                        │
│                 │ │ Simulator     │ │                        │
│                 │ └───────────────┘ │                        │
└─────────────────┴───────────────────┴───────────────────────┘
```

---

## Tech Stack

| Layer          | Technology                         |
|----------------|------------------------------------|
| Language       | Python 3.10+                       |
| ML Framework   | XGBoost, Scikit-Learn              |
| Explainability | SHAP                               |
| Data           | Pandas, NumPy                      |
| Visualisation  | Plotly, Power BI                   |
| Application    | Streamlit                          |
| Database       | PostgreSQL 15                      |
| Serialisation  | Joblib                             |
| Deployment     | Docker / Streamlit Cloud           |

---

## Project Structure

```
retentionx/
├── data/
│   ├── raw/                        # Generated synthetic CSVs
│   │   ├── customer_profiles.csv
│   │   ├── transactions.csv
│   │   ├── support_tickets.csv
│   │   └── login_events.csv
│   └── processed/                  # ETL outputs
│       ├── feature_store.csv
│       ├── segmentation.csv
│       ├── recommendations.csv
│       └── strategy_comparison.csv
│
├── models/                         # Trained artefacts
│   ├── xgb_churn_model.pkl
│   ├── kmeans_model.pkl
│   ├── kmeans_scaler.pkl
│   ├── model_metrics.json
│   ├── churn_scores.csv
│   └── global_shap.csv
│
├── modules/                        # Core ML & data modules
│   ├── data_generator.py           # Synthetic data generation
│   ├── etl_pipeline.py             # ETL & feature engineering
│   ├── churn_model.py              # XGBoost churn predictor
│   ├── segmentation.py             # RFM + K-Means
│   ├── explainability.py           # SHAP global & local
│   ├── recommendation_engine.py    # Rule-based recommender
│   └── revenue_simulator.py        # What-if simulator
│
├── streamlit_app/
│   ├── app.py                      # Main entry + navigation
│   └── pages/
│       ├── dashboard.py            # Executive dashboard
│       ├── customer_lookup.py      # Customer 360° profile
│       ├── churn_prediction.py     # Model metrics + scores
│       ├── segmentation.py         # RFM + cluster analysis
│       ├── explainability.py       # SHAP visualisations
│       ├── recommendations.py      # Retention actions
│       └── simulator.py            # Revenue impact simulator
│
├── sql/
│   └── schema.sql                  # PostgreSQL schema + views
│
├── docs/
│   └── README.md                   # This file
│
└── run_pipeline.py                 # Master pipeline runner
```

---

## Modules

### Module 1 — Data Ingestion & ETL (`data_generator.py`, `etl_pipeline.py`)

Generates 5,000 synthetic customers with realistic distributions across segments, plans, regions, and industries. Creates transaction history, support tickets, and login events. The ETL pipeline computes 26+ engineered features including RFM, engagement score, complaint rate, and a heuristic churn label targeting ~28% churn rate.

**Key features engineered:**

| Feature                 | Description                                    |
|-------------------------|------------------------------------------------|
| `recency_days`          | Days since last purchase                       |
| `purchase_frequency`    | Total completed transactions                   |
| `total_revenue`         | Lifetime revenue                               |
| `engagement_score`      | Composite 0–100 product engagement score       |
| `days_since_last_login` | Inactivity indicator                           |
| `complaint_rate`        | Monthly support ticket rate                    |
| `failed_payment_count`  | Billing failure indicator                      |
| `negative_sentiment_count` | Negative support interactions               |

---

### Module 2 — Churn Prediction (`churn_model.py`)

XGBoost binary classifier with:
- 5-fold stratified cross-validation
- Class imbalance handling via `scale_pos_weight`
- 26 engineered features
- Outputs churn probability (0–100%) and risk category (Low / Medium / High)

**Achieved metrics:**
- ROC-AUC: **0.849**
- Accuracy: **0.787**
- F1 Score: **0.644**
- CV AUC: **0.846 ± 0.017**

---

### Module 3 — Segmentation (`segmentation.py`)

**RFM Analysis:** Quintile-based scoring (1–5) across Recency, Frequency, Monetary dimensions. Produces 10 named segments (Champions, Loyal Customers, At-Risk, Lost Customers, etc.).

**K-Means Clustering:** 5 behavioural clusters with automatic labelling based on centroid properties (High-Value Active, Engaged Mid-Tier, At-Risk Low-Usage, New & Growing, Churned/Dormant).

---

### Module 4 — Explainable AI (`explainability.py`)

SHAP TreeExplainer for both:
- **Global importance:** Mean absolute SHAP values across 1,000+ customers
- **Local explanations:** Per-customer top drivers and retention strengths
- Waterfall breakdown, force plot data, and human-readable summaries

**Top global drivers identified:**
1. Failed Payments (1.24 mean |SHAP|)
2. Days Since Last Purchase (0.84)
3. Customer Tenure (0.28)
4. Days Since Last Login (0.14)

---

### Module 5 — Recommendation Engine (`recommendation_engine.py`)

Rule-based engine with 10 action types across 6 categories:

| Action                        | Trigger Condition                           | Est. Lift |
|-------------------------------|---------------------------------------------|-----------|
| Billing Issue Resolution      | ≥2 failed payments                          | 50%       |
| Customer Success Call         | Churn risk >70% OR high complaints          | 40–42%    |
| Premium Retention Discount    | Churn >70% AND high-value customer          | 35%       |
| Win-Back Campaign             | Inactive >90 days AND high value            | 30%       |
| Re-engagement Campaign        | No purchase 45+ days OR medium risk         | 20%       |
| Feature Adoption Training     | Low engagement score                        | 18%       |

---

### Module 6 — Revenue Impact Simulator (`revenue_simulator.py`)

Five pre-built strategies with full financial modelling:

| Strategy                  | ROI    | Net Revenue | Customers Retained |
|---------------------------|--------|-------------|-------------------|
| Feature Adoption Drive    | 4,585% | $425K       | 254               |
| Loyalty Rewards Program   | 1,944% | $502K       | 343               |
| Customer Success Outreach | 1,599% | $589K       | 343               |
| 20% Discount Campaign     | 1,363% | $433K       | 327               |
| Premium Retention Bundle  | 792%   | $709K       | 553               |

Simulation parameters: target risk threshold, forecast horizon (1–24 months), MRR growth rate, campaign reach, discount fraction.

---

## Quick Start

### Prerequisites

```bash
Python 3.10+
pip install pandas numpy scikit-learn xgboost shap joblib streamlit plotly
```

### Installation

```bash
git clone https://github.com/yourname/retentionx
cd retentionx
pip install -r requirements.txt
```

---

## Pipeline Execution

```bash
# Run the full end-to-end pipeline
python run_pipeline.py
```

This executes all 7 steps in sequence:
1. Synthetic data generation (5,000 customers)
2. ETL & feature engineering (26 features)
3. XGBoost model training + cross-validation
4. Customer segmentation (RFM + K-Means)
5. Global SHAP importance computation
6. Retention recommendation generation
7. Strategy simulation (5 scenarios)

Runtime: approximately 3–5 minutes on a standard laptop.

---

## Streamlit Application

```bash
cd streamlit_app
streamlit run app.py
```

The app opens at `http://localhost:8501` with 7 pages:

| Page                      | Description                                              |
|---------------------------|----------------------------------------------------------|
| Executive Dashboard       | KPIs, churn distribution, segment analysis, model metrics |
| Customer 360° Lookup      | Individual profile, health radar, gauge, recommendations  |
| Churn Prediction          | ROC curve, confusion matrix, score distribution, filters  |
| Segmentation Analysis     | RFM treemap, heatmap, K-Means scatter, cluster table      |
| Explainable AI            | Global SHAP bars, local waterfall, per-customer drivers   |
| Retention Recommendations | Action cards, urgency breakdown, full filterable table    |
| Revenue Impact Simulator  | Pre-built strategies, custom builder, monthly projection  |

---

## Database Setup

```bash
# Create database
createdb retentionx

# Apply schema
psql retentionx < sql/schema.sql

# Load processed data (example using psql COPY)
psql retentionx -c "\COPY customers FROM 'data/raw/customer_profiles.csv' CSV HEADER"
psql retentionx -c "\COPY transactions FROM 'data/raw/transactions.csv' CSV HEADER"
```

---

## Model Performance

| Metric     | Score  | Interpretation                          |
|------------|--------|-----------------------------------------|
| Accuracy   | 0.787  | 78.7% of customers correctly classified |
| Precision  | 0.605  | 60.5% of churn predictions are correct  |
| Recall     | 0.689  | Catches 68.9% of actual churners        |
| F1 Score   | 0.644  | Balanced precision-recall               |
| ROC-AUC    | 0.849  | Strong discriminative ability           |
| CV AUC     | 0.846  | Stable generalisation across folds      |

---

## Resume-Ready Description

**RetentionX — Predictive Customer Retention Platform** | Python · XGBoost · SHAP · Streamlit · PostgreSQL

Built an end-to-end enterprise customer retention intelligence platform processing 5,000+ customers across transaction, support, and engagement data sources. Engineered 26 behavioural features (RFM, engagement score, complaint rate) through a modular ETL pipeline. Trained an XGBoost binary classifier achieving ROC-AUC of 0.849 with 5-fold cross-validation to predict churn probability at the individual customer level. Implemented SHAP explainability for both global feature importance and per-customer risk explanations. Designed a rule-based recommendation engine with 10 personalised retention actions mapped to customer risk profiles. Built a financial simulation engine modelling 5 retention strategies across configurable time horizons, calculating ROI, net revenue saved, and churn rate improvement. Deployed as a 7-page Streamlit application with an Executive Dashboard, Customer 360° Lookup, Churn Prediction Explorer, RFM + K-Means Segmentation, Explainable AI visualisations, Retention Recommendations centre, and an interactive Revenue Impact Simulator. Designed a normalised PostgreSQL schema with 10 tables and analytical views.
