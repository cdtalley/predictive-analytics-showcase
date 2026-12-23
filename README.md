# Predictive Analytics Showcase

This repository is a public portfolio of predictive analytics and product data science case studies. It turns resume-shaped problems into runnable examples with leakage checks, held-out ranking metrics, and shared evaluation helpers: Collegis Education churn and student outreach, device failure risk, fraud scoring, product analytics, and experiment rigor. Each case builds a fixed-seed synthetic table (not client extracts), scores a held-out ranking with helpers in `src/metrics.py`, and is covered by unit tests on those helpers. No client PII. No employer data.

**Author:** Drake Talley · [draketalley.ai](https://www.draketalley.ai) · [github.com/cdtalley](https://github.com/cdtalley)

## What this repo covers

Staff and senior data science work comes down to three things, and each case study here demonstrates one or more:

1. Turning an ambiguous business question into a measurable outcome.
2. Keeping evaluation honest: leakage checks, held-out metrics, calibration.
3. Standing up product analytics and experiments, not only a model notebook.

Each case ships as a runnable Python script under `notebooks/`, backed by small shared packages in `src/` and `experiments/`.

## Case studies (synthetic twins)

| Case | Resume anchor | What you will see |
|------|---------------|-------------------|
| `01_retention_outreach` | Collegis Education churn and student outreach | Leakage audit, prediction-time features, held-out AUC, precision@k |
| `02_device_risk` | Field-device predictive maintenance | Failure risk scores, precision@k for ops, feature importances |
| `03_fraud_scoring` | Federal / bank fraud lift | Class imbalance, ROC/PR AUC, precision@k, drift (PSI) |
| `04_product_analytics` | Subscriber / Looker product analytics | KPI tree, funnel, cohort-stratified rates, Streamlit KPI stub |
| `05_experimentation` | Evidence bar / kill bad hypotheses | Power sketch, CUPED-style variance reduction, peeking caution |

Related public repos:

- [Student-Prediction](https://github.com/cdtalley/Student-Prediction)
- [SentinelAI](https://github.com/cdtalley/SentinelAI)
- [Data-Science-Portfolio](https://github.com/cdtalley/Data-Science-Portfolio)

## Quickstart

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python -m src.generate_all
python notebooks/01_retention_outreach.py
```

Metric helpers only (matches CI):

```bash
pip install pytest numpy pandas scikit-learn
pytest tests/test_metrics.py -q
```

Optional product KPI dashboard:

```bash
streamlit run dashboards/product_kpi_app.py
```

## Layout

```
data/synthetic/     generated CSVs (gitignored; regenerable via src.generate_all)
src/                generators + metrics helpers
notebooks/          case study scripts (.py)
experiments/        reusable A/B analysis helpers
dashboards/         Streamlit stub for product KPIs
```

## Honesty rules

- All tables are synthetic. Seeds are fixed for reproducibility.
- Metrics are illustrative of method, not client results.
- Client names and proprietary schemas are not reproduced.

## License

MIT for code. Synthetic data is generated locally; treat as CC0 for reuse in demos.
