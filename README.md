# Predictive Analytics Showcase

## In plain language

These notebooks are synthetic twins of problems on Drake Talley's CV: Collegis Education churn and outreach, device risk, fraud scoring, product analytics, and experiments. The tables are generated here. They are not client extracts, and the 0.81 Collegis AUC is not a number this repo prints.

Who it is for: reviewers who want to see the evaluation helpers, not a production deployment.

How it works:

1. A notebook builds a small synthetic frame.
2. Shared helpers in `src/metrics.py` score a held-out ranking.
3. Tests check those helpers on tiny arrays.

Quickstart:

```bash
python -m venv .venv && source .venv/bin/activate
pip install pytest numpy pandas scikit-learn
pytest tests/test_metrics.py -q
```

Limits: synthetic data only. Notebook charts are illustrations.


Public portfolio of **predictive analytics and product data science** work, using **synthetic data only**.

Shapes mirror production problems from Drake Talley's CV (Collegis Education churn and student outreach, device risk, fraud scoring, product analytics, experiment rigor). No client PII. No employer data. The notebooks use synthetic data, not Collegis records.

**Author:** Drake Talley · [draketalley.ai](https://draketalley.ai) · [github.com/cdtalley](https://github.com/cdtalley)

## What this repo covers

Staff and senior data science work comes down to three things, and each case study here demonstrates one or more:

1. Turning an ambiguous business question into a measurable outcome.
2. Keeping evaluation honest: leakage checks, held-out metrics, calibration.
3. Standing up product analytics and experiments, not only a model notebook.

Each one ships as a runnable notebook backed by small Python packages.

## Case studies (synthetic twins)

| Case | Resume anchor | What you will see |
|------|---------------|-------------------|
| `01_retention_outreach` | Collegis Education churn and student outreach | Leakage audit, prediction-time features, held-out AUC, intervention bands |
| `02_device_risk` | Field-device predictive maintenance | Survival-style risk scores, precision@k for ops, failure reduction framing |
| `03_fraud_scoring` | Federal / bank fraud lift | Class imbalance, threshold tuning with ops cost, SHAP, drift (PSI) |
| `04_product_analytics` | Subscriber / Looker product analytics | KPI tree, funnel, cohort retention, dashboard-ready aggregates |
| `05_experimentation` | Evidence bar / kill bad hypotheses | Power, CUPED-style variance reduction, sequential peeking caution |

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
jupyter lab notebooks
```

## Layout

```
data/synthetic/     generated CSVs (gitignored large dumps; regenerable)
src/                generators + metrics helpers
notebooks/          case studies
experiments/        reusable A/B analysis helpers
dashboards/         optional Streamlit stub for product KPIs
```

## Honesty rules

- All tables are synthetic. Seeds are fixed for reproducibility.
- Metrics are illustrative of method, not client results.
- Client names and proprietary schemas are not reproduced.

## License

MIT for code. Synthetic data is generated locally; treat as CC0 for reuse in demos.
