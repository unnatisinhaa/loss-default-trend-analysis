# Loss / Default Rate Trend Analysis

An end-to-end credit-risk analytics project that trends **historical delinquency rates** across
a loan book and builds a **logistic-regression early-warning model** to flag high-risk accounts
before they default. The output is a **5-tier risk-scoring framework** that a collections team
can use to prioritise outreach.

> **Tech stack:** Python · pandas · scikit-learn · matplotlib · seaborn
> **Techniques:** Delinquency trending · Feature engineering · Logistic regression · ROC/AUC evaluation · Risk-tier segmentation
> **Scope:** Deliberately kept to a *basic* early-warning model — a trend + baseline classifier, **not** a full IFRS 9 / ECL staging model.

---

## 1. Business Problem

A lender needs to **see risk building before it turns into loss**. Two questions drive this project:

1. **Is portfolio risk trending up?** — track the historical delinquency rate month over month
   so an early upward drift is visible.
2. **Which accounts will default next month?** — score every account and rank them, so
   collections effort is spent where it matters most.

The deliverable is an early-warning shortlist: the smallest set of accounts that captures the
largest share of upcoming defaults.

---

## 2. Dataset

**UCI Default of Credit Card Clients** — 30,000 accounts, 24 features.
Source: <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients> (Yeh & Lien, 2009).

Each account carries **6 months of repayment history** (`PAY_1`…`PAY_6`), monthly bill and
payment amounts (`BILL_AMT*`, `PAY_AMT*`), credit limit, demographics, and the target
`default payment next month`.

Repayment-status codes: `-1/0` = paid duly, `1+` = number of months past due that cycle. This
6-month history is what makes a genuine **delinquency trend** possible (rather than a single
snapshot).

---

## 3. Methodology

```
Load & clean ──► Delinquency trend (PAY_6 … PAY_1)
     │
     └──► Feature engineering ──► Train/test split (75/25, stratified)
                  │
                  ▼
       Logistic regression (class-balanced) ──► ROC/AUC evaluation
                  │
                  ▼
       5-tier risk scoring ──► Validation vs. actual default rate
```

1. **Cleaning** — de-duplicated on account ID; recoded undocumented `EDUCATION`/`MARRIAGE`
   categories to "Other" per the dataset notes.
2. **Delinquency trend** — computed the share of accounts 1+ and 2+ months past due for each of
   the six observed months to reveal the historical loss trajectory.
3. **Feature engineering** — built credit **utilization**, **payment ratio**, **delinquency
   streak length** (`months_delinquent_count`), **max delinquency**, and recent repayment
   statuses.
4. **Modelling** — trained a **class-balanced logistic regression** (interpretable baseline) on
   a stratified 75/25 split.
5. **Risk tiering** — bucketed predicted probabilities into 5 tiers (Very Low → Very High) and
   validated them against the *actual* next-month default rate per tier.

---

## 4. Results

| Metric | Value |
|---|---|
| Accounts analysed | **30,000** |
| Overall next-month default rate | **22.1%** |
| Model ROC-AUC | **0.734** |
| Accuracy | 74.5% |
| Recall (defaulters caught) | 59.5% |
| Defaults captured in top 40% flagged | **67.6%** |

### Delinquency rate trend

Delinquency climbed from **10.3% → 14.8%** over the first five observed months — exactly the
kind of early upward drift a loss-forecasting process should flag:

![Delinquency trend](outputs/delinquency_trend.png)

### Model performance

| ROC curve | Confusion matrix |
|---|---|
| ![ROC curve](outputs/roc_curve.png) | ![Confusion matrix](outputs/confusion_matrix.png) |

### Risk drivers

Prior **delinquency-streak length** is by far the strongest predictor; a higher credit limit and
a clean recent payment history are protective — consistent with credit intuition and a useful
sanity check on the model:

![Feature importance](outputs/feature_importance.png)

### Risk-tier validation

The tiers behave exactly as intended — **actual** default rate rises monotonically from 10.5% in
the lowest tier to 52.7% in the highest:

![Risk tier validation](outputs/risk_tier_validation.png)

| Risk tier | Accounts | Avg. predicted risk | **Actual** default rate |
|---|---|---|---|
| 🟢 Very Low | 1,500 | 25.3% | 10.5% |
| 🟢 Low | 1,500 | 31.9% | 11.4% |
| 🟠 Medium | 1,500 | 36.7% | 13.9% |
| 🟠 High | 1,500 | 49.9% | 22.1% |
| 🔴 Very High | 1,500 | 78.5% | **52.7%** |

---

## 5. Key Insights

- **The top two risk tiers (40% of the book) contain 67.6% of all accounts that actually
  defaulted** — a compact, high-yield shortlist for collections prioritisation.
- **Sustained delinquency history outweighs any single month's status** — `months_delinquent_count`
  is the dominant risk driver, so accounts with repeated late cycles deserve the earliest intervention.
- **The delinquency trend rose steadily over the observation window**, showing how a simple
  monthly trend can serve as an early-warning signal well before defaults crystallise.

---

## 6. Repository Structure

```
loss-default-trend-analysis/
├── default_trend_analysis.py    # Full, reproducible pipeline
├── requirements.txt             # Python dependencies
├── data/
│   └── README.md                # How to download the dataset
├── outputs/                     # Generated charts + summary tables
│   ├── delinquency_trend.png
│   ├── roc_curve.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── risk_tier_validation.png
│   ├── delinquency_trend.csv
│   ├── feature_importance.csv
│   ├── risk_tier_summary.csv
│   └── summary.json             # Machine-readable run summary
└── README.md
```

---

## 7. How to Run

```bash
# 1. Clone and enter the repo
git clone https://github.com/unnatisinhaa/loss-default-trend-analysis.git
cd loss-default-trend-analysis

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the dataset (see data/README.md) into data/default_credit.xls

# 4. Run the pipeline
python default_trend_analysis.py
```

The script regenerates every chart in `outputs/` and prints a JSON summary of the trend, model
metrics, risk drivers, and tier validation.

---

## 8. Limitations & Future Work

- This is a **basic** early-warning model by design — it trends delinquency and scores next-month
  default risk, but does **not** implement IFRS 9 / ECL staging, PD/LGD/EAD estimation, or
  macroeconomic overlays.
- Logistic regression is used as an interpretable baseline; tree-based models (Random Forest,
  XGBoost) would likely lift AUC at the cost of interpretability.
- **Next steps:** add gradient-boosted models for comparison, calibrate probabilities, translate
  scores into expected-loss estimates, and surface the risk tiers in a live collections dashboard.

---

## Author

**Unnati Sinha** · [LinkedIn](https://www.linkedin.com/in/unnati-sinha-873532330/) · [GitHub](https://github.com/unnatisinhaa)

*Data: UCI Machine Learning Repository — Default of Credit Card Clients (Yeh & Lien, 2009).*
