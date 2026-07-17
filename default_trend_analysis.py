"""
Loss / Default Rate Trend Analysis (basic-level, not full ECL/IFRS9)
Dataset: UCI "Default of Credit Card Clients" (30,000 accounts, Taiwan, 2005)
Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

The dataset provides 6 months of repayment-status history per account
(PAY_0 = most recent month ... PAY_6 = 6 months prior), where each value is
the repayment status that month (-1/0 = paid duly, 1+ = months delinquent).
This lets us build a genuine historical DEFAULT-RATE TREND over time
(delinquency roll-rate by month) without needing forward-looking IFRS9/ECL
staging, which is appropriately kept out of scope for a "basic" project.

Deliverables:
  1. Historical delinquency-rate trend across the 6 observed months
  2. A basic logistic regression model flagging next-month default risk
  3. Risk-tier segmentation of the back-book for early-warning / collections
     prioritisation
  4. Charts + summary JSON feeding the dashboard
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, roc_curve, accuracy_score,
                              precision_score, recall_score, f1_score,
                              confusion_matrix)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os

# Deliberate report palette (shared with the segmentation project, so both
# halves of the portfolio dashboard read as one designed system)
TEAL = "#0E7C7B"
COPPER = "#C2751D"
GREEN = "#3B9B6F"
RED = "#C0533F"
INK = "#1B1F27"
PAPER = "#F3F4F1"
GRID = "#D8DCE1"
RISK_RAMP = [GREEN, "#7FA85E", COPPER, "#CB6B45", RED]  # Very Low -> Very High

plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK,
})
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "default_credit.xls")
OUT = os.path.join(BASE, "outputs")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------
# 1. Load & clean
# ---------------------------------------------------------------
df = pd.read_excel(DATA, header=1)
df = df.rename(columns={"default payment next month": "default", "PAY_0": "PAY_1"})
n_raw = len(df)
df = df.drop_duplicates(subset="ID").reset_index(drop=True)
n_dedup = len(df)

# Recode undocumented categorical codes to "Other" per UCI dataset notes
df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

pay_cols = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
pay_amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]

# ---------------------------------------------------------------
# 2. Historical delinquency-rate trend (the "Loss Trend" deliverable)
#    A month is "delinquent" if repayment status > 0 (i.e., 1+ months
#    past due that cycle). PAY_6 = 6 months ago -> PAY_1 = most recent.
# ---------------------------------------------------------------
months_order = ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_1"]
month_labels = ["Month -6", "Month -5", "Month -4", "Month -3", "Month -2", "Month -1 (latest)"]
delinquency_rate = [(df[m] > 0).mean() * 100 for m in months_order]
severe_delinquency_rate = [(df[m] >= 2).mean() * 100 for m in months_order]  # 2+ months past due

trend_df = pd.DataFrame({
    "month": month_labels,
    "delinquency_rate_pct": np.round(delinquency_rate, 2),
    "severe_delinquency_rate_pct": np.round(severe_delinquency_rate, 2),
})
trend_df.to_csv(os.path.join(OUT, "delinquency_trend.csv"), index=False)

plt.figure(figsize=(8, 4.8))
plt.plot(month_labels, delinquency_rate, marker="o", color=COPPER, linewidth=2,
         markersize=6, label="Any delinquency (1+ mo. past due)")
plt.plot(month_labels, severe_delinquency_rate, marker="o", color=RED, linewidth=2,
         markersize=6, label="Severe delinquency (2+ mo. past due)")
plt.ylabel("Rate of accounts (%)")
plt.title("Historical Delinquency Rate Trend (6-Month Lookback)")
plt.xticks(rotation=20)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "delinquency_trend.png"), dpi=150)
plt.close()

# Overall next-month default rate (target variable) -- the "loss forecast" target
overall_default_rate = df["default"].mean() * 100

# ---------------------------------------------------------------
# 3. Feature engineering for the logistic regression
# ---------------------------------------------------------------
df["avg_bill_amt"] = df[bill_cols].mean(axis=1)
df["avg_pay_amt"] = df[pay_amt_cols].mean(axis=1)
df["max_delinquency"] = df[pay_cols].max(axis=1)
df["months_delinquent_count"] = (df[pay_cols] > 0).sum(axis=1)
df["utilization"] = (df["avg_bill_amt"] / df["LIMIT_BAL"].replace(0, np.nan)).clip(lower=0, upper=3).fillna(0)
df["payment_ratio"] = (df["avg_pay_amt"] / df["avg_bill_amt"].replace(0, np.nan)).clip(lower=0, upper=3).fillna(0)

feature_cols = ["LIMIT_BAL", "AGE", "utilization", "payment_ratio",
                 "max_delinquency", "months_delinquent_count",
                 "PAY_1", "PAY_2", "PAY_3"]

X = df[feature_cols].copy()
y = df["default"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
model.fit(X_train_s, y_train)

y_pred = model.predict(X_test_s)
y_proba = model.predict_proba(X_test_s)[:, 1]

metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 3),
    "precision": round(precision_score(y_test, y_pred), 3),
    "recall": round(recall_score(y_test, y_pred), 3),
    "f1_score": round(f1_score(y_test, y_pred), 3),
    "roc_auc": round(roc_auc_score(y_test, y_proba), 3),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
}

cm = confusion_matrix(y_test, y_pred)

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {metrics['roc_auc']:.3f})", color=TEAL, linewidth=2.2)
plt.fill_between(fpr, tpr, alpha=0.08, color=TEAL)
plt.plot([0, 1], [0, 1], linestyle="--", color=GRID, linewidth=1.5)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — Default Risk Model")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "roc_curve.png"), dpi=150)
plt.close()

# Confusion matrix heatmap
from matplotlib.colors import LinearSegmentedColormap
teal_cmap = LinearSegmentedColormap.from_list("paper_teal", [PAPER, TEAL])
plt.figure(figsize=(5.5, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap=teal_cmap, cbar=False,
            linewidths=1, linecolor=PAPER, annot_kws={"fontsize": 13, "fontweight": "bold"},
            xticklabels=["No Default", "Default"],
            yticklabels=["No Default", "Default"])
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=150)
plt.close()

# Feature importance (logistic regression coefficients)
coef_df = pd.DataFrame({
    "feature": feature_cols,
    "coefficient": model.coef_[0]
}).sort_values("coefficient", key=abs, ascending=False)
coef_df.to_csv(os.path.join(OUT, "feature_importance.csv"), index=False)

plt.figure(figsize=(7.5, 5))
colors = [RED if c > 0 else TEAL for c in coef_df["coefficient"]]
plt.barh(coef_df["feature"], coef_df["coefficient"], color=colors)
plt.xlabel("Standardized coefficient (risk direction)")
plt.title("Default Risk Drivers (Logistic Regression Coefficients)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "feature_importance.png"), dpi=150)
plt.close()

# ---------------------------------------------------------------
# 4. Risk-tier segmentation for early-warning / collections prioritisation
# ---------------------------------------------------------------
df.loc[X_test.index, "predicted_proba"] = y_proba
test_df = df.loc[X_test.index].copy()
test_df["risk_tier"] = pd.qcut(test_df["predicted_proba"], 5,
                                 labels=["Very Low", "Low", "Medium", "High", "Very High"])

risk_tier_summary = test_df.groupby("risk_tier", observed=True).agg(
    accounts=("ID", "count"),
    actual_default_rate_pct=("default", lambda s: round(s.mean() * 100, 2)),
    avg_predicted_prob_pct=("predicted_proba", lambda s: round(s.mean() * 100, 2)),
    avg_limit_bal=("LIMIT_BAL", "mean"),
).reset_index()
risk_tier_summary.to_csv(os.path.join(OUT, "risk_tier_summary.csv"), index=False)

plt.figure(figsize=(7.5, 4.8))
plt.bar(risk_tier_summary["risk_tier"].astype(str), risk_tier_summary["actual_default_rate_pct"],
        color=RISK_RAMP[:len(risk_tier_summary)])
plt.ylabel("Actual next-month default rate (%)")
plt.xlabel("Predicted risk tier")
plt.title("Model Validation: Actual Default Rate Rises with Predicted Risk Tier")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "risk_tier_validation.png"), dpi=150)
plt.close()

# High-risk accounts flagged for early warning (top 2 tiers)
high_risk_flagged = int((test_df["risk_tier"].isin(["High", "Very High"])).sum())
high_risk_capture_rate = round(
    test_df.loc[test_df["risk_tier"].isin(["High", "Very High"]), "default"].sum()
    / test_df["default"].sum() * 100, 1
)

# ---------------------------------------------------------------
# 5. Save summary for dashboard
# ---------------------------------------------------------------
summary = {
    "n_raw_records": int(n_raw),
    "n_after_dedup": int(n_dedup),
    "n_accounts": int(len(df)),
    "overall_next_month_default_rate_pct": round(float(overall_default_rate), 2),
    "delinquency_trend": trend_df.to_dict(orient="records"),
    "model_metrics": metrics,
    "confusion_matrix": cm.tolist(),
    "top_risk_drivers": coef_df.head(5).to_dict(orient="records"),
    "risk_tier_summary": risk_tier_summary.to_dict(orient="records"),
    "high_risk_flagged_accounts": high_risk_flagged,
    "high_risk_default_capture_rate_pct": high_risk_capture_rate,
}
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2, default=str))
print("\nDone. Outputs written to:", OUT)
