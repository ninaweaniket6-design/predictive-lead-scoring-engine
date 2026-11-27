"""
End-to-End Predictive Lead Scoring Pipeline (Scikit-Learn).

Steps:
1. Loads raw CRM & behavioral lead data.
2. Engineers domain-specific interaction features inside a custom Scikit-Learn transformer.
3. Builds preprocessing ColumnTransformer (imputation, scaling, one-hot encoding).
4. Trains & benchmarks Logistic Regression, Random Forest, and HistGradientBoosting
   using 5-fold Stratified Cross-Validation.
5. Evaluates best model on holdout test set (ROC-AUC, PR-AUC, F1, Precision, Recall, Lift).
6. Exports scored leads, feature importances, model comparison metrics for Power BI & Tableau,
   and high-resolution evaluation figures for the README.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.features import LeadFeatureEngineer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler





def assign_lead_tier(scores: pd.Series) -> pd.Series:
    return pd.cut(
        scores,
        bins=[-0.01, 39.99, 69.99, 100.01],
        labels=["Cold", "Warm", "Hot"],
    )


def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
    )


def generate_figures(
    roc_data: dict,
    scored_df: pd.DataFrame,
    feat_imp_df: pd.DataFrame,
    y_test: pd.Series,
    best_probs: np.ndarray,
    fig_dir: str,
):
    os.makedirs(fig_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.05)
    palette = {"Hot": "#16a34a", "Warm": "#f59e0b", "Cold": "#64748b"}

    # Figure 1: Model ROC Curve Comparison
    plt.figure(figsize=(8.5, 5.5))
    colors = ["#2563eb", "#0d9488", "#dc2626"]
    for (name, (fpr, tpr, auc_val)), color in zip(roc_data.items(), colors):
        plt.plot(fpr, tpr, lw=2.3, color=color, label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", lw=1.5, label="Random Baseline (AUC = 0.5000)")
    plt.title("ROC Curve Comparison — Lead Conversion Classifiers", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "01_roc_curve_comparison.png"), dpi=160)
    plt.close()

    # Figure 2: Lead Score Distribution & Conversion Rate by Tier
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    sns.histplot(
        data=scored_df,
        x="Lead_Score",
        hue="Converted",
        bins=30,
        kde=True,
        palette={0: "#94a3b8", 1: "#2563eb"},
        ax=axes[0],
        alpha=0.65,
    )
    axes[0].axvline(40, color="#f59e0b", linestyle="--", lw=1.5, label="Warm Threshold (40)")
    axes[0].axvline(70, color="#16a34a", linestyle="--", lw=1.5, label="Hot Threshold (70)")
    axes[0].set_title("Predicted Lead Score Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Lead Score (0 - 100)")
    axes[0].set_ylabel("Number of Leads")

    tier_summary = (
        scored_df.groupby("Lead_Tier", observed=False)
        .agg(Leads=("Lead_ID", "count"), Conv_Rate=("Converted", "mean"))
        .reset_index()
    )
    tier_summary["Conv_Rate_Pct"] = tier_summary["Conv_Rate"] * 100
    bar_colors = [palette[str(t)] for t in tier_summary["Lead_Tier"]]
    axes[1].bar(
        tier_summary["Lead_Tier"].astype(str),
        tier_summary["Conv_Rate_Pct"],
        color=bar_colors,
        width=0.55,
        edgecolor="#1e293b",
        linewidth=0.6,
    )
    for idx, row in tier_summary.iterrows():
        axes[1].text(
            idx,
            row["Conv_Rate_Pct"] + 1.8,
            f"{row['Conv_Rate_Pct']:.1f}%\n(n={row['Leads']:,})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Actual Conversion Rate by Lead Tier", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Assigned Lead Tier")
    axes[1].set_ylabel("Actual Conversion Rate (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "02_lead_score_and_tiers.png"), dpi=160)
    plt.close()

    # Figure 3: Top 10 Feature Importances (Permutation Importance on Test Set)
    top_feats = feat_imp_df.head(10).iloc[::-1]
    plt.figure(figsize=(9.0, 5.5))
    bars = plt.barh(top_feats["Feature"], top_feats["Importance_Mean"], color="#1d4ed8", alpha=0.88)
    plt.title("Top 10 Predictive Conversion Drivers (Permutation ROC-AUC Impact)", fontsize=12.5, fontweight="bold", pad=12)
    plt.xlabel("Mean Decrease in ROC-AUC when Feature Shuffled")
    plt.ylabel("")
    for bar, val in zip(bars, top_feats["Importance_Mean"]):
        plt.text(val + 0.001, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "03_feature_importance.png"), dpi=160)
    plt.close()

    # Figure 4: Cumulative Gains Curve (Sales Prioritization Impact)
    eval_df = pd.DataFrame({"y_true": y_test.values, "prob": best_probs}).sort_values("prob", ascending=False)
    eval_df["cum_leads_pct"] = np.arange(1, len(eval_df) + 1) / len(eval_df) * 100
    eval_df["cum_conv_pct"] = eval_df["y_true"].cumsum() / eval_df["y_true"].sum() * 100

    top_20_capture = eval_df.loc[eval_df["cum_leads_pct"] <= 20.0, "cum_conv_pct"].max()
    top_30_capture = eval_df.loc[eval_df["cum_leads_pct"] <= 30.0, "cum_conv_pct"].max()

    plt.figure(figsize=(8.5, 5.5))
    plt.plot(eval_df["cum_leads_pct"], eval_df["cum_conv_pct"], lw=2.5, color="#16a34a", label="Lead Scoring Engine")
    plt.plot([0, 100], [0, 100], linestyle="--", color="#94a3b8", lw=1.5, label="Random Outreach Baseline")
    plt.scatter([20, 30], [top_20_capture, top_30_capture], color="#dc2626", zorder=5, s=55)
    plt.annotate(
        f"Top 20% leads capture\n{top_20_capture:.1f}% of conversions",
        xy=(20, top_20_capture),
        xytext=(32, top_20_capture - 8),
        arrowprops=dict(arrowstyle="->", color="#dc2626"),
        fontsize=9.5,
        fontweight="bold",
    )
    plt.annotate(
        f"Top 30% leads capture\n{top_30_capture:.1f}% of conversions",
        xy=(30, top_30_capture),
        xytext=(46, top_30_capture - 10),
        arrowprops=dict(arrowstyle="->", color="#dc2626"),
        fontsize=9.5,
        fontweight="bold",
    )
    plt.title("Cumulative Gains Curve — Sales Team Prioritization Lift", fontsize=12.5, fontweight="bold", pad=12)
    plt.xlabel("% of Leads Contacted (Ranked Highest to Lowest Score)")
    plt.ylabel("% of Total Conversions Captured")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "04_cumulative_gains_lift.png"), dpi=160)
    plt.close()

    return float(top_20_capture), float(top_30_capture)


def main():
    raw_path = os.path.join("data", "raw", "leads_raw.csv")
    df = pd.read_csv(raw_path)

    target_col = "Converted"
    drop_cols = ["Lead_ID", "Created_Date", target_col]
    X = df.drop(columns=drop_cols)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Preview engineered feature schema
    sample_engineered = LeadFeatureEngineer().fit_transform(X_train.head(5))
    num_cols = sample_engineered.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = sample_engineered.select_dtypes(include=["object", "category"]).columns.tolist()

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=8, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.06, max_depth=4, subsample=0.85, random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison_rows = []
    roc_data = {}
    fitted_pipelines = {}

    for name, clf in models.items():
        pipe = Pipeline([
            ("feature_engineering", LeadFeatureEngineer()),
            ("preprocessor", build_preprocessor(num_cols, cat_cols)),
            ("classifier", clf),
        ])

        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)

        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)

        test_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, test_auc)
        fitted_pipelines[name] = (pipe, y_prob)

        comparison_rows.append({
            "Model": name,
            "CV_ROC_AUC_Mean": round(float(cv_auc.mean()), 4),
            "CV_ROC_AUC_Std": round(float(cv_auc.std()), 4),
            "Test_ROC_AUC": round(float(test_auc), 4),
            "Test_PR_AUC": round(float(pr_auc), 4),
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred)), 4),
            "Recall": round(float(recall_score(y_test, y_pred)), 4),
            "F1_Score": round(float(f1_score(y_test, y_pred)), 4),
        })

    comparison_df = pd.DataFrame(comparison_rows).sort_values("Test_ROC_AUC", ascending=False)
    best_model_name = comparison_df.iloc[0]["Model"]
    best_pipeline, best_test_probs = fitted_pipelines[best_model_name]

    # Permutation importance on raw input features (clean & business-interpretable)
    perm = permutation_importance(
        best_pipeline, X_test, y_test, n_repeats=10, scoring="roc_auc", random_state=42, n_jobs=-1
    )
    feat_imp_df = (
        pd.DataFrame({
            "Feature": X_test.columns,
            "Importance_Mean": perm.importances_mean.round(5),
            "Importance_Std": perm.importances_std.round(5),
        })
        .sort_values("Importance_Mean", ascending=False)
        .reset_index(drop=True)
    )

    # Score full dataset for Power BI / Tableau dashboards
    scored_df = df.copy()
    scored_df["Conversion_Probability"] = best_pipeline.predict_proba(X)[:, 1].round(4)
    scored_df["Lead_Score"] = (scored_df["Conversion_Probability"] * 100).round(1)
    scored_df["Lead_Tier"] = assign_lead_tier(scored_df["Lead_Score"])
    scored_df["Predicted_Converted"] = (scored_df["Conversion_Probability"] >= 0.50).astype(int)
    scored_df["Expected_Pipeline_Value_USD"] = (
        scored_df["Estimated_Deal_Value_USD"] * scored_df["Conversion_Probability"]
    ).round(2)
    scored_df["Dataset_Split"] = "Train"
    scored_df.loc[X_test.index, "Dataset_Split"] = "Test"

    # Save artifacts
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    scored_df.to_csv("data/processed/scored_leads.csv", index=False)
    comparison_df.to_csv("data/processed/model_comparison.csv", index=False)
    feat_imp_df.to_csv("data/processed/feature_importance.csv", index=False)
    joblib.dump(best_pipeline, "models/lead_scoring_pipeline.joblib")

    # Generate figures
    top20, top30 = generate_figures(
        roc_data, scored_df, feat_imp_df, y_test, best_test_probs, "reports/figures"
    )

    # Save summary metrics JSON
    cm = confusion_matrix(y_test, (best_test_probs >= 0.50).astype(int))
    tier_stats = (
        scored_df.groupby("Lead_Tier", observed=False)
        .agg(
            lead_count=("Lead_ID", "count"),
            actual_conversion_rate=("Converted", "mean"),
            avg_score=("Lead_Score", "mean"),
            expected_pipeline_usd=("Expected_Pipeline_Value_USD", "sum"),
        )
        .round(4)
        .to_dict(orient="index")
    )

    summary = {
        "best_model": best_model_name,
        "dataset_rows": int(len(df)),
        "overall_conversion_rate": round(float(y.mean()), 4),
        "best_metrics": comparison_df.iloc[0].to_dict(),
        "top_20_pct_conversion_capture": round(top20, 2),
        "top_30_pct_conversion_capture": round(top30, 2),
        "lift_at_top_20_pct": round(top20 / 20.0, 2),
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
        "tier_breakdown": tier_stats,
    }
    with open("reports/metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== MODEL COMPARISON ===")
    print(comparison_df.to_string(index=False))
    print(f"\nBest Model Selected: {best_model_name}")
    print(f"Top 20% leads capture {top20:.1f}% of conversions ({top20/20:.2f}x Lift)")
    print(f"Top 30% leads capture {top30:.1f}% of conversions ({top30/30:.2f}x Lift)")
    print("\n=== TOP 6 FEATURES ===")
    print(feat_imp_df.head(6).to_string(index=False))


if __name__ == "__main__":
    main()
