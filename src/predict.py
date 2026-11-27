"""
Batch Lead Scoring Inference CLI.
Loads the trained Scikit-Learn pipeline and scores incoming leads CSV files.

Usage:
    python src/predict.py --input data/raw/leads_raw.csv --output data/processed/new_scored_leads.csv
"""

import argparse
import os
import sys
import joblib
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import LeadFeatureEngineer  # noqa: F401


def assign_lead_tier(scores: pd.Series) -> pd.Series:
    return pd.cut(
        scores,
        bins=[-0.01, 39.99, 69.99, 100.01],
        labels=["Cold", "Warm", "Hot"],
    )


def score_leads(input_csv: str, output_csv: str, model_path: str = "models/lead_scoring_pipeline.joblib"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run `python src/train_pipeline.py` first.")

    pipeline = joblib.load(model_path)
    df = pd.read_csv(input_csv)

    drop_cols = [c for c in ["Lead_ID", "Created_Date", "Converted"] if c in df.columns]
    X = df.drop(columns=drop_cols)

    probs = pipeline.predict_proba(X)[:, 1]
    df["Conversion_Probability"] = probs.round(4)
    df["Lead_Score"] = (probs * 100).round(1)
    df["Lead_Tier"] = assign_lead_tier(df["Lead_Score"])
    df["Recommended_Action"] = df["Lead_Tier"].map({
        "Hot": "Immediate Sales Outreach (< 2 hrs)",
        "Warm": "Automated Nurture & Case Study Drip",
        "Cold": "Low Priority / Newsletter Only",
    })

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.sort_values("Lead_Score", ascending=False).to_csv(output_csv, index=False)

    print(f"Scored {len(df):,} leads -> {output_csv}")
    print("Tier Breakdown:")
    print(df["Lead_Tier"].value_counts().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score business leads using trained Scikit-Learn pipeline.")
    parser.add_argument("--input", required=True, help="Path to input leads CSV file.")
    parser.add_argument("--output", required=True, help="Path to output scored CSV file.")
    parser.add_argument("--model", default="models/lead_scoring_pipeline.joblib", help="Path to saved joblib model.")
    args = parser.parse_args()

    score_leads(args.input, args.output, args.model)
