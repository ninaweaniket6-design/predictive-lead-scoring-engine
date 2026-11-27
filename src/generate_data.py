"""
Synthetic B2B Lead Scoring Dataset Generator.
Generates realistic CRM + web analytics lead data with missing values,
behavioral signals, and a probabilistic conversion target.
"""

import os
import numpy as np
import pandas as pd


def generate_leads_dataset(n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    lead_ids = [f"LD-{100001 + i}" for i in range(n_samples)]

    lead_origins = rng.choice(
        ["Landing Page Submission", "API", "Lead Add Form", "Lead Import", "Webinar"],
        size=n_samples,
        p=[0.46, 0.28, 0.14, 0.05, 0.07],
    )

    lead_sources = rng.choice(
        ["Google", "Direct Traffic", "Organic Search", "Referral", "LinkedIn", "Email Campaign", "Social Media"],
        size=n_samples,
        p=[0.30, 0.22, 0.18, 0.11, 0.09, 0.06, 0.04],
    )

    company_sizes = rng.choice(
        ["1-10", "11-50", "51-200", "201-1000", "1000+"],
        size=n_samples,
        p=[0.22, 0.30, 0.24, 0.15, 0.09],
    )

    industries = rng.choice(
        ["SaaS & Tech", "Financial Services", "E-Commerce", "Healthcare", "Manufacturing", "Education", "Consulting"],
        size=n_samples,
        p=[0.26, 0.16, 0.16, 0.12, 0.10, 0.10, 0.10],
    )

    regions = rng.choice(
        ["North America", "Europe", "Asia-Pacific", "India", "LATAM"],
        size=n_samples,
        p=[0.36, 0.24, 0.14, 0.18, 0.08],
    )

    last_activities = rng.choice(
        [
            "Email Opened",
            "SMS Sent",
            "Page Visited on Website",
            "Demo Requested",
            "Pricing Page Viewed",
            "Olark Chat Conversation",
            "Email Bounced",
            "Unsubscribed",
        ],
        size=n_samples,
        p=[0.28, 0.18, 0.17, 0.11, 0.10, 0.07, 0.05, 0.04],
    )

    do_not_email = rng.choice(["No", "Yes"], size=n_samples, p=[0.91, 0.09])

    # Behavioral numeric features
    total_visits = np.clip(rng.poisson(lam=4.2, size=n_samples), 0, 35)
    time_on_site_sec = np.clip(rng.gamma(shape=2.2, scale=280.0, size=n_samples), 10, 2600).round(0)
    pages_per_visit = np.clip(rng.normal(loc=2.8, scale=1.4, size=n_samples), 1.0, 12.0).round(2)
    email_open_rate = np.clip(rng.beta(a=2.2, b=3.0, size=n_samples), 0.0, 1.0).round(3)
    days_since_last_touch = np.clip(rng.exponential(scale=12.0, size=n_samples), 0, 90).round(0)
    content_downloads = rng.poisson(lam=1.1, size=n_samples)
    pricing_views = rng.poisson(lam=0.7, size=n_samples)

    # Estimated deal value (USD) based on company size
    size_value_map = {
        "1-10": (1200, 400),
        "11-50": (4500, 1200),
        "51-200": (12000, 3000),
        "201-1000": (28000, 6500),
        "1000+": (65000, 15000),
    }
    est_deal_value = np.array([
        max(500, rng.normal(*size_value_map[s])) for s in company_sizes
    ]).round(-2)

    # Compute latent conversion log-odds
    logit = -5.65
    logit += 0.0024 * time_on_site_sec
    logit += 0.14 * np.minimum(total_visits, 12)
    logit += 0.22 * pages_per_visit
    logit += 1.65 * email_open_rate
    logit -= 0.045 * days_since_last_touch
    logit += 0.35 * np.minimum(content_downloads, 5)
    logit += 0.60 * np.minimum(pricing_views, 4)

    origin_weights = {
        "Lead Add Form": 1.35,
        "Webinar": 0.75,
        "Landing Page Submission": 0.20,
        "API": -0.15,
        "Lead Import": -0.45,
    }
    source_weights = {
        "Referral": 0.85,
        "LinkedIn": 0.55,
        "Google": 0.25,
        "Organic Search": 0.20,
        "Email Campaign": 0.10,
        "Direct Traffic": -0.10,
        "Social Media": -0.35,
    }
    activity_weights = {
        "Demo Requested": 1.80,
        "Pricing Page Viewed": 1.15,
        "SMS Sent": 0.55,
        "Email Opened": 0.35,
        "Page Visited on Website": 0.05,
        "Olark Chat Conversation": -0.25,
        "Email Bounced": -1.45,
        "Unsubscribed": -1.90,
    }
    size_weights = {
        "1-10": -0.25,
        "11-50": 0.05,
        "51-200": 0.30,
        "201-1000": 0.45,
        "1000+": 0.20,
    }

    logit += np.array([origin_weights[x] for x in lead_origins])
    logit += np.array([source_weights[x] for x in lead_sources])
    logit += np.array([activity_weights[x] for x in last_activities])
    logit += np.array([size_weights[x] for x in company_sizes])
    logit += np.where(do_not_email == "Yes", -1.1, 0.0)

    # Add realistic unobserved noise
    # Nonlinear high-intent interaction: pricing page + recent touch + strong dwell time
    logit += np.where((pricing_views >= 1) & (days_since_last_touch <= 7) & (time_on_site_sec >= 500), 1.45, 0.0)
    logit += np.where((total_visits >= 6) & (email_open_rate >= 0.55), 0.90, 0.0)
    logit += rng.normal(0, 0.72, size=n_samples)

    probs = 1.0 / (1.0 + np.exp(-logit))
    converted = rng.binomial(1, probs)

    # Create created_date across a 12-month window for BI time-series charts
    start_date = np.datetime64("2025-11-01")
    random_days = rng.integers(0, 365, size=n_samples)
    created_dates = pd.to_datetime(start_date + random_days.astype("timedelta64[D]"))

    df = pd.DataFrame({
        "Lead_ID": lead_ids,
        "Created_Date": created_dates.strftime("%Y-%m-%d"),
        "Lead_Origin": lead_origins,
        "Lead_Source": lead_sources,
        "Industry": industries,
        "Company_Size": company_sizes,
        "Region": regions,
        "Last_Activity": last_activities,
        "Do_Not_Email": do_not_email,
        "Total_Visits": total_visits.astype(float),
        "Time_Spent_Seconds": time_on_site_sec.astype(float),
        "Pages_Per_Visit": pages_per_visit.astype(float),
        "Email_Open_Rate": email_open_rate.astype(float),
        "Days_Since_Last_Touch": days_since_last_touch.astype(float),
        "Content_Downloads": content_downloads.astype(float),
        "Pricing_Page_Views": pricing_views.astype(float),
        "Estimated_Deal_Value_USD": est_deal_value.astype(float),
        "Converted": converted.astype(int),
    })

    # Inject realistic CRM missingness (3% - 7%)
    for col, rate in [
        ("Lead_Source", 0.04),
        ("Industry", 0.05),
        ("Company_Size", 0.06),
        ("Total_Visits", 0.03),
        ("Pages_Per_Visit", 0.03),
        ("Email_Open_Rate", 0.05),
    ]:
        mask = rng.random(n_samples) < rate
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    output_path = os.path.join("data", "raw", "leads_raw.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = generate_leads_dataset(n_samples=10000, seed=42)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df):,} leads -> {output_path}")
    print(f"Overall Conversion Rate: {df['Converted'].mean() * 100:.2f}%")
