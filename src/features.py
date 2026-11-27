"""Custom Scikit-Learn transformers for lead scoring feature engineering."""

from sklearn.base import BaseEstimator, TransformerMixin


class LeadFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates behavioral engagement features prior to preprocessing."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        visits = df["Total_Visits"].fillna(0)
        time_sec = df["Time_Spent_Seconds"].fillna(0)
        days = df["Days_Since_Last_Touch"].fillna(14)

        df["Avg_Time_Per_Visit"] = time_sec / (visits + 1.0)
        df["High_Intent_Actions"] = (
            df["Pricing_Page_Views"].fillna(0) + df["Content_Downloads"].fillna(0)
        )
        df["Recency_Engagement_Ratio"] = df["Email_Open_Rate"].fillna(0) / (days + 1.0)
        return df
