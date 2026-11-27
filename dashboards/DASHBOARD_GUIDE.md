# Power BI & Tableau Dashboard Build Guide

This folder contains everything needed to build the interactive executive dashboards in **Power BI Desktop** and **Tableau Public** using the pre-generated outputs in `data/processed/`.

## Data Sources
Load these three CSV files into your BI tool:
1. `data/processed/scored_leads.csv` — Primary fact table (`10,000` scored leads with probabilities, tiers, and weighted pipeline value).
2. `data/processed/feature_importance.csv` — Permutation ROC-AUC feature importance rankings.
3. `data/processed/model_comparison.csv` — Cross-validation & test benchmark metrics across models.

---

## Option A: Power BI Desktop Setup (15 Minutes)
1. Open **Power BI Desktop** -> **Get Data** -> **Text/CSV** and import the 3 CSV files above.
2. Go to **View -> Themes -> Browse for themes** and import `dashboards/powerbi_theme.json`.
3. Create a **Measures Table** (`Enter Data` -> name it `_Measures`) and paste the formulas from `dashboards/powerbi_dax_measures.dax`.
4. Build a clean **1-Page Executive Layout**:
   * **Top Row (5 KPI Cards):** `Total Leads`, `Hot Leads`, `Hot Tier Conversion Rate %` (84.3%), `Expected Weighted Pipeline ($)`, and `Conversion Lift (Hot vs Overall)` (2.33x).
   * **Left Slicers:** `Lead_Tier`, `Region`, `Industry`, `Company_Size`.
   * **Middle Left (Donut Chart):** Lead Volume by `Lead_Tier` (Color mapping: Hot = `#16A34A`, Warm = `#F59E0B`, Cold = `#64748B`).
   * **Middle Right (Clustered Bar Chart):** Top Conversion Drivers from `feature_importance.csv` (`Feature` vs `Importance_Mean`).
   * **Bottom Left (Line & Clustered Column Chart):** Monthly Leads & Average `Lead_Score` trend by `Created_Date`.
   * **Bottom Right (Actionable Sales Priority Table):** `Lead_ID`, `Industry`, `Company_Size`, `Last_Activity`, `Lead_Score`, `Lead_Tier`, `Expected_Pipeline_Value_USD` — sorted descending by `Lead_Score` with conditional formatting data bars.
5. Save as `dashboards/lead_scoring_dashboard.pbix` and export a high-res screenshot to `dashboards/screenshots/powerbi_preview.png`.

---

## Option B: Tableau Public Setup (10 Minutes)
1. Open **Tableau Public** and connect to `data/processed/scored_leads.csv`.
2. Create 4 worksheets:
   * **Sheet 1 (KPI Banner):** Distinct count of `Lead_ID`, Count of Hot Leads, Avg `Lead_Score`, Sum of `Expected_Pipeline_Value_USD`.
   * **Sheet 2 (Tier Conversion Matrix):** `Lead_Tier` on Columns, `AVG(Converted)` on Rows, colored by `Lead_Tier`.
   * **Sheet 3 (Channel Effectiveness):** `Lead_Source` vs `AVG(Lead_Score)` and `SUM(Expected_Pipeline_Value_USD)`.
   * **Sheet 4 (Sales Queue Table):** Filtered to `Lead_Tier = "Hot"`, sorted by `Lead_Score DESC`.
3. Combine all 4 sheets onto a `1366 x 768` Dashboard with interactive **Use as Filter** enabled on `Lead_Tier` and `Region`.
4. Publish to Tableau Public and paste your live link into the `README.md`!
