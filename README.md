# Explaining a Model and Checking Its Errors

Workora Data Science Internship — **Task 6 of 7**  
Built with **Python, pandas, Matplotlib, scikit-learn, and SHAP** by **Ritesh Kumar Singh** (B.Tech CSE - Data Science, Technocrats Institute of Technology, Bhopal).

## Overview
Audits the Task 3 food delivery time Linear Regression model (4.80 min test MAE) before deployment using permutation importance, SHAP `LinearExplainer` values, subgroup error tables, and an analysis of the 20 largest errors.

## Key Findings
- **Top Features (Permutation Importance):** `distance_km` (+2.35 min MAE) and `dist_x_traffic` (+2.13 min MAE), followed by `items` (+0.67 min), `zone` (+0.57 min), and `weather` (+0.42 min).
- **SHAP Base Value:** **30.76 minutes** (`base + pushes = prediction` across all 400 test deliveries).
- **Worst-Performing Groups:**
  - Weather: **`Heavy rain`** — **10.21 min MAE** (28 deliveries)
  - Zone: **`Old City`** — **7.78 min MAE** (74 deliveries)
  - Time of day: **`evening (18-21)`** — **5.13 min MAE** (156 deliveries)
- **Top 20 Errors (≥ 13.1 min):** 60% are in **Old City** (vs. 18% of test rows) and 50% are in **Heavy rain** (vs. 7% of test rows), split evenly (10 slower, 10 faster than predicted).
- **Guardrail:** This model must **not** be used to automatically penalize or fire delivery riders for late deliveries.

## Files
- `Task_6_Explaining_Model_and_Errors_Ritesh.ipynb` — Complete notebook with permutation importance, SHAP charts, subgroup tables, top-20 error audit, and verification checks.
- `ds_delivery_times_v1.csv` — Delivery dataset (2,000 rows).
