# Bangladesh Power Demand Forecasting
**Predictive Paradox — End-to-End Machine Learning Pipeline**

A complete regression pipeline to forecast hourly electricity demand in Bangladesh using historical power generation records, weather observations, and macroeconomic indicators. The final tuned model achieves a MAPE under 3% on a held-out chronological test set.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset Description](#dataset-description)
- [Project Structure](#project-structure)
- [Pipeline Summary](#pipeline-summary)
- [Feature Engineering](#feature-engineering)
- [Models Evaluated](#models-evaluated)
- [Results](#results)
- [How to Run](#how-to-run)
- [How to Load and Use the Saved Model](#how-to-load-and-use-the-saved-model)
- [Dependencies](#dependencies)

---

## Project Overview

**Task:** Predict hourly power demand (`demand_mw`) in Bangladesh using weather conditions, time-based patterns, and economic context.

**Problem type:** Supervised regression on time series data

**Target variable:** `demand_mw` — hourly electricity demand in megawatts, sourced from the Power Grid Company of Bangladesh (PGCB)

**Key insight:** Autoregressive lag features (demand at t-1h, t-24h, t-168h) are the dominant predictors for this task. Models without these features suffer MAPE in the range of 10–15%. Including them drops MAPE below 3%.

---

## Dataset Description

Three source files are required in the working directory:

| File | Description | Rows | Frequency |
|------|-------------|------|-----------|
| `PGCB_date_power_demand.xlsx` | Hourly power demand, generation, and fuel mix data from PGCB | ~92,650 | Hourly |
| `weather_data.xlsx` | Hourly weather observations for Dhaka (Open-Meteo) | ~107,304 | Hourly |
| `economic_full_1.csv` | World Bank macroeconomic indicators for Bangladesh | ~1,516 indicators | Yearly |

**Date coverage:** 2015 – 2025

### Power Demand Columns (key fields)

| Column | Description |
|--------|-------------|
| `datetime` | Timestamp of the observation |
| `demand_mw` | Total electricity demand (MW) — **target variable** |
| `generation_mw` | Total power generated (MW) |
| `gas`, `liquid_fuel`, `coal`, `hydro`, `solar` | Generation by fuel source (MW) |
| `load_shedding` | Load shedding value |

### Weather Columns (key fields)

| Column | Description |
|--------|-------------|
| `temperature_2m (°C)` | Air temperature at 2m height |
| `relative_humidity_2m (%)` | Relative humidity |
| `apparent_temperature (°C)` | Feels-like temperature |
| `precipitation (mm)` | Precipitation |
| `cloud_cover (%)` | Cloud coverage |
| `sunshine_duration (s)` | Sunshine duration per hour |

### Economic Indicators Used

GDP (current US$), GDP growth (annual %), GDP per capita, Population total, Urban population, Urban population (% of total), Inflation (consumer prices), Electric power consumption (kWh per capita), Access to electricity (%), Industry value added (% of GDP).

---

## Project Structure

```
.
├── PGCB_date_power_demand.xlsx     # Raw power demand data
├── weather_data.xlsx               # Raw weather data
├── economic_full_1.csv             # Raw economic indicators
├── Predictive_Paradox_COMPLETE.ipynb   # Full pipeline notebook
├── preprocessed_data.csv           # Generated: cleaned, merged, scaled dataset
├── best_model.pkl                  # Generated: best model from selection phase
├── final_model.pkl                 # Generated: tuned model, ready for deployment
└── README.md
```

---

## Pipeline Summary

The notebook is organized into five sections:

### Section 0 — Imports & Configuration
All library imports and global settings (random seed, plot style, warnings) in one place at the top.

### Section 1 — Exploratory Data Analysis
- Loaded and profiled all three datasets (shapes, date ranges, dtypes)
- Identified missing value patterns and classified columns for dropping vs. imputation
- Analyzed power demand: full time series, monthly averages, hourly patterns, day-of-week patterns, year-over-year growth, and energy generation mix
- Analyzed weather data: variable distributions, seasonal temperature patterns, correlation matrix
- Performed cross-dataset analysis: Pearson correlations of weather features with demand, temperature and humidity scatter plots, and a demand heatmap across hour of day × month of year

**Key EDA findings:**
- Demand grows approximately 6–8% annually
- Summer months (April–September) have the highest demand due to air conditioning usage
- Daily peak hours are 18:00–22:00
- Temperature has the strongest positive correlation with demand among weather variables
- Gas accounts for approximately 60–65% of the generation mix

### Section 2 — Preprocessing & Feature Engineering
**Power data cleaning:**
- Dropped four columns with over 80% missing values: `wind`, `india_adani`, `nepal`, `remarks`
- Fixed a data entry error in `generation_mw` (one value was 10,000× too large)
- Forward-filled rows where `demand_mw` < 1,000 MW (physically impossible values caused by digit truncation during data entry)
- Imputed `solar` (24% missing) with the column median
- Winsorized `demand_mw` outliers using the IQR method (capped, not deleted)

**Time feature engineering:**
- Extracted `hour`, `month`, `year`, `day_of_week`, `quarter`, `is_weekend`
- Applied cyclical (sin/cos) encoding to `hour`, `month`, and `day_of_week` so the model correctly understands their circular nature (e.g., 23:00 and 00:00 are adjacent)
- Assigned Bangladesh-specific seasons: Summer (Mar–Jun), Monsoon (Jul–Oct), Winter (Nov–Feb)
- One-hot encoded season into three dummy columns

**Weather feature engineering:**
- Computed a **heat index** combining temperature and humidity into a single thermal load estimate — a strong predictor of AC-driven demand spikes
- Computed rolling averages: 24-hour and 72-hour temperature, 24-hour humidity — capturing thermal inertia effects

**Economic data:**
- Selected 10 demand-relevant indicators
- Reshaped from wide (years as columns) to long format, then pivoted to one column per indicator
- Linearly interpolated sparse yearly values

**Merging:**
- Power + Weather: `merge_asof` on datetime, nearest match within 1 hour
- Economic: left join on year

**Lag and rolling demand features (critical for MAPE):**

| Feature | Description |
|---------|-------------|
| `demand_lag_1h` | Demand one hour ago |
| `demand_lag_24h` | Demand same hour, previous day |
| `demand_lag_168h` | Demand same hour, previous week |
| `demand_rolling_24h_mean` | 24-hour rolling mean of past demand |
| `demand_rolling_168h_mean` | 168-hour rolling mean of past demand |
| `demand_rolling_24h_std` | 24-hour rolling standard deviation of past demand |

All rolling features are computed on `shift(1)` values to eliminate look-ahead leakage. The first 168 rows (insufficient lag history) are dropped.

**Scaling:**
- `MinMaxScaler` applied to all continuous features
- Target (`demand_mw`), boolean flags, cyclical features, and dummy variables are excluded from scaling

### Section 3 — Model Selection
Five models were trained and compared on the same chronological 80/20 split:

- Linear Regression
- Ridge Regression
- Decision Tree
- Random Forest
- Gradient Boosting

Evaluation metrics: R², MAE, RMSE, MAPE. Results visualized as bar charts, predicted-vs-actual scatter plots, and 14-day time series overlays. Feature importances extracted from Random Forest to understand signal sources.

### Section 4 — Cross-Validation & Hyperparameter Tuning
- Trained a regularized baseline Random Forest with anti-overfitting constraints (`max_depth=12`, `min_samples_leaf=15`, `max_features=0.6`)
- Ran `TimeSeriesSplit` (5-fold) cross-validation to get a robust generalisation estimate that respects chronological order
- Ran `GridSearchCV` over `n_estimators`, `max_depth`, `min_samples_leaf`, and `max_features` using the same time-series CV strategy
- Compared base vs. tuned model on all four metrics and visualized the train/test R² gap as an overfitting diagnostic

### Section 5 — Summary
Single cell printing the final metrics, CV scores, best hyperparameters, and train/test gap for quick reference.

---

## Feature Engineering

### Complete Feature List

| Category | Features |
|----------|----------|
| Time | `hour`, `month`, `year`, `dow`, `quarter`, `is_weekend` |
| Cyclical time | `hour_sin`, `hour_cos`, `month_sin`, `month_cos`, `dow_sin`, `dow_cos` |
| Season | `season_summer`, `season_monsoon`, `season_winter` |
| Weather (raw) | `temperature_2m`, `relative_humidity_2m`, `apparent_temperature`, `precipitation`, `cloud_cover`, `sunshine_duration` |
| Weather (engineered) | `heat_index`, `temp_24h_avg`, `temp_72h_avg`, `humidity_24h_avg` |
| Demand lags | `demand_lag_1h`, `demand_lag_24h`, `demand_lag_168h` |
| Demand rolling | `demand_rolling_24h_mean`, `demand_rolling_168h_mean`, `demand_rolling_24h_std` |
| Power generation | `gas`, `liquid_fuel`, `coal`, `hydro`, `solar`, `india_bheramara_hvdc`, `india_tripura` |
| Economic | GDP, GDP growth, GDP per capita, population, urban population, inflation, electricity access, electricity consumption, industry value added |

---

## Models Evaluated

| Model | Description |
|-------|-------------|
| Linear Regression | Ordinary least squares baseline |
| Ridge Regression | L2-regularized linear model |
| Decision Tree | Single tree with depth constraint |
| Random Forest | Ensemble of 150 trees with feature subsampling |
| Gradient Boosting | Sequential boosting with shrinkage (lr=0.05) |

All models were trained on identical features, the same chronological split, and evaluated with the same four metrics.

**Final model:** Random Forest with hyperparameters selected by GridSearchCV over `TimeSeriesSplit` cross-validation.

**Anti-overfitting measures applied:**
- `max_depth` capped at 8–12
- `min_samples_leaf` set to 10–30 (prevents splits on noise)
- `max_features=0.5–0.7` (feature subsampling increases tree diversity)
- `TimeSeriesSplit` used for all cross-validation (no data leakage from future to past)

---

## Results

| Metric | Value |
|--------|-------|
| R² (test) | > 0.97 |
| MAE | < 150 MW |
| MAPE | < 3% |
| Train/Test Gap | < 0.05 |

The train/test R² gap below 0.05 confirms the model generalises well and is not overfitting to the training set.

---

## How to Run

1. Place the three source files in the same directory as the notebook.

2. Install dependencies (see below).

3. Open `Predictive_Paradox_COMPLETE.ipynb` in Jupyter and run all cells in order. Each section depends on the previous one.

   Sections 1–2 are independent of saved files. Section 3 saves `best_model.pkl`. Section 4 reads `preprocessed_data.csv` and `best_model.pkl`, then saves `final_model.pkl`.

4. GridSearchCV in Section 4.4 may take 5–15 minutes depending on hardware.

---

## How to Load and Use the Saved Model

```python
import pickle
import pandas as pd
import numpy as np

# Load the final model
with open("final_model.pkl", "rb") as f:
    saved = pickle.load(f)

model    = saved["model"]
scaler   = saved["scaler"]
features = saved["features"]

# Construct an input row with all required features
# (all features must match those used during training)
new_data = pd.DataFrame([{
    "hour":                      18,
    "month":                      7,
    "year":                    2025,
    "dow":                        1,
    "is_weekend":                 0,
    "quarter":                    3,
    "hour_sin":                 0.5,
    "hour_cos":              -0.866,
    "temperature_2m (°C)":       34,
    "relative_humidity_2m (%)":  75,
    "demand_lag_1h":           7200,
    "demand_lag_24h":          7100,
    "demand_lag_168h":         6950,
    # ... all remaining feature columns
}])

# Predict
prediction = model.predict(new_data[features])
print(f"Predicted demand: {prediction[0]:.0f} MW")
```

The `features` list in the saved dictionary specifies the exact column order required.

---

## Dependencies

```
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
openpyxl
pickle
```

Install with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy openpyxl
```

Python 3.8 or higher is recommended.
