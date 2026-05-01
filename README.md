# MediCast-ER Forecasting 🏥

AI-powered Hospital ER bed demand forecasting dashboard built with Streamlit.  
Predicts future bed requirements using an ensemble of 5 time-series models.

---

## 📂 Dataset
- **Source:** Hospital ER Data
- **Records:** 9,216 patient visits
- **Features:** Admission date, wait time, department referral, satisfaction score, admission flag, demographics

---

## 🔬 Project Workflow

### Phase 1 — Exploratory Data Analysis (EDA)
- Loaded & inspected 9,216 rows × 12 columns
- Found missing values in `Department Referral` (58%) and `Satisfaction Score` (72%)
- Analyzed patient demographics: age, gender, race
- Visualized hourly & weekly arrival patterns
- Identified **peak hours** and **busiest days**

### Phase 2 — Data Preprocessing & Feature Engineering
- Parsed datetime column
- Filled missing `Department Referral` → `"Walk-in / Unknown"`
- Filled missing `Satisfaction Score` → median
- Engineered features: `hour`, `weekday`, `month`, `date`
- Aggregated daily: beds needed, total visits, avg wait time, avg satisfaction

### Phase 3 — Stationarity & Time Series Decomposition
- Applied **ADF Test** to check stationarity
- Decomposed series into **Trend + Seasonality + Residual**
- Confirmed weekly seasonality (period = 7 days)

### Phase 4 — Model Training & Hyperparameter Tuning

| Model | Details |
|-------|---------|
| **ARIMA** | Baseline autoregressive model |
| **SARIMA** | ARIMA + Seasonal component, order=(2,1,2), seasonal=(1,1,1,7) |
| **Holt-Winters** | Additive trend + additive seasonal, period=7 |
| **XGBoost** | 14 lag features + rolling means, hypertuned via GridSearch |
| **Prophet** | Weekly + yearly seasonality, tuned changepoint scale |
| **⭐ Ensemble** | Average of all models |

### Phase 5 — Evaluation
- Metrics: **MAE, RMSE, MAPE**
- Train/test split: last 30 days as test set
- Model comparison chart (grouped bar)

### Phase 6 — Streamlit Dashboard
- Predict beds for any future date & hour
- 30-day forecast with confidence intervals
- Time-series decomposition chart
- Hourly bed usage + busy hours heatmap
- Department load & patient demographics

---

## 🚀 Quick Start
```bash
git clone https://github.com/tanisha280305/MediCast-ER-Forecasting
cd MediCast-ER-Forecasting
pip install -r requirements.txt
streamlit run app.py
```

## 📦 Tech Stack
| Component | Technology |
|-----------|------------|
| UI | Streamlit |
| Forecasting | ARIMA, SARIMA, Holt-Winters, XGBoost, Prophet |
| Visualization | Plotly, Seaborn, Matplotlib |
| Data | Hospital ER Dataset (9,216 records) |
| Python | 3.10+ |

## ⚠️ Disclaimer
For planning purposes only. Not for clinical decision-making.
