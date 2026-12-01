# ⚡ Electric Load Curve Forecasting (Southeast/Central-West Subsystem)

[🇧🇷 Leia em Português](README.pt-BR.md)

Hourly time-series predictive modeling applied to the Brazilian power sector, integrating **thermodynamic sensitivity**, **operational seasonality**, and **macroeconomic indicators** for short-term load forecasting and 10-year strategic demand projection (2026–2035).

---

## 🎯 Business Context
In power utilities and energy trading, accurate load forecasting drives critical value across two horizons:
1. **Grid Operations & Energy Trading (Short-Term):** Preventing substation overloads and minimizing financial penalties from energy contracting deviations in the spot market (PLD/CCEE).
2. **Grid Expansion Planning (Long-Term):** Providing quantitative support for infrastructure CapEx and network reinforcement aligned with Brazil's Ten-Year Energy Expansion Plan (PDE/EPE).

---

## 📊 Data Sources (100% Open Public Data)
The unified dataset comprises **26,301 continuous hourly observations** from **January 1, 2023, to December 31, 2025**:
- **Actual Hourly Load (MWavg):** National Electric System Operator (**ONS**) — Southeast/Central-West Subsystem (~60% of Brazil's National Interconnected System load).
- **Weather Data (°C):** National Institute of Meteorology (**INMET**) — Weather Station A701 (Mirante de Santana, São Paulo) as the primary thermal proxy.
- **Economic Activity:** Central Bank of Brazil (**BCB**) — Economic Activity Index (**IBC-Br**) serving as the official monthly GDP proxy.

---

## 🛠️ Data Architecture & Feature Engineering
- **Data Governance & Preprocessing:** Strict timezone alignment (UTC to local time) and missing-value imputation via **continuous temporal linear interpolation**, preserving physical continuity across thermal curves (zero missing values).
- **Zero Data Leakage:** Strict chronological split using **2023–2024 for training** and **2025 as an unseen blind validation set**.
- **Physics-Informed Feature Engineering:**
  - **Quadratic Temperature (`temp_squared`):** Captures air-conditioning thermodynamic efficiency loss and exponential cooling demand above 28°C.
  - **Building Thermal Inertia (`temp_media_movel_6h`):** A 6-hour rolling average modeling the heat-transfer lag of concrete structures before indoor cooling systems are triggered.
  - **Cyclical Trigonometric Encoding (`sin_hora`, `cos_hora`, `sin_mes`, `cos_mes`):** Preserves circular temporal continuity between 23:00 and 00:00.
  - **Autoregressive Lags & Calendar:** 24h and 168h lags (same hour/day of the previous week) combined with business day and weekend indicators (`is_weekend`).

---

## 🏆 Model Benchmark (2025 Blind Validation Set)

| Model | Approach | MAPE (%) | MAE (MWavg) | RMSE (MWavg) | Training Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** | Ensemble (Boosting) | **2.56%** | **1,133** | **1,656** | **2.85** |
| **Linear Regression** | Linear | 3.40% | 2,492 | 1,998 | 0.12 |
| **Random Forest** | Ensemble (Bagging) | 3.77% | 1,236 | 1,846 | 3.99 |
| **Heuristic Baseline** | Persistence (Lag 168h) | 5.14% | 2,264 | 3,027 | 0.01 |

- **Mean Accuracy:** **97.44%** (2.56% MAPE), achieving a **50.2% error reduction** over the heuristic baseline.
- **Peak Reliability:** *HistGradientBoosting* achieved the lowest error across all metrics (1,133 MWavg MAE and 1,656 MWavg RMSE), outperforming both Linear Regression — which suffered high absolute error penalties (2,492 MWavg MAE) — and *Random Forest*, while maintaining fast training (2.85s) and zero drift throughout the entire test year.

![2025 Model Validation](assets/validacao_modelo_2025.png)

---

## 📈 10-Year Strategic Projection (2026–2035)
Anchored to the 3-year consolidated baseline average (45,334 MWavg) to neutralize single-year weather anomalies, the long-term projection applies a **1.05 GDP-to-Load elasticity** and a **+0.20% annual structural electrification/cooling factor** across three macroeconomic scenarios:
- **Conservative Scenario (GDP +1.2% p.a.):** ~51,100 MWavg by 2035.
- **Reference Scenario (GDP +2.2% p.a.):** ~56,700 MWavg by 2035.
- **Optimistic Scenario (GDP +3.2% p.a.):** ~62,800 MWavg by 2035.

![10-Year Strategic Projection](assets/projecao_decenal_2026_2035.png)

---

## 💻 Tech Stack
- **Language:** Python 3
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (`HistGradientBoostingRegressor`, `RandomForestRegressor`, `LinearRegression`/`Ridge`)
- **Data Visualization:** Matplotlib, Seaborn
- **Source Code:** [📓 View Jupyter Notebook (Portuguese)](notebooks/electric_load_forecasting.ipynb)

---

## 👩‍💻 Author
**Vanessa Batista Fabri**  
Data Analyst | Data Science & Process Automation  
[LinkedIn](https://www.linkedin.com/in/vanessafabri/) | [GitHub](https://github.com/vanessabfabri)
