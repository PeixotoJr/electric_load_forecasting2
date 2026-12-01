# Electric Load Curve Forecasting & 10-Year Projection

**PROJECT DETAILS:** [🇺🇸 English](README.en.md) | [🇧🇷 Português](README.pt-BR.md) | [📓 Code / Notebook](notebooks/electric_load_forecasting.ipynb)

End-to-end hourly time-series predictive modeling and 10-year strategic demand projection (2026–2035) for Brazil's Southeast/Central-West power subsystem, integrating thermodynamic sensitivity and macroeconomic indicators.

## Highlights
- **97.44% mean accuracy** (2.56% MAPE) with `HistGradientBoosting` on unseen 2025 test data
- **50.2% error reduction** compared to the weekly persistence heuristic baseline
- **26,301 continuous hourly records** unified from public open data (ONS, INMET, and Central Bank of Brazil)
- **Physics-informed feature engineering** (quadratic temperature for AC efficiency loss, 6h rolling average for building thermal inertia, and cyclical trigonometric encoding)
- **10-year strategic demand scenarios (2026–2035)** aligned with Brazil's Ten-Year Energy Expansion Plan (PDE/EPE) using IBC-Br/GDP elasticity

## Model Validation & Key Visuals
To validate operational reliability, the champion model was evaluated across the entire unseen year of 2025 (tracking seasonal transitions with zero drift) as well as hourly peak intervals during critical summer heatwaves:

![Model Validation 2025](assets/validacao_modelo_2025.png)

Long-term demand scenarios projected from 2026 to 2035 across conservative (+1.2% GDP), reference (+2.2% GDP), and optimistic (+3.2% GDP) macroeconomic trajectories:

![10-Year Strategic Projection](assets/projecao_decenal_2026_2035.png)

## Author
**Vanessa Batista Fabri**  
Data Analytics Portfolio Project  
📌 **LinkedIn:** [linkedin.com/in/vanessafabri](https://www.linkedin.com/in/vanessafabri)  
📌 **GitHub:** [github.com/vanessabfabri](https://github.com/vanessabfabri)
