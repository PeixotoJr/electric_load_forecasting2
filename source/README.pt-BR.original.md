# ⚡ Previsão da Curva de Carga de Energia Elétrica (Subsistema Sudeste/Centro-Oeste)

[🇺🇸 Read in English](README.en.md)

Modelagem preditiva de séries temporais horárias aplicada ao setor elétrico brasileiro, integrando **sensibilidade termodinâmica**, **sazonalidade operacional** e **variáveis macroeconômicas** para previsão de curto prazo e projeção estratégica decenal (2026–2035).

---

## 🎯 Problema de Negócio
No setor elétrico, prever a demanda de energia com precisão é crítico em dois horizontes:
1. **Operação e Comercialização (Curto Prazo):** Evitar sobrecargas em subestações e reduzir penalidades financeiras por desvios de contratação no mercado de curto prazo (PLD/CCEE).
2. **Planejamento da Expansão (Longo Prazo):** Subsidiar investimentos estruturais em infraestrutura e redes de distribuição alinhados às diretrizes do Plano Decenal de Expansão de Energia (PDE/EPE).

---

## 📊 Fontes de Dados (100% Públicas e Abertas)
A base unificada contempla **26.301 registros horários contínuos** entre **01/01/2023 e 31/12/2025**:
- **Carga Horária Real (MWmed):** Operador Nacional do Sistema Elétrico (**ONS**) — Subsistema Sudeste/Centro-Oeste (~60% da carga do SIN).
- **Dados Meteorológicos (°C):** Instituto Nacional de Meteorologia (**INMET**) — Estação A701 (Mirante de Santana/SP) como proxy térmico representativo da concentração de carga.
- **Atividade Econômica:** Banco Central do Brasil (**BCB / SGS**) — Índice de Atividade Econômica (**IBC-Br**) como prévia mensal oficial do PIB.

---

## 🛠️ Arquitetura e Engenharia de Dados
- **Governança e Limpeza:** Conversão rigorosa de fuso horário (UTC para horário local) e tratamento de lacunas via **interpolação linear temporal contínua**, preservando a dinâmica física das curvas climáticas (zero valores nulos).
- **Prevenção de Vazamento de Dados (*Zero Data Leakage*):** Divisão temporal estrita utilizando **2023–2024 para treinamento** e **2025 como validação cega**.
- **Feature Engineering com Embasamento Físico e Matemático:**
  - **Termo Quadrático (`temp_squared`):** Captura a perda de eficiência termodinâmica dos sistemas de refrigeração e a aceleração quase exponencial da demanda acima de 28°C.
  - **Inércia Térmica Predial (`temp_media_movel_6h`):** Média móvel de 6 horas que traduz o atraso de transferência de calor das paredes e estruturas de concreto para o interior das edificações.
  - **Codificação Cíclica (`sin_hora`, `cos_hora`, `sin_mes`, `cos_mes`):** Projeção trigonométrica para preservar a continuidade temporal entre 23h e 00h.
  - **Memória Autorregressiva e Calendário:** Lags de 24h e 168h (mesmo horário da semana anterior) somados a flags de dias úteis e finais de semana (`is_weekend`).

---

## 🏆 Benchmark de Algoritmos (Validação Cega em 2025)

| Modelo | Abordagem | MAPE (%) | MAE (MWmed) | RMSE (MWmed) | Tempo de Treino (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** | Ensemble (Boosting) | **2,56%** | **1.133** | **1.656** | **2,85** |
| **Regressão Linear** | Linear | 3,40% | 2.492 | 1.998 | 0,12 |
| **Random Forest** | Ensemble (Bagging) | 3,77% | 1.236 | 1.846 | 3,99 |
| **Baseline Heurístico** | Persistência (Lag 168h) | 5,14% | 2.264 | 3.027 | 0,01 |

- **Acurácia Média:** **97,44%** (MAPE de 2,56%), representando uma redução de **50,2% no erro** em relação ao baseline heurístico.
- **Desempenho em Extremos:** O *HistGradientBoosting* apresentou os menores valores em todas as métricas de erro (MAE de 1.133 MWmed e RMSE de 1.656 MWmed), superando tanto a abordagem linear — que sofreu forte penalização no erro absoluto médio (2.492 MWmed) — quanto o *Random Forest*, mantendo treinamento rápido (2,85s) e ausência de *drift* ao longo de todo o ano de teste.

![Validação do Modelo em 2025](assets/validacao_modelo_2025.png)

---

## 📈 Projeção Estratégica Decenal (2026–2035)
Ancorada na média histórica consolidada do triênio (45.334 MWmed) para neutralizar anomalias climáticas pontuais, a projeção aplica elasticidade PIB-Carga de **1,05** e fator estrutural de eletrificação/climatização (**+0,20% a.a.**) sob três cenários macroeconômicos:
- **Cenário Conservador (PIB +1,2% a.a.):** ~51.100 MWmed em 2035.
- **Cenário Referência (PIB +2,2% a.a.):** ~56.700 MWmed em 2035.
- **Cenário Otimista (PIB +3,2% a.a.):** ~62.800 MWmed em 2035.

![Projeção Estratégica Decenal](assets/projecao_decenal_2026_2035.png)

---

## 💻 Stack Tecnológica
- **Linguagem:** Python 3
- **Manipulação e Análise:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (`HistGradientBoostingRegressor`, `RandomForestRegressor`, `LinearRegression`/`Ridge`)
- **Visualização de Dados:** Matplotlib, Seaborn
- **Código-Fonte:** [📓 Acessar Jupyter Notebook Completo](notebooks/electric_load_forecasting.ipynb)

---

## 👩‍💻 Autora
**Vanessa Batista Fabri**  
Analista de Dados | Ciência de Dados & Automação  
[LinkedIn](https://www.linkedin.com/in/vanessafabri/) | [GitHub](https://github.com/vanessabfabri)
