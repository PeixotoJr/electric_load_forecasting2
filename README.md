# ⚡ Previsão Regional de Carga Elétrica — Brasil (ONS · INMET · BCB)

Pipeline Python modular para previsão **horária** da carga de energia elétrica dos subsistemas do SIN e do **Brasil agregado**, com **Prophet**, **SARIMAX**, **HistGradientBoosting** (campeão do projeto original, agora seguro por horizonte) e baselines de persistência. Inclui integração meteorológica com **40 estações automáticas do INMET**, validação temporal com múltiplas origens, auditoria de vazamento de dados, relatórios Excel/PNG e uma CLI única.

> Evolução do notebook `source/electric_load_forecasting.ipynb` (preservado sem alterações). O que foi mantido, corrigido e substituído está em [`reports/audit/original_project_audit.md`](reports/audit/original_project_audit.md).

---

## Sumário

1. [Objetivos](#1-objetivos) · 2. [Arquitetura](#2-arquitetura) · 3. [Fontes de dados](#3-fontes-de-dados) · 4. [Regionalização](#4-metodologia-de-regionalização) · 5. [Estações meteorológicas](#5-metodologia-das-estações-meteorológicas) · 6. [Modelos](#6-modelos) · 7. [Validação](#7-validação) · 8. [Métricas](#8-métricas) · 9. [Instalação](#9-instalação) · 10. [Configuração](#10-configuração) · 11. [CLI](#11-cli) · 12. [Geração de previsões](#12-geração-de-previsões) · 13. [Relatórios](#13-relatórios) · 14. [Testes](#14-testes) · 15. [Solução de problemas](#15-solução-de-problemas) · 16. [Limitações](#16-limitações)

---

## 1. Objetivos

- Prever a carga horária (MWmed) de **Norte, Nordeste, Sudeste/Centro-Oeste, Sul** e **Brasil** para 24 h, 48 h, 7 dias, 30 dias e 90 dias.
- Medir de forma honesta se Prophet e SARIMAX superam baselines simples, separando o desempenho **com clima perfeito (oráculo)** do desempenho **com a informação disponível na origem**.
- Escolher um **modelo campeão por região** com base em várias origens de previsão, não em um único período.
- Preservar a projeção estratégica decenal (2026–2035) do projeto original.

## 2. Arquitetura

```text
electric_load_forecasting/
├── config/            config.yaml · config.synthetic.yaml · regions.yaml · stations.csv
├── source/            notebook e READMEs originais (intocados) + SHA256SUMS
├── src/
│   ├── main.py        CLI (python -m src.main --task ...)
│   ├── tasks.py       orquestração das tarefas
│   ├── config.py      leitura de YAML com herança (extends) e caminhos
│   ├── data/          ons.py · inmet.py · bcb.py · download.py · synthetic.py · pipeline.py
│   ├── preprocessing/ cleaning.py · regionalization.py · time_features.py
│   ├── features/      engineering.py (features sem vazamento) · weather.py (cenários de clima)
│   ├── models/        base.py · baseline.py · gbm_model.py · prophet_model.py · sarimax_model.py · model_selection.py
│   ├── validation/    backtesting.py · metrics.py
│   ├── forecasting/   regional_forecast.py · brazil_forecast.py · long_term.py
│   ├── visualization/ plots.py
│   ├── reporting/     excel_report.py
│   └── utils/         logging_utils.py · file_utils.py · date_utils.py
├── data/              raw/ → processed/ → features/ → forecasts/  (+ cache/)
├── models/            baseline/ · gbm/ · prophet/ · sarimax/  (.pkl + metadados .json)
├── reports/           audit/ · figures/ · tables/ · metrics/ · forecasts/ · forecasting_results.xlsx
└── tests/             pytest (offline, dados sintéticos)
```

Fluxo: `download → preprocessing → features → backtesting (validação + teste, seleção do campeão) → train (modelos finais persistidos) → forecast → report`.

## 3. Fontes de dados

| Fonte | Conteúdo | Endpoint |
|---|---|---|
| **ONS** — Curva de Carga Horária | Carga horária (MWmed) por subsistema, horário de Brasília | `ons-aws-prod-opendata.s3.amazonaws.com/dataset/curva-carga-ho/CURVA_CARGA_{ano}.csv` |
| **INMET** — Dados históricos | ZIP anual com um CSV por estação automática (UTC, `-9999` = ausente) | `portal.inmet.gov.br/uploads/dadoshistoricos/{ano}.zip` |
| **BCB / SGS** — IBC-Br (série 24364, dessazonalizada) | Índice mensal de atividade econômica | `api.bcb.gov.br/dados/serie/bcdata.sgs.24364/dados` |

**Convenção de tempo:** timestamps tz-naive em horário de Brasília (`America/Sao_Paulo`, convenção do ONS). O INMET é convertido de UTC na ingestão. Como o Brasil não tem horário de verão desde 2019, o offset é fixo (UTC−3), e `assert_fixed_offset` interrompe o pipeline se um período com horário de verão for carregado.

O projeto **não embute valores** de séries oficiais. Se o IBC-Br não puder ser baixado nem estiver em cache, as features econômicas são desativadas e isso é registrado no log.

## 4. Metodologia de regionalização

**Constatação:** o dataset horário do ONS é publicado por **subsistema elétrico** (N, NE, SE/CO, S), não por macrorregião geográfica (ver `reports/tables/ons_geography_audit.csv`). As fronteiras não coincidem:

| Série modelada | Subsistema ONS | Estados (convenção ONS) | Diferença em relação à macrorregião |
|---|---|---|---|
| `NOR` Norte | N | AM, PA, AP, TO, **MA** (+RR quando interligado) | inclui MA (Nordeste geográfico); exclui RO e AC |
| `NE` Nordeste | NE | BA, PE, CE, RN, PB, AL, SE, PI | exclui MA |
| `SECO` Sudeste/Centro-Oeste | SE | SP, RJ, MG, ES, DF, GO, MT, MS, **RO, AC** | SE e CO são um único subsistema |
| `SUL` Sul | S | RS, SC, PR | — |
| `BRA` Brasil | soma dos 4 | SIN | aditivo por construção (verificado: diferença máxima = 0) |

**Decisões:**

- **Sudeste e Centro-Oeste não são separados.** Não há série horária oficial que permita isso, e uma divisão artificial produziria números sem base empírica. Pedidos `--region SE` ou `--region CO` retornam um erro explicativo.
- Existe um mecanismo **opcional e desligado** de proxy (`proxy_split` em `config/regions.yaml`) que divide SE/CO com participações constantes. Ele **exige** participações numéricas e uma fonte citável (por exemplo, consumo por região no Anuário Estatístico da EPE). Quando ativado, as séries saem rotuladas como *proxy*. Limitação: participações constantes ignoram diferenças de perfil horário e sazonal entre SE e CO.
- **Brasil = soma das previsões regionais** (campeões de cada região). Uma previsão nacional direta também é gerada e comparada (`Forecast_Brasil_Coherence`, `National_Agg_vs_Direct`).

## 5. Metodologia das estações meteorológicas

**Seleção (40 estações, `config/stations.csv`).** Os metadados (código, coordenadas, altitude, início de operação, situação) foram obtidos da **API oficial de estações do INMET** (`apitempo.inmet.gov.br/estacoes/T`) em 01/12/2026. Nenhum código foi inventado. Os critérios foram centros de carga (capitais e regiões metropolitanas), polos industriais e agroindustriais, diversidade climática (litoral × interior × altitude) e histórico longo (a maioria opera desde os anos 2000).

| Macrorregião | Estações | Observações |
|---|---:|---|
| Norte (geográfico) | 8 | Boa Vista com peso 0 (sistema historicamente isolado; "Pane" na API). Porto Velho e Rio Branco alimentam a zona SECO |
| Nordeste (geográfico) | 12 | São Luís e Imperatriz (MA) alimentam a zona NOR. **Fortaleza não consta da lista atual da API**, uma lacuna relevante para o NE, documentada |
| Centro-Oeste | 6 | Brasília, Goiânia, Cuiabá, Campo Grande, Rondonópolis, Dourados |
| Sudeste | 8 | A701 (estação original), Interlagos, 2 no RJ, BH, Vitória, Uberlândia, Juiz de Fora |
| Sul | 6 | Porto Alegre, Curitiba, Florianópolis, Maringá, Passo Fundo, Santa Maria |

Cada estação tem `region` (macrorregião geográfica) **e** `load_zone` (o subsistema cuja carga ela representa).

**Agregação regional** (`weather_aggregation.method`):

- `mean`: média simples das estações ativas.
- `weighted` (padrão): pesos a priori por estação (coluna `weight`, maiores para centros de carga). São **heurísticas declaradas**, não participações medidas.
- `load_correlation`: peso a priori × (0,25 + |correlação diária temperatura × carga|), estimado **só no período de treino**.

Os pesos são renormalizados **hora a hora** sobre as estações disponíveis. Além das médias regionais, o pipeline produz dispersão térmica (`temp_std`) e extremos entre estações (`temp_station_max/min`), além do número de estações ativas por hora.

**Qualidade:** sentinela `-9999` → NaN; faixas físicas válidas; duplicatas; picos; interpolação de no máximo 3 h; exclusão de estação-ano com cobertura de temperatura < 70%; índice de confiabilidade por estação-ano. O relatório fica em `reports/meteorological_data_quality.csv`. Lacunas que restam na série regional são interpoladas até 6 h e, acima disso, preenchidas por climatologia do treino com a flag `weather_imputed`.

## 6. Modelos

| Modelo | Módulo | Estrutura |
|---|---|---|
| Persistência 24 h / 168 h | `models/baseline.py` | Ingênuo sazonal (repete o último dia/semana observado); intervalos por quantis empíricos dos resíduos × √k |
| **HistGradientBoosting** | `models/gbm_model.py` | Modelo do projeto original, agora **direto por horizonte**: um modelo por faixa *H* ∈ {24, 48, 168, 720} usando só lags ≥ *H*. Intervalos por modelos de quantil (5% e 95%) |
| **Prophet** | `models/prophet_model.py` | Tendência linear, **sazonalidade diária condicional** (dia útil × não útil), semanal, anual, feriados nacionais + estaduais, regressores (temperatura, CDD, temp², umidade, interações CDD × tarde/dia útil, HDD × noite) |
| **SARIMAX** | `models/sarimax_model.py` | Período sazonal de 24 h; padrão semanal via dummies de calendário + termos de Fourier semanais; exógenos meteorológicos padronizados; janela de treino móvel (8 semanas); ordem escolhida por AIC/BIC entre candidatos; diagnóstico Ljung-Box |

**Por que não um SARIMA com sazonalidade de 168 h?** Em dados horários isso é computacionalmente inviável. O padrão semanal entra pelos exógenos, como recomendado na literatura para cargas horárias.

**Clima no horizonte de previsão** (`features/weather.py`):

- `oracle`: clima observado, usado **só** em avaliação retrospectiva e rotulado como condicional.
- `climatology`: climatologia (semana do ano × hora) do histórico anterior à origem + anomalia das últimas 24 h com decaimento exponencial (τ = 72 h). É o **padrão operacional**, rotulado `scenario_climatology`.
- `file`: previsão meteorológica externa (por exemplo, NWP) em CSV `timestamp, zone, temp, ...`, configurada em `forecast.weather_forecast_file`.

## 7. Validação

- **Nunca há divisão aleatória.** Backtest com **múltiplas origens** e janela **expansível** (ou móvel, configurável).
- **Validação:** 2º semestre de 2024 (4 origens), usada para **escolher o campeão**.
- **Teste:** 2025 (8 origens ao longo do ano), usado para **reportar** o desempenho, preservando 2025 como ano de teste, como no projeto original.
- **Horizontes:** métricas cumulativas 1–24 h, 1–48 h, 1–168 h e 1–720 h.
- **Dois modos de clima** em cada origem (`oracle`, `climatology`) para separar o erro do modelo do erro da previsão meteorológica.
- **Auditoria de vazamento:** [`reports/audit/leakage_audit.md`](reports/audit/leakage_audit.md).

## 8. Métricas

MAE, RMSE, **WAPE** (principal), MAPE, Bias (MW e %), NRMSE, cobertura do intervalo, erro de ponta diária e erro de horário da ponta. Elas são calculadas por região, modelo, horizonte, origem, mês, hora, dia da semana, fim de semana, feriado e horas de **calor extremo** (acima do percentil 95 da temperatura de treino).

**Seleção do campeão** (`model_selection.py`): soma ponderada das razões em relação ao melhor modelo da região, com WAPE (45%), RMSE (20%), |Bias%| (15%), estabilidade entre origens (10%) e erro de ponta (10%), sobre os horizontes com pesos 24 h = 0,4, 48 h = 0,2, 168 h = 0,3 e 720 h = 0,1. A seleção usa o período de validação com clima disponível na origem, e o empate é decidido pelo custo computacional.

## 9. Instalação

Requer Python ≥ 3.10.

```bash
python -m venv .venv
```

Linux / macOS:

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Dependências:

```bash
pip install -r requirements.txt
```

O Prophet instala o CmdStan automaticamente na primeira importação (`pip install prophet`). Em redes corporativas, configure `HTTPS_PROXY` e `REQUESTS_CA_BUNDLE` (ver `.env.example`). **Não desative a verificação SSL.**

## 10. Configuração

| Arquivo | Conteúdo |
|---|---|
| `config/config.yaml` | Anos, URLs, retries/timeout, limites de limpeza, método de agregação, features, períodos de backtest, hiperparâmetros, horizontes, projeção decenal |
| `config/config.synthetic.yaml` | Herda do anterior (`extends`); dados sintéticos em `data_synthetic/`, saídas em `reports_synthetic/` |
| `config/regions.yaml` | Mapeamento subsistema → série, estados para feriados, agregado BRA, proxy SE/CO (desligado) |
| `config/stations.csv` | 40 estações com metadados INMET, região, zona de carga, peso e justificativa |

## 11. CLI

```bash
python -m src.main --task download        # baixa ONS, INMET, BCB (com cache)
python -m src.main --task preprocessing   # limpeza, regionalização, qualidade
python -m src.main --task features        # matrizes de features por série
python -m src.main --task backtesting     # validação + teste, métricas, campeões
python -m src.main --task train           # modelos finais persistidos em models/
python -m src.main --task forecast        # previsões regionais + Brasil
python -m src.main --task report          # figuras + Excel + projeção decenal
python -m src.main --task pipeline        # tudo, na ordem acima
```

Opções: `--region {NOR,NE,SECO,SUL,BRA,all}` · `--model {persistence_24,persistence_168,baseline,gbm,prophet,sarimax,champion,all}` · `--horizon <horas>` · `--start` / `--end` · `--config <yaml>` · `--data-path <dir>` · `--synthetic`.

```bash
python -m src.main --task forecast --region NE --model prophet --horizon 168
python -m src.main --task forecast --region BRA --model champion --horizon 168
python -m src.main --task pipeline --synthetic      # teste completo sem internet
```

`--region BRA` prevê os quatro subsistemas e soma; a previsão nacional direta é gerada para comparação. `--model champion` usa `reports/metrics/champions.json` (rode `backtesting` antes).

## 12. Geração de previsões

Saídas em `data/forecasts/` (Parquet) e `reports/forecasts/` (CSV):

- `forecast_regional_<H>h`: formato longo (série, modelo, origem, timestamp, horizonte, `yhat`, `yhat_lower`, `yhat_upper`, modo de clima, temperatura do cenário).
- `forecast_BRA_aggregated_<H>h`: Brasil = soma dos campeões regionais.
- `forecast_consolidated_<H>h`: tabela larga `timestamp | Norte | Nordeste | Sudeste/Centro-Oeste | Sul | Brasil`.

**Intervalos (90%)**: Prophet usa amostras da posterior (tendência + ruído), SARIMAX usa o espaço de estados gaussiano, GBM usa regressão quantílica e a persistência usa quantis empíricos. No **Brasil**, os limites regionais são somados, o que supõe erros perfeitamente correlacionados e, portanto, produz um intervalo **conservador** (largo). Nenhum intervalo inclui a incerteza do cenário meteorológico além do que o modelo já aprendeu nos resíduos.

## 13. Relatórios

- `reports/forecasting_results.xlsx`: abas `Notes`, `Forecast`, `Forecast_Regional`, `Forecast_Brasil`, `Forecast_Brasil_Direct`, `Metrics`, `Model_Ranking`, `Ranking_By_Horizon`, `Stations`, `Data_Quality`, `Weather_Quality`, `Zone_Weather_Quality`, `Model_Parameters`, `Backtesting`, `National_Agg_vs_Direct`, `Long_Term`. Todas com painéis congelados e filtros.
- `reports/figures/`: carga histórica, comparação regional, carga × temperatura, ponta mensal, WAPE por horizonte, oráculo × climatologia, mapa de calor de erro, exemplo de backtest, previsão com intervalos, projeção decenal.
- `reports/audit/`: auditoria do projeto original, auditoria de vazamento e auditoria final.

## 14. Testes

```bash
pytest -m "not slow"   # testes unitários (~1 min, offline)
pytest                 # inclui o pipeline ponta a ponta com dados sintéticos (~2–3 min)
ruff check src tests
```

## 15. Solução de problemas

| Sintoma | Causa provável / solução |
|---|---|
| `No ONS files found` | Sem rede ou URL alterada. Coloque `CURVA_CARGA_<ano>.csv` em `data/raw/ons/` e rode `--task preprocessing` |
| `No INMET station data found` | Coloque `<ano>.zip` em `data/raw/inmet/`. As estações já extraídas ficam em cache em `data/raw/inmet/stations/` |
| `IBC-Br file not found` | Apenas um aviso: as features econômicas são desativadas. Coloque `sgs_24364.json` em `data/raw/bcb/` |
| `Region SE ... is not available` | Comportamento esperado (ver seção 4). Use `--region SECO` |
| `champions.json not found` | Rode `--task backtesting` antes de `--model champion` |
| SARIMAX lento | Reduza `models.sarimax.train_window_hours` ou o número de candidatos |
| Backtest lento | Reduza `backtesting.periods.*.n_origins` ou remova modelos de `backtesting.models` |
| Erro de SSL | Configure `REQUESTS_CA_BUNDLE` com o certificado da rede; não use `verify_ssl: false` |
| Estação com cobertura baixa | Ver `reports/meteorological_data_quality.csv`. Ajuste `weight` ou substitua a estação em `config/stations.csv` |

## 16. Limitações

- **Geografia:** previsões por subsistema elétrico, não por macrorregião. SE e CO não são separados.
- **Meteorologia operacional:** sem acesso a previsão numérica de tempo (NWP), a previsão operacional usa um cenário climatológico. O backtest mostra quanto se ganharia com uma boa previsão de tempo (diferença `oracle` × `climatology`).
- **Estações:** pesos a priori são heurísticos; Fortaleza ausente na lista atual da API; a cobertura histórica 2023–2025 de cada estação só é conhecida após o download (relatório de qualidade).
- **SARIMAX:** treinado em janela curta (8 semanas) e com resíduos ainda autocorrelacionados (Ljung-Box) em dados horários; horizonte limitado a 30 dias.
- **Intervalos:** os quantis do GBM tendem a subcobrir; o intervalo nacional é conservador.
- **Projeção decenal:** cenário determinístico com premissas do projeto original, não uma previsão estatística.
- **Feriados:** nacionais e estaduais (biblioteca `holidays`); feriados municipais e pontes não são modelados.

---

## Status da execução neste repositório

Ver [`reports/audit/final_project_audit.md`](reports/audit/final_project_audit.md) para o que foi executado, testado e verificado, com distinção explícita entre **dados reais** e **dados sintéticos**.

## Autor

**Me. Júlio Peixoto**
