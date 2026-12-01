# Auditoria Final do Projeto

**Data:** 2026-12-01 · **Ambiente:** Linux, Python 3.13.18, pandas 2.x, Prophet 1.1.x, statsmodels 0.15, holidays 0.109
**Classificação:** **Funcionalmente implementado com limitações** (justificativa na seção 8)

> ⚠️ **Todos os resultados numéricos deste documento vêm de dados SINTÉTICOS.** O ambiente de desenvolvimento bloqueia o acesso de rede a ONS (HTTP 403), INMET e BCB (timeout), o que foi verificado executando `--task download` em modo real (seção 5). O gerador sintético (`src/data/synthetic.py`) grava arquivos **nos formatos oficiais** para exercitar os parsers e todo o pipeline. As métricas abaixo **não** representam o desempenho em dados reais do SIN.

---

## 1. Arquitetura

| Camada | Módulos | Situação |
|---|---|---|
| Configuração | `config.py`, `config/*.yaml`, `stations.csv` | Implementado, testado |
| Ingestão | `data/ons.py`, `inmet.py`, `bcb.py`, `download.py` (cache, retries, timeout, escrita atômica, SSL ativo) | Implementado. Parsers testados offline; download real **bloqueado** neste ambiente |
| Sintético | `data/synthetic.py` (lacunas, duplicatas, `-9999`, valores inválidos, picos, estação-ano ausente) | Implementado, testado |
| Pré-processamento | `preprocessing/cleaning.py`, `regionalization.py`, `time_features.py` | Implementado, testado |
| Features | `features/engineering.py`, `weather.py` | Implementado, testado |
| Modelos | `models/baseline.py`, `gbm_model.py`, `prophet_model.py`, `sarimax_model.py`, `model_selection.py` | Implementado, testado |
| Validação | `validation/backtesting.py`, `metrics.py` | Implementado, testado |
| Previsão | `forecasting/regional_forecast.py`, `brazil_forecast.py`, `long_term.py` | Implementado, testado |
| Saídas | `visualization/plots.py` (14 figuras), `reporting/excel_report.py` (17 abas) | Implementado, executado |
| CLI | `main.py`, `tasks.py` (8 tarefas, opções de região/modelo/horizonte/datas/config/dados) | Implementado, testado |

Total: ~3.600 linhas em `src/`, 40 testes em `tests/`.

## 2. Dados

| Item | Resultado |
|---|---|
| Cobertura geográfica real do ONS (`curva-carga-ho`) | 4 subsistemas: N, NE, SE (=SE/CO), S. **Não há macrorregiões geográficas** |
| Séries modeladas | NOR, NE, SECO, SUL + BRA (soma) |
| Aditividade BRA = Σ regiões | Verificada: diferença máxima = 0,0 MW em 26.298 horas |
| Estações INMET configuradas | **40** (8 N, 12 NE, 6 CO, 8 SE, 6 S geográficos), metadados da API oficial do INMET |
| Mínimo de 5 por macrorregião | Atendido (teste `test_station_config_has_at_least_five_stations_per_region`) |
| Estações por zona de carga (peso > 0) | NOR 7, NE 10, SECO 16, SUL 6 |
| Índice horário (sintético) | 26.304 h esperadas = 26.304 h; 0 duplicatas; 0 horas faltantes após reindexação |
| Qualidade da carga (sintético) | Defeitos injetados detectados: duplicatas (1–2 por subsistema), 1 valor negativo (inválido), 1 pico (+80%, removido), 6 h de lacuna mantidas como NaN (acima do limite de 3 h) |
| Qualidade meteorológica (sintético) | 119 estação-anos encontrados; 1 ausente (A203/2024, injetado) e excluído; leitura de `-9999` → NaN verificada |
| Imputação climatológica | 3 h por zona (as 3 primeiras horas de 2023, perdidas na conversão UTC → local) |

## 3. Metodologia (resumo; detalhes no README)

- **Regionalização:** subsistemas ONS mapeados para séries. SE e CO **não** separados (proxy opcional desligado, exige fonte citável).
- **Agregação meteorológica:** pesos a priori renormalizados hora a hora (`weighted`); alternativas `mean` e `load_correlation` (só treino).
- **Features:** calendário, feriados nacionais e estaduais, codificação cíclica, Fourier semanal, lags de carga restritos ao horizonte (`min_lag`), janelas móveis, temperatura (lags, médias, CDD/HDD, quadrática, máximas/mínimas diárias, dispersão entre estações), interações clima × calendário, IBC-Br com defasagem de publicação.
- **Modelos:** persistência 24 h/168 h, HistGradientBoosting direto por horizonte (do projeto original), Prophet (sazonalidade diária condicional + feriados + regressores), SARIMAX (sazonal 24 h + exógenos, AIC).
- **Validação:** origens múltiplas, janela expansível. Validação (2024-S2) usada para escolher o campeão; teste em 2025; dois modos de clima.
- **Métricas:** MAE, RMSE, WAPE, MAPE, Bias, Bias%, NRMSE, cobertura, erro de ponta, erro de horário da ponta. Recortes por região, modelo, horizonte, origem, mês, hora, dia da semana, fim de semana, feriado e calor extremo.

## 4. Correções feitas durante a execução (loop implementar → executar → diagnosticar)

| # | Problema encontrado ao executar | Causa | Correção |
|---|---|---|---|
| 1 | Parser INMET falhou (`StopIteration`) | A linha de metadados `DATA DE FUNDACAO` também começa com "DATA"; o cabeçalho era detectado uma linha antes (afetaria arquivos reais) | Detecção por `DATA;` |
| 2 | 40 estação-anos "excluídos" | Conversão UTC → local cria um fragmento de 3 h no ano anterior | Restrição aos anos configurados em horário local |
| 3 | O pico injetado na carga não foi detectado | MAD simples inflado pelo ciclo diário | Referência sazonal (mesma hora dos 7 dias anteriores) |
| 4 | Feriados marcados como outliers (até 188 h/subsistema) | Teste só de nível | Exigência adicional de pico bilateral (desvio em relação aos dois vizinhos no mesmo sentido) |
| 5 | SARIMAX divergiu: WAPE de 30 dias de 52% no teste e ~10¹⁷ na validação | Sem constante com d=0 e exógenos padronizados; AR sem restrição de estacionariedade; exógenos colineares (`is_weekend` = sáb + dom) e colunas constantes na janela; alvo em escala de MW | `trend="c"`, `enforce_stationarity/invertibility=True`, remoção de exógenos colineares/constantes, padronização do alvo |
| 6 | Intervalos do GBM com cobertura de 55–80% (nominal 90%) | Modelos de quantil ajustados no próprio treino (overfit) | Intervalo conformal com bloco de calibração fora da amostra: cobertura de 71–86% |
| 7 | Persistência de 24 h com WAPE ~13% | Todas as origens do perfil sintético caíam em segundas-feiras (espaçamento de 14 semanas) | Datas ajustadas para dias da semana variados |
| 8 | `--region NE` falhava ao consolidar | Tabela consolidada assumia a existência da série nacional | Tratamento de previsão só regional + teste |
| 9 | Arquivo SARIMAX com ~100 MB | O objeto de resultados guarda covariâncias por passo | Persistência de parâmetros + janela, com o filtro reconstruído na carga (500 MB → 17 MB; previsões idênticas, testado) |

## 5. Testes

### 5.1 Testes automatizados (`pytest`)

| Arquivo | Testes | Resultado |
|---|---:|---|
| `test_data.py` (parsers ONS/INMET/BCB, ZIP, UTC→local, gerador sintético) | 5 | ✅ passaram |
| `test_features.py` (lags por tempo, `min_lag`, ausência de vazamento, cenário climatológico, IBC-Br, feriados, interpolação, outliers, índice) | 10 | ✅ passaram |
| `test_regionalization.py` (mapeamento, BRA, proxy, pesos, renormalização, ≥5 estações/região) | 5 | ✅ passaram |
| `test_metrics.py` | 4 | ✅ passaram |
| `test_models.py` (contrato dos 5 modelos, `LeakageError`, persistência exata, buckets do GBM, persistência em disco incl. SARIMAX, cache de ordem) | 9 | ✅ passaram |
| `test_forecasting.py` (soma nacional, horas incompletas, tabela consolidada, fórmula decenal = notebook, origens, backtest sem futuro, agregado × direto) | 4 | ✅ passaram |
| `test_pipeline.py` (CLI, resolução de região/modelo, **pipeline ponta a ponta sintético** incluindo Excel) | 3 | ✅ passaram |
| **Total** | **40** | **40 passaram, 0 falharam** (última execução completa registrada no relatório de entrega) |

`ruff check src tests`: sem erros. `ruff format`: aplicado. MyPy: **não executado**.

### 5.2 Testes de execução (A–L)

| Teste | Situação | Evidência |
|---|---|---|
| A Ambiente | ✅ Executado | Python 3.13, dependências instaladas via `pip` |
| B Imports | ✅ Executado | Coberto pelo `pytest` |
| C Ingestão | ⚠️ **Real: bloqueado** (ONS 403, INMET/BCB timeout pela política de rede). Sintético: ✅ | `logs/` mostra 3 tentativas com backoff e falha controlada; `preprocessing` sai com código 2 e mensagem acionável |
| D Pré-processamento | ✅ Sintético | `data_synthetic/processed/*`, relatórios de qualidade |
| E Features | ✅ Sintético | `features_<série>.parquet` (63 colunas) |
| F Modelos | ✅ Sintético + testes unitários | 25 modelos persistidos com metadados |
| G Backtesting | ✅ Sintético | 6 origens × 5 séries × 5 modelos × 2 modos de clima × 720 h = 216.000 linhas |
| H Previsão regional | ✅ Sintético | 168 h (todos os modelos) e 2.160 h (GBM); SARIMAX truncado em 720 h, com aviso |
| I Previsão nacional | ✅ | Soma verificada no teste e2e; agregado × direto: diferença média absoluta de 0,51% |
| J Relatórios | ✅ | 14 figuras, Excel de 17 abas; aba `Forecast` = Parquet (diferença máxima de 7×10⁻¹² MW) |
| K Pipeline completo | ✅ Sintético | `python -m src.main --task pipeline --synthetic` do zero: 1.231 s, sem erros |
| L Regressão | ✅ | Suíte completa reexecutada após as correções |

## 6. Resultados de previsão (SINTÉTICOS — ilustrativos)

**Período de teste (4 origens em 2025), clima disponível na origem, WAPE (%) cumulativo:**

| Série | Modelo | 1–24 h | 1–48 h | 1–168 h | 1–720 h |
|---|---|---:|---:|---:|---:|
| BRA | **gbm** | **0,93** | **0,95** | **1,26** | **1,13** |
| BRA | prophet | 4,08 | 2,98 | 2,25 | 2,12 |
| BRA | sarimax | 4,00 | 2,78 | 2,95 | 5,25 |
| BRA | persistência 168 h | 5,83 | 3,61 | 2,32 | 1,77 |
| SECO | **gbm** | **1,56** | **1,68** | **2,00** | **1,83** |
| SECO | prophet | 4,25 | 3,37 | 2,89 | 2,92 |
| SECO | sarimax | 4,09 | 3,42 | 3,70 | 5,70 |
| SECO | persistência 168 h | 7,41 | 5,10 | 3,68 | 2,77 |

Tabela completa em `reports_synthetic/metrics/metrics_by_horizon.csv`.

**Campeões (validação 2024-S2, clima na origem):** GBM nas 5 séries, com Prophet em segundo lugar em todas.

**Interpretação honesta:**

- O domínio do GBM é **esperado em dados sintéticos**, porque a carga sintética é uma função determinística das mesmas variáveis que o GBM recebe. **Não extrapole para dados reais.** O ranking real só será conhecido após executar o pipeline com os dados do ONS.
- Prophet e SARIMAX superam a persistência de 168 h nos horizontes de 24–48 h. No horizonte de 30 dias, a persistência semanal é competitiva e o SARIMAX (janela de 8 semanas) é o pior.
- A diferença entre `oracle` e `climatology` é pequena no sintético (por exemplo, GBM NOR 1,67% × 2,11% em 168 h) porque as anomalias meteorológicas sintéticas são suaves. Em dados reais espera-se uma diferença maior.
- **Cobertura dos intervalos de 90% (168 h, teste):** GBM 71–86%, Prophet 66–82%, SARIMAX 71–83% e persistência de 168 h 81–88%. **Todos subcobrem**, porque os intervalos não incluem a incerteza do cenário meteorológico.
- **Agregado × direto (Brasil):** a soma regional é ligeiramente melhor que o modelo nacional direto (GBM teste 1,09% × 1,13%; Prophet 2,00% × 2,12%). Em um caso de validação, o SARIMAX nacional direto teve WAPE de 20,9% contra 4,3% na soma, o que reforça a escolha da agregação.

**Diagnóstico SARIMAX:** ordens escolhidas (1,0,0)/(2,0,1) × (1,0,1,24). Ljung-Box (lag 24) com p < 0,001 em todas as séries: **ainda há autocorrelação residual**.

## 7. Limitações

- **Dados:** nenhuma execução com dados reais neste ambiente. Todas as métricas numéricas são sintéticas.
- **Geografia:** previsões por subsistema; Sudeste e Centro-Oeste não separados (sem evidência horária oficial).
- **Meteorologia:** sem NWP, a previsão operacional usa um cenário climatológico. Pesos de estação a priori heurísticos. Fortaleza não consta da lista atual da API do INMET. A situação "Pane" de A135/A203 se refere a 01/12/2026 (a cobertura de 2023–2025 só é conhecida após o download).
- **Computacional:** backtest completo do perfil real (12 origens) estimado em ~45–60 min; SARIMAX limitado a 720 h e a uma janela de 8 semanas.
- **Modelos:** intervalos subcobrem; SARIMAX com resíduos autocorrelacionados; a projeção decenal é um cenário, não uma previsão estatística.
- **Operacional:** cada execução de `forecast` sobrescreve os arquivos do mesmo horizonte; o teste de pico da limpeza usa *t+1* (ver auditoria de vazamento).
- **Reprodutibilidade:** sementes fixas e nomes de arquivo determinísticos. A reexecução de `train`/`forecast` reproduziu exatamente a coerência nacional (0,5054%), mas não foi feita uma segunda execução completa do backtest para comparar bit a bit.

## 8. Classificação do projeto

**Funcionalmente implementado com limitações.**

- **Funcional:** todas as fases do pipeline foram executadas ponta a ponta sem erros, 40/40 testes passaram, e as saídas (Parquet, CSV, PNG, XLSX, modelos e metadados) foram geradas e verificadas.
- **Limitações:** nenhuma execução com dados reais (bloqueio de rede do ambiente, não do código); intervalos subcobertos; SE/CO não separáveis com os dados oficiais horários.

## 9. Melhorias recomendadas

1. **Executar com dados reais** (`python -m src.main --task pipeline`) e revisar `meteorological_data_quality.csv`, os pesos das estações e o ranking dos modelos.
2. Integrar previsão meteorológica operacional (por exemplo, GFS/ECMWF via Open-Meteo) no modo `file`, com versionamento por data de emissão.
3. Calibrar os intervalos incluindo o erro do cenário meteorológico (calibração conformal com previsões climatológicas no bloco de validação).
4. Testar o dataset ONS de carga verificada por área de carga, se publicado com granularidade estadual, para viabilizar SE × CO com evidência.
5. Adicionar Fortaleza (ou uma estação substituta no CE) e um peso por consumo estadual com fonte EPE.
6. Para SARIMAX, testar TBATS/MSTL ou regressão dinâmica com resíduo ARMA sobre a demanda dessazonalizada.
7. Adicionar MyPy e CI (GitHub Actions) com `pytest -m "not slow"`.
8. Atualizar os READMEs do portfólio original, que divergem das saídas do notebook (ver auditoria original, seção 7).
