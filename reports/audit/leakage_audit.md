# Auditoria de Vazamento de Dados (Leakage Audit)

**Escopo:** todo o caminho entre os dados brutos e as métricas de backtesting/previsão.
**Regra:** um valor só pode ser usado para prever a hora *t* a partir da origem *T* (primeira hora prevista) se estivesse disponível antes de *T*.
Cada item indica **o controle no código** e **o teste automatizado** que o verifica (`pytest`).

| # | Item | Situação no notebook original | Controle no projeto novo | Verificação |
|---|---|---|---|---|
| 1 | **Lags de carga** | `shift(24)` por posição de linha; desalinha com horas faltantes. `carga_lag_24` usado em todo 2025 → previsão de 24 h, não do ano | Índice horário completo antes de qualquer `shift` (deslocamento em horas). Lags filtrados por `min_lag = H`: um modelo de horizonte *H* só vê carga com pelo menos *H* horas de idade | `test_lags_are_time_based_even_with_missing_rows`, `test_min_lag_excludes_short_lags_and_shifts_rolling`, `test_gbm_horizon_buckets_use_only_known_load` |
| 2 | **Janelas móveis de carga** | `shift(24).rolling(24)` correto, mas imputado com `bfill` | Rolling calculado sobre a série já deslocada por `min_lag`; sem `bfill` | `test_min_lag_excludes_short_lags_and_shifts_rolling` |
| 3 | **Imputação de lags iniciais** | `fillna(carga_mwmed)`: alvo usado como feature nas 24 primeiras linhas; `bfill()` global | Sem preenchimento; GBM trata NaN nativamente, Prophet/SARIMAX não usam lags | Revisão de código (`features/engineering.py`) |
| 4 | **Regressores meteorológicos futuros** | Temperatura **observada** na hora prevista (clima "oráculo") sem rótulo | Dois modos explícitos e sempre rotulados: `oracle` (só avaliação retrospectiva/condicional) e `climatology` (climatologia do histórico antes de *T* + anomalia recente amortecida). A previsão operacional usa `climatology` ou arquivo externo de previsão (`file`) | `test_climatology_scenario_ignores_future_observations` |
| 5 | **Variável econômica (IBC-Br)** | Valor do próprio mês (publicado ~6 semanas depois) | Defasagem de publicação configurável (`publication_lag_months: 2`); `SeriesData.history(T)` remove meses ainda não publicados em *T*; futuro = último valor conhecido | `test_economic_features_respect_publication_lag`, `test_history_drops_unpublished_ibc` |
| 6 | **Escalonamento** | Não havia | SARIMAX: média/desvio dos exógenos calculados só na janela de treino e aplicados ao futuro. Prophet: padronização interna, ajustada só no treino | Revisão de código (`sarimax_model.py`) |
| 7 | **Imputação de dados** | Interpolação ilimitada com `limit_direction='both'` + `bfill/ffill` (usa valores futuros para preencher o passado) | Interpolação **apenas interna** e limitada a 3 h (carga e estações) / 6 h (zona). Lacunas meteorológicas longas preenchidas por climatologia estimada **só no período de treino** (`split.train_end`) e sinalizadas (`weather_imputed`) | `test_interpolation_limits_and_outliers` |
| 8 | **Detecção de outliers** | Não havia | z-score robusto **retrospectivo** (referência = mesma hora dos 7 dias anteriores) **e** teste de pico que compara com os vizinhos *t−1* e *t+1*. **Ressalva:** o uso de *t+1* é uma decisão de controle de qualidade do histórico, aplicada uma vez ao arquivo; só remove valores claramente errados e não cria features. Em operação em tempo real, a hora mais recente não passaria por esse teste até a hora seguinte chegar | `test_interpolation_limits_and_outliers` |
| 9 | **Pesos das estações** | Estação única | `weighted` (pesos a priori, sem dados) é o padrão. `load_correlation` estima correlações só até `split.train_end` | Revisão de código (`regionalization.station_weights`) |
| 10 | **Pesos regionais da temperatura nacional** | — | Média de carga por zona até `split.train_end` | Revisão de código (`regionalization.national_weather`) |
| 11 | **Seleção de modelo** | Campeão escolhido no próprio conjunto de teste (2025) | Campeão escolhido no período de **validação** (2024-S2), com clima disponível na origem; 2025 é reportado como teste | `model_selection.selection_table` (`model_selection.period: validation`) |
| 12 | **Seleção de ordem SARIMAX** | — | AIC/BIC sobre a janela de treino; em backtests a ordem é escolhida na primeira origem de cada série e reutilizada (o que reduz custo e evita escolher a ordem olhando o futuro) | `test_sarimax_order_cache_and_horizon_limit` |
| 13 | **Validação** | Divisão única treino/teste | Origens múltiplas com janela expansível (ou móvel); `history(T)` corta carga e clima antes de *T*; `LeakageError` se a história alcançar *T* ou se `predict` receber timestamps ≤ fim do treino | `test_backtest_never_trains_on_future`, `test_design_does_not_use_future_load`, `test_fit_predict_contract` (assert `LeakageError`) |
| 14 | **Horizonte** | Implícito (24 h) | Cada predição registra `horizon_h`; métricas por horizonte cumulativo (1–24 h, 1–48 h, 1–168 h, 1–720 h) | `test_backtest_never_trains_on_future` |
| 15 | **Agregação nacional** | — | Soma só quando os 4 subsistemas existem no mesmo instante | `test_national_is_sum_of_regions_and_drops_incomplete_hours`, `test_build_load_series_maps_subsystems_and_sums_brazil` |

## Vazamentos residuais conhecidos (aceitos e documentados)

1. **Controle de qualidade do histórico (item 8):** o teste de pico usa *t+1*. O impacto é limitado à remoção de picos isolados claramente inválidos.
2. **Feriados:** calendário de feriados conhecido de antemão (correto: feriados são públicos). Feriados móveis/municipais não modelados não constituem vazamento, mas sim limitação.
3. **Modo `oracle`:** usa clima observado por definição. Só aparece em resultados rotulados `weather_mode = oracle` e nunca na previsão operacional.
4. **Rótulos de 2025 no período de teste:** o pré-processamento (limpeza) roda uma vez sobre 2023–2025. A limpeza não usa estatísticas globais (só janelas locais e retrospectivas), exceto a climatologia de imputação, que é restrita ao treino.

## Conclusão

Nenhum caminho conhecido permite que carga ou clima observados a partir da origem entrem nas features de um modelo avaliado no modo `climatology` ou em previsões operacionais. Os testes listados rodam offline em cada `pytest` (resultados em `final_project_audit.md`).
