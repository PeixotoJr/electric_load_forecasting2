# Auditoria do Projeto Original — `electric_load_forecasting.ipynb`

**Data da auditoria:** 2026-12-01
**Artefato auditado:** `source/electric_load_forecasting.ipynb` (cópia byte a byte do upload; hash em `source/SHA256SUMS`)
**Método:** leitura programática das 21 células (11 markdown, 10 código), incluindo as saídas salvas no notebook. Todas as afirmações abaixo citam o código ou a saída real; nada foi re-executado com dados reais, porque o ambiente de desenvolvimento não tem acesso de rede a ONS, INMET nem BCB (bloqueio de política de rede, HTTP 403/timeout verificado em 2026-12-01).

---

## 1. Arquitetura original

Notebook linear, sem funções reutilizáveis fora das células, executado em `c:\Users\Vanessa Fabri\Downloads` (saída da célula 2).

| Célula | Conteúdo |
|---|---|
| 2 | Imports, constantes globais (`SUBSISTEMA_ALVO='SUDESTE'`, `CODIGO_ESTACAO='A701'`, `ANOS_TREINO=[2023,2024]`, `ANO_TESTE=2025`), `BASE_DIR=os.getcwd()` |
| 4 | Funções de ingestão: `obter_ons`, `obter_inmet`, `carregar_dados_economicos_bcb` |
| 6 | Merge ONS+INMET (`inner`), interpolação, calendário, estação do ano, merge IBC-Br |
| 8, 10, 12 | EDA: curva por estação, dispersão temperatura×carga, ciclo mensal, carga×IBC-Br |
| 14 | `criar_features_modelo` (cíclicas, térmicas, lags) |
| 16 | Benchmark: Baseline lag 168h, Ridge, RandomForest, HistGradientBoosting |
| 18 | Gráfico de validação 2025 (diário + semana horária) |
| 20 | Projeção decenal 2026–2035 por elasticidade PIB |

## 2. Funcionalidades existentes

- Download com cache local (glob recursivo no diretório) de ONS, INMET (ZIP anual, extração de uma estação) e BCB (API SGS série 24364).
- Conversão UTC → `America/Sao_Paulo` dos dados INMET.
- Interpolação temporal de nulos em carga e temperatura.
- Variáveis de calendário, estação do ano (Hemisfério Sul), IBC-Br mensal propagado para o nível horário.
- Features: `sin/cos` de hora e mês, `temp_squared`, `temp_lag_1`, `temp_media_movel_6h`, `carga_lag_24`, `carga_lag_168`, `carga_media_movel_24h`.
- Benchmark de 3 modelos sklearn + baseline de persistência semanal, com MAPE, MAE, RMSE e tempo de treino.
- Projeção decenal em 3 cenários de PIB (1,2%, 2,2%, 3,2% a.a.), elasticidade 1,05 e fator estrutural +0,20% a.a.
- 5 figuras PNG (EDA ×3, validação, projeção).

## 3. Fontes de dados (do código)

| Fonte | Endpoint no código | Estrutura usada |
|---|---|---|
| ONS | `https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/curva-carga-ho/CURVA_CARGA_{ano}.csv` | CSV `;`, colunas `nom_subsistema`, `din_instante`, `val_cargaenergiahomwmed`; filtro `nom_subsistema == 'SUDESTE'` |
| INMET | `https://portal.inmet.gov.br/uploads/dadoshistoricos/{ano}.zip` | CSV `;`, `latin-1`, 8 linhas de cabeçalho, decimal `,`; colunas localizadas por substring (`DATA`, `HORA`, `TEMPERATURA DO AR`) |
| BCB | `https://api.bcb.gov.br/dados/serie/bcdata.sgs.24364/dados?formato=json&...` | JSON `data`/`valor` |

**Cobertura geográfica real:** apenas o subsistema SE/CO do ONS e **uma única estação** (A701, São Paulo – Mirante). O dataset `curva-carga-ho` é publicado **por subsistema elétrico** (N, NE, SE/CO, S), não por macrorregião geográfica.

## 4. Modelos existentes (célula 16)

| Modelo | Hiperparâmetros |
|---|---|
| Baseline | `carga_lag_168` (persistência semanal) |
| Ridge | `alpha=1.0` (o README chama de "Linear Regression") |
| RandomForest | `n_estimators=100, max_depth=15, random_state=42` |
| HistGradientBoosting | `max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=42` |

Resultados **salvos no notebook** (saída da célula 16):

| Modelo | MAPE | MAE | RMSE | Tempo |
|---|---:|---:|---:|---:|
| HistGradientBoosting | 2,58% | 1.145,6 | 1.675,8 | 1,74 s |
| Random Forest | 2,77% | 1.236,1 | 1.843,7 | 4,45 s |
| Ridge | 3,40% | 1.492,7 | 1.998,6 | 0,02 s |
| Baseline lag 168h | 5,14% | 2.264,8 | 3.027,6 | 0,00 s |

## 5. Pré-processamento existente (célula 6)

1. `pd.merge(..., how='inner')` em `data_hora` → 26.301 registros (01/01/2023 00:00 a 31/12/2025 20:00).
2. `interpolate(method='time', limit_direction='both').bfill().ffill()` em carga e temperatura, **sem limite de lacuna**.
3. Calendário via `index.hour/dayofweek/month`; `is_weekend`.
4. IBC-Br por `(ano, mes)` com `bfill().ffill()`.

## 6. Bugs e problemas potenciais (confirmados no código)

| # | Severidade | Problema | Evidência |
|---|---|---|---|
| B1 | **Alta** | **Avaliação condicional rotulada como "validação cega".** Em 2025, `carga_lag_24` e `carga_media_movel_24h` usam a carga **real** de 2025 de 24 h antes, e `temperatura` é a temperatura **observada** na hora prevista. O resultado (MAPE 2,58%) mede uma previsão *day-ahead com clima perfeito (oráculo)* executada 8.757 vezes, não a previsão de um ano inteiro desconhecido. | Célula 14 (`shift(24)`), célula 16 (`X_test = df_test[features]`) |
| B2 | **Alta** | **IBC-Br contemporâneo.** O índice do mês *m* é usado para prever horas do mês *m*, mas o BCB publica o IBC-Br com cerca de 6 semanas de defasagem. Informação indisponível na origem da previsão. | Célula 6 (merge por `ano, mes`) |
| B3 | Média | **Lags calculados por posição, não por tempo.** `shift(24)` desloca linhas; como o merge `inner` remove horas faltantes, qualquer lacuna desalinha todos os lags seguintes. Impacto observado pequeno (26.301 de 26.304 horas esperadas), mas o código não garante o alinhamento. | Célula 14 |
| B4 | Média | **Vazamento na imputação de lags iniciais.** `carga_lag_24.fillna(data['carga_mwmed'])` preenche as 24 primeiras linhas com o próprio alvo; `bfill()` final traz valores futuros para trás. Afeta só o início do treino. | Célula 14 |
| B5 | Média | **Sentinela `-9999` do INMET não tratado.** O INMET codifica ausência como `-9999`; o código faz `pd.to_numeric` sem substituir, então `-9999` entraria como temperatura válida (e `temp_squared ≈ 10⁸`). Não foi possível confirmar se A701 tinha esses valores em 2023–2025 sem os dados. | Célula 4 (`obter_inmet`) |
| B6 | Média | **Interpolação sem limite de lacuna** (`limit_direction='both'` + `bfill/ffill`): lacunas longas viram retas artificiais. | Célula 6 |
| B7 | Baixa | **Últimas 3 horas de 2025 perdidas**: a conversão UTC→local desloca 21:00–23:00 de 31/12/2025 para arquivos de 2026, por isso 26.301 e não 26.304 registros. | Saída da célula 6 |
| B8 | Segurança | **Verificação SSL desativada** (`verify=False`, `CERT_NONE`) e `User-Agent` falso para contornar bloqueio de bots. | Célula 4 |
| B9 | Baixa | `warnings.filterwarnings('ignore')` global esconde avisos relevantes. | Célula 2 |
| B10 | Baixa | `carga_inicial_2025` é calculada e não usada; a projeção parte da média do triênio mas compõe o crescimento a partir de 2025. | Célula 20 |
| B11 | Média | **Fallback do IBC-Br com valores embutidos** rotulados como "série oficial". Os valores não puderam ser verificados nesta auditoria; o novo projeto **não** reutiliza números embutidos. | Célula 4 |

## 7. Divergências entre README e saídas do notebook

| Item | README | Saída do notebook |
|---|---|---|
| HGB MAPE / MAE / RMSE / tempo | 2,56% / 1.133 / 1.656 / 2,85 s | 2,58% / 1.145,6 / 1.675,8 / 1,74 s |
| Random Forest MAPE | 3,77% | 2,77% |
| Regressão Linear MAE | 2.492 | 1.492,7 |
| Redução de erro vs. baseline | 50,2% | 49,8% (2,58 vs 5,14) |
| Média do triênio (âncora decenal) | 45.334 MWmed | 43.520,6 MWmed |
| Cenário conservador 2035 | ~51.100 | 50.321,2 |

Provavelmente o README foi escrito a partir de uma execução anterior. Isso precisa ser corrigido no portfólio, porque as duas fontes se contradizem.

## 8. Limitações

- Uma única região (SE/CO) e uma única estação para representar ~60% da carga do SIN.
- Sem validação por múltiplas origens; um único período de teste.
- Sem horizonte explícito: o modelo nunca prevê mais de 24 h à frente de forma honesta.
- Sem intervalos de previsão.
- Sem feriados (só fim de semana).
- Sem testes automatizados, logging ou configuração externa.
- Execução dependente do notebook e do diretório `Downloads`.

## 9. Funções a preservar

- URLs e formatos de ONS, INMET e BCB (lógica de parsing de colunas por substring do INMET).
- Cache local antes de baixar.
- Conversão UTC → horário de Brasília para o INMET.
- Features físicas: termo quadrático, média móvel térmica de 6 h, codificação cíclica, lags 24/168.
- Baseline de persistência semanal.
- HistGradientBoosting como modelo de referência (campeão original).
- Projeção decenal por cenários de PIB (mesmas premissas, parametrizadas).

## 10. Funções a refatorar

- `obter_ons` → multi-subsistema, `id_subsistema`, validação de índice horário.
- `obter_inmet` → múltiplas estações, todas as variáveis, tratamento de `-9999`, metadados do cabeçalho, cache por estação-ano.
- `criar_features_modelo` → lags baseados em tempo, sem `bfill`, lags restritos ao horizonte.
- Interpolação → limite máximo de lacuna configurável e relatório de qualidade.
- Benchmark → backtesting com múltiplas origens, horizontes e dois modos de clima (oráculo vs. disponível na origem).

## 11. Funções a substituir

- Fallback com IBC-Br embutido → cache local ou desativação explícita da variável.
- `verify=False` → verificação SSL padrão (configurável apenas por variável de ambiente).
- Avaliação única em 2025 → validação 2024-S2 para seleção + teste 2025 com múltiplas origens.

## 12. Arquitetura proposta

Projeto Python modular (`src/`), CLI única (`python -m src.main --task ...`), configuração YAML, camadas `raw → processed → features → forecasts`, modelos Prophet, SARIMAX, persistência 24h/168h e HistGradientBoosting (preservado do original), seleção de campeão por região, agregação nacional pela soma dos subsistemas, relatórios Excel/PNG e testes `pytest`. Detalhes em `README.md` e `reports/audit/final_project_audit.md`.

## 13. Riscos

| Risco | Mitigação |
|---|---|
| ONS não publica carga horária por macrorregião | Modelar os 4 subsistemas; SE e CO só via proxy explícito e desligado por padrão |
| Estações INMET com lacunas longas ou em pane | Pesos renormalizados por hora, cobertura mínima, relatório de confiabilidade |
| Prophet/SARIMAX horários são lentos | Janela de treino configurável, grade pequena de ordens, número de origens configurável |
| Sem previsão meteorológica operacional (NWP) | Cenário climatológico rotulado; suporte a arquivo externo de previsão |
| Sem acesso de rede no ambiente de desenvolvimento | Gerador sintético nos formatos originais para testar o pipeline completo, com resultados rotulados como sintéticos |
