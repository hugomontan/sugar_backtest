# Relatório Quantitativo — HiLo Activator no Açúcar (SB=F)

**Data da execução:** 2026-05-04
**Autor:** Análise quantitativa
**Universo:** Sugar #11 (ICE), série contínua front-month via `yfinance`, ticker `SB=F`
**Janela:** 2016-04-29 → 2026-05-01 (2.517 barras diárias, ~10 anos)

---

## 1. Sumário executivo

A estratégia HiLo Activator (Krausz) com stop ATR foi otimizada via grid search com walk-forward 70/30. Os parâmetros vencedores no treino (`N=10`, `k_atr=2.5`) entregaram **Sharpe 0.51 in-sample** mas degradaram para **Sharpe –0.04 out-of-sample**. No período completo a estratégia entregou **+12,66%** versus **–11,06%** do buy & hold, mas com Sharpe modesto de 0.31 e drawdown máximo de 10,8% que durou ~5 anos.

**Conclusão honesta:** o sistema na configuração atual não tem edge estatisticamente robusto. Ele venceu o B&H principalmente por capturar a perna baixista pós-2023 (lado short), mas o forte desalinhamento entre superfície de Sharpe IS e OOS sugere que o N=10 vencedor é parcialmente overfit. **Não recomendado para capital real sem refinamentos.**

---

## 2. Metodologia

### 2.1 Dados
- Fonte: `yfinance.download("SB=F", interval="1d")`, 10 anos.
- 2.517 barras OHLCV, sem ajuste de dividendos (commodity).
- Cache local em parquet para reprodutibilidade.
- **Ressalva crítica:** SB=F do yfinance é uma série contínua front-month colada por preço (sem ajuste de roll). Isso introduz pequenos saltos em datas de roll que são imateriais para sinais de tendência diária mas importam em magnitudes <0,3%.

### 2.2 Indicador HiLo Activator (Krausz)
- `sma_high = SMA(High, N)` — média móvel das máximas
- `sma_low  = SMA(Low,  N)` — média móvel das mínimas
- Estado de tendência (stateful): flipa para alta quando `Close > sma_high`, para baixa quando `Close < sma_low`. Entre as bandas, mantém o estado anterior — essa histerese é o que diferencia o HiLo Activator de um cross-over simples e reduz ruído.
- ATR de Wilder com período 14 para dimensionamento de risco e stop.

### 2.3 Estratégia
- **Long & short stop-and-reverse:** sinal `t-1` executado no `Open[t]`.
- **Stop ATR:** entrada ± `k * ATR_entrada`, checado intrabar pelo High/Low. Se atingido, fecha pelo stop e bloqueia re-entrada na mesma direção até HiLo flipar (evita auto-reentry imediato).
- **Sem look-ahead:** sinais usam apenas dados disponíveis ao fechamento da barra anterior.

### 2.4 Position sizing
- Risco fixo de **1% do capital por trade**.
- Tamanho = `(capital × 1%) / (k × ATR × 112.000 lbs)`.
- Capital inicial: USD 100.000.
- **Custos:** USD 5/round-trip + 2 ticks de slippage por leg (USD 22,40 por leg, USD 44,80 round-trip por contrato).

### 2.5 Validação
- Walk-forward simples 70/30 (treino: 2016-04 → ~2023-05; teste: ~2023-05 → 2026-05).
- Grid: `N ∈ {5,8,10,13,15,20,25,30,40}` × `k_atr ∈ {1.5, 2.0, 2.5, 3.0}` = 36 combinações.
- Métrica de seleção: **Sharpe in-sample** (única decisão tomada no treino).
- OOS reportado sem retoque.

---

## 3. Resultados

### 3.1 Período completo (parâmetros ótimos: N=10, k=2.5)

| Métrica | Estratégia | Buy & Hold |
|---|---:|---:|
| Retorno total | **+12,66%** | –11,06% |
| CAGR | 1,21% | –1,16% |
| Sharpe | 0,31 | — |
| Sortino | 0,47 | — |
| Max Drawdown | –10,79% | mais profundo* |
| Duração do max DD | 1.224 barras (~5 anos) | — |
| Nº de trades | 197 | — |
| Win rate | 36,0% | — |
| Profit factor | 1,20 | — |
| Expectância | USD 64 / trade | — |
| Avg holding | 12,1 barras | — |
| Long / Short | 97 / 100 | — |
| Saídas por flip / stop | 179 / 17 | — |

\* SB=F caiu de 16,16 para ~10,90 entre 2017-2020 (DD de B&H ~–32%).

### 3.2 Walk-forward — divergência IS vs OOS

#### Heatmap Sharpe — In-Sample (treino)

```
atr_k:    1.5    2.0    2.5    3.0
N=  5    -0.34  -0.25  -0.13  -0.21
N=  8    -0.31  -0.26  -0.05  -0.08
N= 10     0.33   0.40   0.51   0.48   ← cluster vencedor IS
N= 13     0.27   0.29   0.21   0.29
N= 15     0.20   0.06   0.15   0.22
N= 20     0.18   0.02   0.14   0.19
N= 25     0.10   0.22   0.12   0.14
N= 30    -0.02   0.17   0.07   0.12
N= 40    -0.22  -0.07  -0.21  -0.20
```

#### Heatmap Sharpe — Out-of-Sample (teste)

```
atr_k:    1.5    2.0    2.5    3.0
N=  5    -0.08  -0.11  -0.13  -0.06
N=  8    -0.12  -0.34  -0.09  -0.13
N= 10    -0.01  -0.20  -0.04  -0.03   ← antes vencedor, agora ~zero
N= 13    -0.09  -0.35  -0.10  -0.21
N= 15     0.19   0.00   0.11   0.04   ← cluster OOS (não foi escolhido)
N= 20     0.02  -0.33   0.10   0.11
N= 25    -0.19  -0.44  -0.43  -0.50
N= 30    -0.22  -0.50  -0.41  -0.36
N= 40    -0.32  -0.35  -0.22  -0.33
```

**Top 5 OOS por Sharpe:**

| N | k_atr | Sharpe OOS | Retorno (%) | Max DD (%) |
|---:|---:|---:|---:|---:|
| 15 | 1.5 | 0,19 | +3,06 | –9,72 |
| 20 | 3.0 | 0,11 | +0,98 | –4,91 |
| 15 | 2.5 | 0,11 | +1,02 | –6,40 |
| 20 | 2.5 | 0,10 | +0,96 | –5,76 |
| 15 | 3.0 | 0,04 | +0,20 | –6,42 |

---

## 4. Análise crítica

### 4.1 Overfitting no parâmetro N

A superfície de Sharpe IS tem um **pico isolado em N=10** (única linha com qualquer Sharpe IS > 0.4). Já no OOS, o cluster positivo está em **N=15-20**. Esses são regimes de tendência diferentes:

- **N=10** captura swings curtos típicos do regime 2018-2022 (várias pernas de 2-4 semanas).
- **N=15-20** funciona melhor no regime pós-2023, onde a queda foi mais lenta e contínua.

Como a otimização escolheu N=10 cegamente pelo Sharpe IS, fomos justamente para o canto da superfície que **menos** se sustenta OOS. **Esse é o risco textbook de single-split walk-forward.** Uma abordagem mais robusta seria:
1. Selecionar não pelo melhor ponto, mas pelo melhor **plateau** (média de Sharpe da vizinhança 3×3).
2. Walk-forward em janela rolante (multi-fold) em vez de split único.

### 4.2 Drawdown duration de ~5 anos é o sinal mais preocupante

Magnitude do DD (10,8%) é confortável, mas **1.224 barras (~5 anos) acima do peak anterior** é financeiramente e psicologicamente intolerável para a maioria dos investidores. Significa que a equity flutuou abaixo do high-water mark por metade da janela inteira. Em capital real, isso quase garante abandono da estratégia antes da recuperação.

### 4.3 Estrutura de trades é coerente com trend-following

- **Win rate 36% + PF 1.20**: matemática batendo (média de ganho ≈ 2,1× média de perda). Compatível com a assinatura de um seguidor de tendência: muitos pequenos prejuízos em chops, poucos grandes lucros em pernas estendidas.
- **Stops representam só 8,6% (17/197) das saídas**: quase tudo sai por flip de tendência. Isso sugere que o stop ATR de 2,5x raramente é acionado — está longe demais. Pode ser apertado para 1,5-2,0x sem prejuízo (heatmap IS apoia).
- **Holding médio 12 barras (2,5 semanas)**: muito curto para um sistema "trend-following". Evidência de whipsaw: o HiLo flipa com frequência em barras intermediárias.

### 4.4 Comparação contra buy & hold é misleading

Estratégia +12,66% vs B&H –11,06% **parece** uma vitória de 23,7 pontos em 10 anos. Mas:
- B&H em commodity sem renda é uma baseline ruim (ninguém compra e segura SB=F nu por 10 anos — há custos de roll, margem, etc.).
- A estratégia ganhou principalmente porque opera **short** e capturou parte da queda 2023-2026.
- CAGR de 1,21% **fica abaixo de qualquer renda fixa risk-free**. Sharpe 0.31 não justifica o risco operacional, alavancagem e custos de manutenção.

### 4.5 Robustez OOS é fraca

- **30 das 36 combinações têm Sharpe OOS negativo ou ~zero.**
- Mesmo o melhor OOS (N=15, k=1.5) entrega Sharpe 0,19 — abaixo de qualquer benchmark profissional (>1,0 razoável, >1,5 bom).
- Performance OOS de N=10/k=2.5 (–0,7% retorno, win rate 35%, PF 0,97) é estatisticamente indistinguível de aleatório.

---

## 5. Hipóteses para refinamento

Em ordem de payoff esperado:

1. **Filtro de regime/tendência primária.** Adicionar SMA 200 ou ADX>20 como gate. Em commodities como açúcar, evitar trades contra a tendência semanal costuma cortar 40-60% dos whipsaws sem reduzir muito os ganhos.
2. **Multi-fold walk-forward (rolling window).** Substituir split 70/30 por janelas rolantes (ex: treino 3a, teste 1a, passo 6m). Reduz dependência de uma única divisão arbitrária.
3. **Seleção por plateau, não por pico.** Critério alternativo: melhor `média_Sharpe(N±2, k±1)`. Penaliza os picos isolados que não generalizam.
4. **Stop ATR mais apertado (k=1.5–2.0).** Usar stop como **trailing** (atualiza a cada barra para `max_high * (1 - k*ATR/preço)` em long) em vez de fixo. Captura mais retorno em pernas longas.
5. **Position sizing com volatility targeting.** Em vez de risco fixo de 1%, calibrar para volatilidade-alvo da equity (ex: 12% anualizado). Suaviza períodos turbulentos.
6. **Custos sob estresse.** Reportar Sharpe com slippage 4-8 ticks (cenário ruim de execução). PF 1,20 é frágil demais para resistir a custos elevados.
7. **Avaliar contra benchmark relevante.** Estratégia commodity-trend deveria ser comparada a CTAs públicos (SocGen CTA Index) ou a buy-and-hold de DBC/USCI, não SB=F nu.

---

## 6. Decisão recomendada

**Não tradar com capital real na configuração atual.** Próximos passos antes de qualquer escala:

1. Implementar os refinamentos 1, 2 e 3 da seção anterior.
2. Re-rodar o backtest e exigir: **Sharpe OOS > 0.6, max DD < 15%, DD duration < 18 meses, profit factor > 1.4**.
3. Forward-testing (paper trading) por ≥ 6 meses antes de qualquer alocação.
4. Considerar diversificação cross-commodity (cacau, café, milho) — estratégias trend isoladas em um único mercado são frágeis por design.

---

## 7. Artefatos gerados

- `results/equity_curve.png` — equity da estratégia vs buy & hold + drawdown
- `results/heatmap.png` — heatmap Sharpe IS vs OOS (vizualização do overfitting)
- `results/signals.png` — preço SB=F + bandas HiLo nos últimos 2 anos
- `results/trades.csv` — log completo de todos os 197 trades
- `results/equity_curve.csv` — série diária de equity e returns
- `results/summary.json` — todas as métricas em formato estruturado
- `results/run.log` — log da execução
