# HiLo Sugar — Cockpit de Hedge & Backtest (Açúcar SB=F)

Plataforma quantitativa de apoio à decisão para o **açúcar bruto #11 (futuro `SB=F`, ICE NY)**.
Combina o indicador de tendência **HiLo Activator** (Krausz) com um **filtro de sazonalidade
histórica** e um motor de **backtest realista** (com custos e stop por ATR).

A aplicação é dividida em **dois módulos independentes**:

| Módulo | Aba | Para quê serve | Janela HiLo (default) |
|---|---|---|---|
| **Hedge da usina** | `HiLo` | Decidir, a cada dia, se deve **acelerar / postergar / manter** o hedge do açúcar físico | **20** pregões (range 10–40) |
| **Day trade** | `Backtest` | Avaliar a estratégia HiLo como sistema de trade direcional, mais sensível | **14** pregões (range 3–20) |

As duas janelas são **fixas ao abrir** o painel e **independentes**: ajustar uma pelo slider não afeta a outra.

---

## 1. Início rápido

### Linux / macOS / WSL
```bash
./run_app.sh
```

### Windows
Duplo-clique em **`run_app.bat`** (ou rode-o pelo terminal).

Os dois scripts criam o ambiente virtual `.venv` na primeira execução, instalam as
dependências e abrem o painel em **http://localhost:8501**. Para encerrar: `Ctrl+C`.

### Execução manual
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

**Requisitos:** Python 3.10+ e acesso à internet (a primeira carga baixa os preços do
Yahoo Finance; depois usa cache local de ~1h).

---

## 2. Estrutura do projeto

```
.
├── app.py                 # Dashboard Streamlit (produto interativo, 2 módulos + ajuda)
├── main.py                # Pipeline CLI: walk-forward grid search + backtest + artefatos
├── config.py              # Configuração central (ticker, janelas, custos, grid de otimização)
├── requirements.txt       # Dependências Python
├── run_app.sh / .bat      # Lançadores (criam venv, instalam deps, abrem o painel)
├── src/                   # Motor (lógica de cálculo, sem UI)
│   ├── data.py            #   Download + cache (parquet) dos preços via yfinance
│   ├── indicators.py      #   HiLo Activator + ATR de Wilder
│   ├── seasonality.py     #   Viés sazonal mensal (walk-forward, sem look-ahead)
│   ├── strategy.py        #   Monta o frame de sinais (HiLo + sazonalidade)
│   ├── backtest.py        #   Simulador barra-a-barra (stop-and-reverse + stop ATR + custos)
│   ├── metrics.py         #   Métricas (retorno, profit factor, drawdown, etc.)
│   ├── optimize.py        #   Grid search e walk-forward (treino/teste 70/30)
│   └── plots.py           #   Gráficos estáticos (matplotlib) para o pipeline CLI
├── data/                  # Cache de preços (SB_F.parquet) — regerado automaticamente
├── results/               # Saídas do main.py (CSV/PNG/JSON) — não versionado
├── docs/
│   ├── metodologia.md     # Guia detalhado do dashboard e da metodologia
│   └── relatorio.md       # Relatório quantitativo (análise honesta de robustez)
└── .streamlit/config.toml # Tema visual do painel
```

> **Nota sobre imports:** `app.py` e `main.py` importam de `config` e `src` de forma
> relativa à raiz do projeto. Rode-os sempre a partir da pasta raiz.

---

## 3. Como funciona

### 3.1 Dados (`src/data.py`)
- Ticker **`SB=F`** (açúcar #11), barras **diárias** (OHLC), ~**10 anos** de histórico.
- Download via `yfinance`, com **cache em parquet** (`data/SB_F.parquet`). O cache é
  considerado fresco por alguns dias; o botão **"Atualizar preços"** força o refresh.

### 3.2 Indicador principal — HiLo Activator (`src/indicators.py`)
Dois canais baseados em médias móveis simples de N pregões:
- `SMA_High(N)` = média das **máximas** → atua como **resistência**;
- `SMA_Low(N)`  = média das **mínimas** → atua como **suporte**.

A tendência é um estado que **vira (flip)** no fechamento:
- fecha **acima** da `SMA_High` → tendência de **alta** (+1);
- fecha **abaixo** da `SMA_Low` → tendência de **baixa** (−1).

`N` é o único parâmetro de "largura" do canal — e é justamente a **janela** que cada
módulo controla pelo slider (20 para hedge, 14 para day trade, por padrão).

### 3.3 Filtro de sazonalidade (`src/seasonality.py`)
Para cada barra, calcula o retorno médio histórico **daquele mês do calendário** usando
**apenas anos anteriores** (walk-forward → sem look-ahead). O resultado é um viés
`+1 / 0 / −1`. Quando ligado, ele **bloqueia trades contra a estação**: compras em meses
historicamente baixistas e vendas em meses altistas são filtradas.

### 3.4 Recomendação de hedge (aba HiLo)
Cruza tendência HiLo × ciclo sazonal:

| Tendência | Sazonal | Recomendação |
|---|---|---|
| Baixa | Bearish/Neutro | **Acelerar hedge** (travar mais preço agora) |
| Alta | Bullish/Neutro | **Postergar hedge** (segurar para captar alta) |
| Alta/Baixa | Divergente | Hedge parcial |
| Filtrada | — | Hedge normal |

### 3.5 Motor de backtest (`src/backtest.py`)
Simulação barra-a-barra com execução realista:
- **Execução no Open seguinte** ao sinal (sinal de `t-1` executa no `Open[t]`) — sem look-ahead.
- **Stop-and-reverse:** ao virar a tendência, fecha a posição atual e abre a oposta.
- **Stop por ATR:** sai se o preço atingir `entry ± k·ATR` (`k`=2.0 por padrão). Após um
  stop, só reentra na mesma direção depois de um novo flip do HiLo.
- **Sizing por risco:** cada trade arrisca uma fração do capital (`risk_per_trade`=1%),
  dimensionada pela distância do stop.
- **Custos reais:** slippage (2 ticks em cada perna) + comissão por round-trip.

### 3.6 Métricas (`src/metrics.py`)
> ⚠️ **Win rate baixo é normal e esperado.** O HiLo é um seguidor de tendência puro:
> ele perde várias vezes pouco (chicoteadas no lateral) e ganha poucas vezes muito.
> Julgue pela **expectativa** e pelo **profit factor**, não pelo win rate. Veja a análise
> completa em [`docs/relatorio.md`](docs/relatorio.md).

A aba Backtest mostra: **Retorno total**, **Profit factor**, e a contagem de trades
(Longs/Shorts/Stops/Flips/Bars-por-trade), além da curva de capital vs. Buy & Hold e o
histórico de trades exportável em CSV. (CAGR, Sharpe, Max Drawdown e Win rate continuam
calculados em `metrics.py`, apenas não são exibidos no painel.)

---

## 4. Pipeline em lote (CLI)

Para rodar a otimização completa fora do dashboard:

```bash
.venv/bin/python main.py
```

Executa **walk-forward grid search** (treino 70% / teste 30%) sobre `N × k_ATR`,
reporta o desempenho **in-sample vs. out-of-sample** e grava os artefatos em `results/`
(`equity_curve.png`, `heatmap.png`, `signals.png`, `trades.csv`, `summary.json`).

O grid e a divisão treino/teste são definidos em `config.py` (`grid_n`, `grid_k_atr`,
`train_frac`).

---

## 5. Configuração (`config.py`)

Principais parâmetros (todos centralizados na dataclass `Config`):

| Parâmetro | Default | Significado |
|---|---|---|
| `ticker`, `years_back`, `interval` | `SB=F`, 10, `1d` | Fonte de dados |
| `hilo_n_hedge` (min/max) | 20 (10–40) | Janela do módulo de **hedge** |
| `hilo_n_daytrade` (min/max) | 14 (3–20) | Janela do módulo de **day trade** |
| `atr_period`, `atr_k` | 14, 2.0 | Stop por ATR |
| `risk_per_trade` | 0.01 | Risco por trade (1% do capital) |
| `seasonality_*` | ligado | Filtro sazonal (mín. 5 anos, banda morta 0,5%) |
| `grid_n`, `grid_k_atr`, `train_frac` | — | Otimização walk-forward |

---

## 6. Limitações e boas práticas

- **Não é recomendação de investimento.** É uma camada quantitativa de confirmação sobre
  a leitura comercial/fundamental (clima, etanol, dólar, frete).
- **Cuidado com overfitting:** escolha parâmetros por desempenho **out-of-sample** e de uma
  **região estável** do grid (platô), nunca pelo pico in-sample. O `relatorio.md` mostra um
  caso em que o melhor `N` no treino degradou fora da amostra.
- A sazonalidade é look-ahead-free, mas baseada em padrões passados que podem mudar.

---

## 7. Documentação adicional

- [`docs/metodologia.md`](docs/metodologia.md) — guia detalhado do dashboard e da metodologia.
- [`docs/relatorio.md`](docs/relatorio.md) — relatório quantitativo com avaliação de robustez.
