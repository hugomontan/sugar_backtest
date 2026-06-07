# HiLo Sugar — Guia do Dashboard

Painel de suporte à decisão para **hedge de açúcar** baseado no contrato futuro **SB=F** (ICE NY #11). O sistema combina um indicador técnico de tendência (HiLo Activator) com um filtro de **sazonalidade histórica** para sinalizar, a cada dia, se a usina deve **acelerar**, **postergar** ou manter o hedge no ritmo normal.

---

## 1. Para que serve

Toda usina precisa decidir **quando travar preço** das vendas futuras de açúcar. Travar cedo demais em mercado de alta = abrir mão de prêmio. Travar tarde demais em mercado de baixa = perder receita.

Este painel responde, em uma tela:

1. **Qual a tendência atual do açúcar?** (alta, baixa, indefinida)
2. **O mês corrente é historicamente bullish ou bearish?**
3. **Dado os dois sinais juntos, o que fazer com o hedge hoje?**

Não substitui análise fundamental (clima, política de etanol, dólar, frete). É uma **camada quantitativa de confirmação** sobre a leitura comercial da usina.

---

## 2. Metodologia

### 2.1 Fonte de dados

- **Ticker:** SB=F (sugar #11 futuros, Yahoo Finance)
- **Periodicidade:** diária (OHLC)
- **Histórico:** ~10 anos
- **Atualização:** cache de 1h; botão "Atualizar preços" força refresh

### 2.2 Indicador principal — HiLo Activator (Krausz)

O HiLo é um indicador de tendência baseado em **duas médias móveis**:

- `SMA_High(N)` = média móvel das **máximas** dos últimos N dias → atua como **resistência**
- `SMA_Low(N)`  = média móvel das **mínimas** dos últimos N dias → atua como **suporte**

**Estado de tendência (stateful flip):**

| Evento no fechamento | Nova tendência |
|---|---|
| `Close > SMA_High` | **ALTA** (+1) — activator passa a seguir a `SMA_Low` |
| `Close < SMA_Low`  | **BAIXA** (−1) — activator passa a seguir a `SMA_High` |
| Caso contrário     | mantém o estado anterior |

A tendência só vira quando o **fechamento rompe a banda oposta** — isso evita ruído intra-dia e gera sinais mais limpos que cruzamentos de média tradicionais.

**Parâmetro `N` (janela):** default = **13 dias**. Ajustável no slider lateral entre 5 e 40.
- N baixo (5–10): mais sensível, mais flips, melhor para mercado lateral curto
- N alto (20–40): mais lento, segura tendência por mais tempo, menos whipsaws

### 2.3 Filtro sazonal (walk-forward, sem look-ahead)

Açúcar tem **ciclo sazonal forte**: safra Centro-Sul (abril–dezembro) pressiona preços, entressafra (janeiro–março) tende a apoiar. O painel quantifica isso assim:

1. Para cada mês do calendário (Jan, Fev, ..., Dez), calcula a **média histórica do retorno mensal logarítmico** do açúcar.
2. Usa **apenas anos estritamente anteriores** ao mês corrente (`expanding mean` com `shift(1)`) — garante que o sinal é **livre de viés de futuro**.
3. Exige no mínimo **5 anos** de histórico para emitir um viés (`seasonality_min_years`).
4. Aplica um **dead-band** de ±0.5% (`seasonality_threshold`): médias dentro desse intervalo são tratadas como **neutras**.

Resultado: cada dia recebe um viés sazonal ∈ {−1 (bearish), 0 (neutro), +1 (bullish)}.

### 2.4 Combinação dos sinais → Recomendação

A recomendação do dia é uma matriz cruzando os dois sinais:

| Tendência HiLo | Sazonal     | Recomendação        | Lógica |
|---|---|---|---|
| **Baixa**  | Bearish / Neutro | **ACELERAR HEDGE**   | Tudo aponta pra baixo → trava preço **agora** antes de cair mais |
| **Alta**   | Bullish / Neutro | **POSTERGAR HEDGE**  | Tudo aponta pra cima → segura a venda pra capturar valorização |
| **Alta**   | Bearish          | **HEDGE PARCIAL**    | Sinais divergentes → camadas, aguardar próximo flip |
| **Baixa**  | Bullish          | **HEDGE PARCIAL**    | Sinais divergentes → camadas, aguardar próximo flip |
| **Indefinida** | qualquer     | **HEDGE NORMAL**     | Sem sinal claro → segue cronograma linear de safra |

> **Importante:** O painel **não opera sozinho**. Ele sinaliza viés. A decisão de quantas sacas travar, em que data e a que preço continua sendo da mesa comercial.

### 2.5 Stop de proteção (usado no backtest)

Para a simulação histórica, cada posição tem um **stop baseado em ATR** (Average True Range, Wilder, período 14):

- Distância do stop = `k × ATR` no momento da entrada (default `k = 2.0`)
- Stop é **estático** (não trailing) até a posição encerrar

Sai por três motivos: `flip` (HiLo inverteu), `stop` (ATR foi atingido), `end` (fim da série).

### 2.6 Sizing (gestão de risco)

Cada trade arrisca **1% do capital** (`risk_per_trade = 0.01`). O número de contratos é calculado para que, se o stop for atingido, a perda seja exatamente esse 1% — ajustando automaticamente o tamanho à volatilidade do momento (ATR maior → menos contratos).

### 2.7 Custos de execução modelados

- Contrato SB #11: **112.000 lbs**, tick `0.0001`, valor do tick **US$ 11,20**
- **Slippage:** 2 ticks na entrada + 2 ticks na saída
- **Comissão:** US$ 5 por contrato por round-trip
- Custos descontados do P&L de cada trade

---

## 3. Como ler o painel — tela por tela

### 3.1 Cabeçalho preto (topo)

- **HiLo Sugar** — nome do sistema
- **Preço de fechamento** mais recente do SB=F (cents/lb)
- **Variação % do dia** — verde se +, vermelho se −
- **Data** da última cotação carregada

### 3.2 Faixa de Recomendação

Caixa colorida com a recomendação do dia:

- **Verde** = postergar (tendência favorável à usina vendedora)
- **Vermelho** = acelerar (proteção urgente)
- **Amarelo** = sinais divergentes → parcial
- **Cinza** = sem sinal → seguir cronograma

À direita, mostra os dois componentes em separado: **HiLo** (ALTA/BAIXA/INDEFINIDA) e **Sazonal** (BULLISH/BEARISH/NEUTRO).

Clique em **"O que isso significa"** para a explicação textual da recomendação.

### 3.3 Aba "HiLo" — visão tática

**Linha de status (4 cartões):**
- **Tendência HiLo** — estado atual com seta ▲ / ▼
- **SMA High (N)** — banda superior em vermelho (resistência)
- **SMA Low (N)** — banda inferior em verde (suporte)
- **Flip target** — preço que precisaria ser rompido (no fechamento) para virar a tendência, com distância em %

**Gráfico principal (12 meses):**
- Candlesticks SB=F em preto
- **Linha vermelha grossa** = SMA das máximas
- **Linha verde grossa** = SMA das mínimas
- **Triângulo verde ▲** = flip para alta naquele dia
- **Triângulo vermelho ▼** = flip para baixa naquele dia
- **Fundo levemente verde/vermelho** = meses com viés sazonal histórico
- **Linha vertical pontilhada** = data corrente

**Painel inferior:**
- **Barras de sazonalidade** — retorno médio histórico de cada mês. Mês corrente em preto, meses bullish em verde, bearish em vermelho.
- **Tabela "Próximos 3 meses"** — preview do viés sazonal pra orientar planejamento de hedge de médio prazo.

### 3.4 Aba "Backtest histórico" — validação

Performance da estratégia nos últimos 10 anos com os parâmetros atuais da sidebar:

| Métrica | O que mede |
|---|---|
| **Retorno total** | Ganho acumulado sobre o capital inicial |
| **Sharpe** | Retorno por unidade de risco (vol). >1 bom, >2 ótimo |
| **Max Drawdown** | Pior queda do pico ao vale (em % do capital) |
| **Win rate** | % de trades vencedores |
| **Profit factor** | Soma de ganhos ÷ soma de perdas. >1.5 = robusto |
| **Nº de trades** | Quantidade total de operações simuladas |
| **Expectancy** | P&L médio por trade em USD |
| **Buy & Hold** | Retorno se simplesmente comprasse e segurasse o SB=F |

O gráfico inferior compara a curva de patrimônio da estratégia (preto) com Buy & Hold (cinza pontilhado).

### 3.5 Sidebar — parâmetros

- **HiLo N** — janela das médias (default 13). Mexa pra testar sensibilidade.
- **ATR k** — multiplicador do stop (default 2.0). Maior = stop mais largo, mais sobrevivência mas perdas individuais maiores.
- **Filtro de sazonalidade** — toggle on/off. Comparar com e sem ajuda a entender o impacto do filtro.
- **Atualizar preços** — força refresh do Yahoo Finance.

---

## 4. Rotina sugerida de uso

**Diária (5 min, antes da abertura ou no fechamento NY):**
1. Abre o painel
2. Lê a faixa de recomendação
3. Se mudou em relação ao dia anterior → discute na mesa
4. Cruza com clima Centro-Sul, dólar e qualquer notícia ICE/ICE NY

**Semanal:**
- Olha gráfico HiLo de 12 meses pra contexto
- Confere se está perto de um flip (cartão "Flip target")

**Mensal (planejamento de safra):**
- Tabela "Próximos 3 meses" pra antecipar janelas favoráveis/desfavoráveis
- Backtest com diferentes `N` pra sentir se o regime mudou

---

## 5. Limitações conhecidas

1. **Modelo de tendência simples.** HiLo captura tendência direcional, não regime de volatilidade. Em mercado lateral muito volátil pode dar muitos flips ruins.
2. **Sazonalidade é média histórica.** Anos atípicos (El Niño forte, choque de etanol, intervenção de governo) podem quebrar o padrão.
3. **Sem fundamentos.** O sistema não enxerga estoques globais, balanço da Índia/Tailândia, FX BRL/USD, frete, política de paridade etanol-açúcar.
4. **Custos modelados são genéricos.** O custo real depende da corretora e do tamanho da operação.
5. **Sinal é diário, no fechamento.** Não é sinal intra-day.

---

## 6. Stack técnica (referência rápida)

- **Linguagem:** Python 3.11+
- **Frontend:** Streamlit + Plotly
- **Dados:** Yahoo Finance via `yfinance`, cache local em parquet
- **Cálculos:** NumPy, pandas
- **Estrutura:**
  - `app.py` — dashboard Streamlit
  - `src/indicators.py` — HiLo + ATR
  - `src/seasonality.py` — viés sazonal walk-forward
  - `src/strategy.py` — combinação dos sinais
  - `src/backtest.py` — motor de simulação
  - `src/metrics.py` — Sharpe, drawdown, win rate, etc.
  - `config.py` — parâmetros default
- **Execução:** `streamlit run app.py` (ou `run_app.bat` / `run_app.sh`)

---

## 7. Glossário rápido

| Termo | Significado |
|---|---|
| **SB=F** | Código do contrato futuro de açúcar #11 na ICE NY |
| **HiLo Activator** | Indicador de tendência baseado em SMAs de máximas e mínimas |
| **SMA** | Simple Moving Average (média móvel simples) |
| **ATR** | Average True Range — medida de volatilidade |
| **Flip** | Mudança de estado da tendência HiLo |
| **Walk-forward** | Cálculo que usa apenas dados anteriores à data alvo (sem look-ahead) |
| **Stop-and-reverse** | Fechar posição e abrir oposta no mesmo bar quando a tendência inverte |
| **Drawdown** | Queda do pico anterior |
| **Sharpe ratio** | Retorno ajustado pelo risco |
| **Profit factor** | Razão entre ganhos totais e perdas totais |

---

> **Resumo em uma frase:** o painel olha pra **tendência técnica** (HiLo) e pro **calendário sazonal** todo dia, e diz se o vento do mercado tá soprando a favor (postergar) ou contra (acelerar) a venda futura de açúcar da usina.
