from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from config import CONFIG
from src.backtest import run_backtest, trades_to_frame
from src.data import load_prices
from src.indicators import hilo_activator
from src.metrics import summarize
from src.seasonality import monthly_bias


MONTH_PT = {
    1: "Jan", 2: "Fev", 3: "Mar", 4: "Abr", 5: "Mai", 6: "Jun",
    7: "Jul", 8: "Ago", 9: "Set", 10: "Out", 11: "Nov", 12: "Dez",
}

# ============================================================================
# PALETA — minimalista com contraste explícito
# ============================================================================
INK         = "#0A0A0A"   # texto principal (quase preto)
SUBINK      = "#52525B"   # texto secundário (cinza médio, alto contraste em branco)
MUTED       = "#A1A1AA"   # cinza claro para labels
LINE        = "#E4E4E7"   # bordas e gridlines
PAGE_BG     = "#FAFAFA"   # fundo geral da página
CARD_BG     = "#FFFFFF"   # fundo de cartões
BRAND_BG    = "#0A0A0A"   # barra da marca (texto branco vai aqui)
BRAND_FG    = "#FFFFFF"   # texto sobre BRAND_BG

UP          = "#15803D"   # alta (verde escuro, contraste em branco)
DOWN        = "#B91C1C"   # baixa (vermelho escuro, contraste em branco)
WARN        = "#A16207"   # divergência
UP_SOFT     = "#DCFCE7"   # tint verde para fundo
DOWN_SOFT   = "#FEE2E2"   # tint vermelho para fundo
WARN_SOFT   = "#FEF3C7"   # tint amarelo para fundo
NEUTRAL_SOFT= "#F4F4F5"   # tint cinza para fundo

st.set_page_config(
    page_title="HiLo Sugar — SB=F",
    layout="wide",
)

# ============================================================================
# CSS — força tema claro, tipografia limpa, sem branco-em-branco
# ============================================================================
st.markdown(
    f"""
    <style>
      html, body, [class*="css"] {{
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
        color: {INK};
      }}

      [data-testid="stAppViewContainer"] {{ background: {PAGE_BG}; }}
      [data-testid="stHeader"] {{ background: transparent; }}
      .block-container {{
        padding-top: 1rem; padding-bottom: 2rem; max-width: 1380px;
      }}

      h1, h2, h3, h4, h5 {{
        font-weight: 600; letter-spacing: -0.01em; color: {INK};
      }}
      p, li, label, span {{ color: {INK}; }}

      [data-testid="stMetricLabel"] {{
        color: {SUBINK}; font-size: 0.72rem;
        text-transform: uppercase; letter-spacing: 0.08em;
      }}
      [data-testid="stMetricValue"] {{ font-weight: 600; color: {INK}; }}

      hr {{ border: none; border-top: 1px solid {LINE}; margin: 1rem 0; }}

      section[data-testid="stSidebar"] {{
        background: {CARD_BG}; border-right: 1px solid {LINE};
      }}
      section[data-testid="stSidebar"] * {{ color: {INK}; }}
      section[data-testid="stSidebar"] .stCaption,
      section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
        color: {SUBINK};
      }}

      .stTabs [data-baseweb="tab-list"] {{
        gap: 1.8rem; border-bottom: 1px solid {LINE};
      }}
      .stTabs [data-baseweb="tab"] {{
        background: transparent; padding: 0.5rem 0.1rem;
        font-weight: 500; color: {SUBINK};
      }}
      .stTabs [aria-selected="true"] {{
        color: {INK}; border-bottom: 2px solid {INK};
      }}

      .stButton > button,
      .stButton > button * {{
        background: {INK}; color: {BRAND_FG} !important; border: 1px solid {INK};
        font-weight: 500;
      }}
      .stButton > button:hover,
      .stButton > button:hover * {{
        background: #27272A; color: {BRAND_FG} !important;
      }}

      .stExpander {{
        border: 1px solid {LINE}; background: {CARD_BG}; border-radius: 4px;
      }}
      .stExpander * {{ color: {INK}; }}

      /* dataframes em fundo claro */
      [data-testid="stDataFrame"] {{ background: {CARD_BG}; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=3600, show_spinner=False)
def _load(refresh: bool) -> pd.DataFrame:
    return load_prices(refresh=refresh)


@st.cache_data(ttl=3600, show_spinner=False)
def _historical_monthly_returns(_df: pd.DataFrame) -> pd.Series:
    log_ret = np.log(_df["Close"] / _df["Close"].shift(1))
    monthly = log_ret.groupby([_df.index.year, _df.index.month]).sum()
    monthly.index.set_names(["year", "month"], inplace=True)
    return monthly.groupby(level="month").mean() * 100  # em %


@st.cache_data(ttl=3600, show_spinner=False)
def _intramonth_paths(_df: pd.DataFrame, month: int, current_year: int,
                      years_back: int = 10) -> tuple[pd.Series, pd.Series, pd.Series, int]:
    """Retornos acumulados (%) dentro do mês, indexados por dia útil 1..N.

    Retorna (current_path, mean_path, std_path, n_years).
    """
    current_data = _df[(_df.index.year == current_year) & (_df.index.month == month)]
    if not current_data.empty:
        first = current_data["Close"].iloc[0]
        current_path = (current_data["Close"] / first - 1.0) * 100
        current_path.index = pd.RangeIndex(1, len(current_path) + 1)
    else:
        current_path = pd.Series(dtype=float)

    paths = []
    for y in range(current_year - years_back, current_year):
        month_data = _df[(_df.index.year == y) & (_df.index.month == month)]
        if not month_data.empty:
            first = month_data["Close"].iloc[0]
            path = (month_data["Close"] / first - 1.0) * 100
            path.index = pd.RangeIndex(1, len(path) + 1)
            paths.append(path)

    if paths:
        wide = pd.concat(paths, axis=1)
        mean_path = wide.mean(axis=1)
        std_path = wide.std(axis=1).fillna(0.0)
        n_years = len(paths)
    else:
        mean_path = pd.Series(dtype=float)
        std_path = pd.Series(dtype=float)
        n_years = 0

    return current_path, mean_path, std_path, n_years


@st.cache_data(ttl=3600, show_spinner=False)
def _run_backtest_cached(_df: pd.DataFrame, hilo_n: int, seasonality_on: bool):
    """Roda o backtest completo e devolve metricas + tabela de trades.

    O underscore em `_df` impede o Streamlit de tentar hashear o DataFrame
    inteiro; usamos (hilo_n, seasonality_on, ultimo_indice) como chave logica.
    """
    bias = monthly_bias(
        _df,
        min_years=CONFIG.seasonality_min_years,
        threshold=CONFIG.seasonality_threshold,
    ) if seasonality_on else pd.Series(0.0, index=_df.index)

    # Sempre passa bias explícito: zerado desliga o filtro sem mudar o backend.
    result = run_backtest(_df, hilo_n=int(hilo_n), atr_k=CONFIG.atr_k,
                          precomputed_bias=bias)
    summary = summarize(result.equity, result.returns, result.trades)
    trades_df = trades_to_frame(result.trades)

    bh_total_pct = float(result.buy_hold_equity.iloc[-1] /
                         result.buy_hold_equity.iloc[0] - 1.0) * 100

    initial_capital = float(result.equity.iloc[0])
    if not trades_df.empty:
        trades_df = trades_df.copy()
        trades_df["pnl_pct_capital"] = trades_df["pnl_usd"] / initial_capital * 100
        trades_df["points"] = (trades_df["exit_price"] - trades_df["entry_price"]) \
                              * trades_df["direction"]

    return result, summary, trades_df, bh_total_pct, initial_capital


def _current_signal_info(h: pd.DataFrame, df: pd.DataFrame) -> dict:
    """Identifica o ultimo flip do HiLo e calcula P&L em aberto vs Close atual.

    Retorna direcao atual, data do flip, preco teorico de entrada (Open do dia
    seguinte ao flip), preco atual, P&L em aberto em % e dias decorridos.
    """
    trend = h["trend"]
    flips = trend.diff().fillna(0) != 0
    flip_dates = trend[flips & (trend != 0)].index

    direction = int(trend.iloc[-1])
    current_price = float(df["Close"].iloc[-1])

    if len(flip_dates) == 0 or direction == 0:
        return {
            "direction": direction,
            "flip_date": None,
            "entry_price": None,
            "current_price": current_price,
            "pnl_pct": None,
            "days_since": None,
        }

    last_flip = flip_dates[-1]
    flip_loc = df.index.get_loc(last_flip)
    if flip_loc + 1 < len(df):
        entry_price = float(df["Open"].iloc[flip_loc + 1])
    else:
        entry_price = float(df["Close"].iloc[flip_loc])

    pnl_pct = (current_price - entry_price) / entry_price * 100 * direction
    days_since = (df.index[-1] - last_flip).days

    return {
        "direction": direction,
        "flip_date": last_flip,
        "entry_price": entry_price,
        "current_price": current_price,
        "pnl_pct": pnl_pct,
        "days_since": days_since,
    }


def _seasonality_years_info(df: pd.DataFrame) -> tuple[int, str]:
    years = sorted(df.index.year.unique())
    n = len(years)
    if n == 0:
        return 0, "0 anos"
    if n == 1:
        return 1, f"1 ano ({years[0]})"
    return n, f"{n} anos ({years[0]}–{years[-1]})"


def _recommendation(trend: int, bias: float) -> tuple[str, str, str, str, str]:
    """Retorna (label, cor_texto, cor_fundo, tendência_txt, ciclo_txt)."""
    trend_text = {1: "ALTA", -1: "BAIXA", 0: "INDEFINIDA"}[int(trend)]
    if bias > 0:
        cycle_text = "BULLISH"
    elif bias < 0:
        cycle_text = "BEARISH"
    else:
        cycle_text = "NEUTRO"

    if trend == -1 and bias <= 0:
        return "ACELERAR HEDGE", DOWN, DOWN_SOFT, trend_text, cycle_text
    if trend == 1 and bias >= 0:
        return "POSTERGAR HEDGE", UP, UP_SOFT, trend_text, cycle_text
    if trend == 0:
        return "HEDGE NORMAL", SUBINK, NEUTRAL_SOFT, trend_text, cycle_text
    return "HEDGE PARCIAL", WARN, WARN_SOFT, trend_text, cycle_text


def _rec_explanation(label: str) -> str:
    if "ACELERAR" in label:
        return ("Tendência de **baixa** confirmada pelo HiLo e ciclo sazonal **bearish** — "
                "recomendado **antecipar a venda de futuros** (hedge mais agressivo) "
                "para travar preço antes de quedas adicionais.")
    if "POSTERGAR" in label:
        return ("Tendência de **alta** confirmada pelo HiLo e ciclo sazonal **neutro/bullish** — "
                "recomendado **adiar travas adicionais** para capturar potencial valorização. "
                "Manter apenas o hedge mínimo de safra.")
    if "PARCIAL" in label:
        return ("**Sinais divergentes** entre tendência técnica e ciclo sazonal — "
                "recomendado hedge em camadas (não acelerar nem postergar), "
                "aguardar próximo flip do HiLo para confirmar direção.")
    return ("Sem sinal técnico claro no momento (HiLo filtrado por sazonalidade). "
            "Seguir o cronograma de hedge linear da safra.")


# ============================================================================
# GRÁFICO HILO — protagonista
# ============================================================================
def _signal_chart(df: pd.DataFrame, hilo_n: int, bias_series: pd.Series,
                  months_back: int = 12) -> go.Figure:
    h = hilo_activator(df, hilo_n)
    cutoff = df.index.max() - pd.DateOffset(months=months_back)
    view = df.loc[df.index >= cutoff].copy()
    view["sma_high"] = h["sma_high"]
    view["sma_low"]  = h["sma_low"]
    view["trend"]    = h["trend"]
    view["bias"]     = bias_series.reindex(view.index).fillna(0.0)

    fig = make_subplots(rows=1, cols=1)

    # Sombreado sazonal — discreto
    months = view.index.to_period("M").unique()
    for m in months:
        start = max(m.start_time, view.index.min())
        end   = min(m.end_time, view.index.max())
        seg = view.loc[(view.index >= start) & (view.index <= end), "bias"]
        if seg.empty:
            continue
        b = float(seg.iloc[0])
        if b > 0:
            color = "rgba(21, 128, 61, 0.05)"
        elif b < 0:
            color = "rgba(185, 28, 28, 0.05)"
        else:
            continue
        fig.add_vrect(x0=start, x1=end, fillcolor=color, line_width=0, layer="below")

    # Área entre as bandas HiLo — torna o "canal" óbvio
    fig.add_trace(go.Scatter(
        x=view.index, y=view["sma_high"],
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=view.index, y=view["sma_low"],
        fill="tonexty", fillcolor="rgba(10,10,10,0.04)",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))

    # Candles discretos
    fig.add_trace(go.Candlestick(
        x=view.index,
        open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"],
        name="SB=F",
        increasing_line_color=INK, decreasing_line_color=INK,
        increasing_fillcolor="rgba(10,10,10,0)",
        decreasing_fillcolor=INK,
        line=dict(width=1),
        showlegend=False,
    ))

    # Bandas HiLo — bem grossas, protagonistas
    fig.add_trace(go.Scatter(
        x=view.index, y=view["sma_high"],
        name=f"HiLo High · SMA({hilo_n})",
        line=dict(color=DOWN, width=2.8),
        mode="lines",
    ))
    fig.add_trace(go.Scatter(
        x=view.index, y=view["sma_low"],
        name=f"HiLo Low · SMA({hilo_n})",
        line=dict(color=UP, width=2.8),
        mode="lines",
    ))

    # Marcadores de FLIP
    trend = view["trend"]
    flips = trend.diff().fillna(0) != 0
    flip_up   = view[(flips) & (trend == 1)]
    flip_down = view[(flips) & (trend == -1)]

    if not flip_up.empty:
        fig.add_trace(go.Scatter(
            x=flip_up.index, y=flip_up["Low"] * 0.985,
            mode="markers", name="Flip ALTA",
            marker=dict(symbol="triangle-up", size=13, color=UP,
                        line=dict(color="white", width=1.2)),
        ))
    if not flip_down.empty:
        fig.add_trace(go.Scatter(
            x=flip_down.index, y=flip_down["High"] * 1.015,
            mode="markers", name="Flip BAIXA",
            marker=dict(symbol="triangle-down", size=13, color=DOWN,
                        line=dict(color="white", width=1.2)),
        ))

    # Linha vertical no último dia
    last_x = view.index[-1]
    fig.add_vline(x=last_x, line=dict(color=SUBINK, width=1, dash="dot"))

    fig.update_layout(
        height=560,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_rangeslider_visible=False,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, x=0,
            font=dict(size=12, color=INK),
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="x unified",
        plot_bgcolor=CARD_BG,
        paper_bgcolor=CARD_BG,
        font=dict(family="-apple-system, BlinkMacSystemFont, Inter, Segoe UI, Roboto",
                  color=INK, size=12),
    )
    fig.update_yaxes(title_text="USD / lb", gridcolor=LINE, zeroline=False,
                     title_font=dict(color=SUBINK, size=11),
                     tickfont=dict(color=INK))
    fig.update_xaxes(gridcolor=LINE, showspikes=True,
                     spikecolor=SUBINK, spikethickness=1, spikedash="dot",
                     spikemode="across", tickfont=dict(color=INK))
    return fig


def _seasonality_chart(monthly_mean_pct: pd.Series, current_month: int) -> go.Figure:
    colors = []
    for m in range(1, 13):
        v = monthly_mean_pct.get(m, 0.0)
        if m == current_month:
            colors.append(INK)
        elif v > 0.5:
            colors.append(UP)
        elif v < -0.5:
            colors.append(DOWN)
        else:
            colors.append(MUTED)

    fig = go.Figure(go.Bar(
        x=[MONTH_PT[m] for m in range(1, 13)],
        y=[monthly_mean_pct.get(m, 0.0) for m in range(1, 13)],
        marker_color=colors,
        text=[f"{monthly_mean_pct.get(m, 0.0):+.1f}%" for m in range(1, 13)],
        textposition="outside",
        textfont=dict(size=10, color=SUBINK),
    ))
    fig.update_layout(
        height=240,
        margin=dict(l=10, r=10, t=20, b=10),
        plot_bgcolor=CARD_BG,
        paper_bgcolor=CARD_BG,
        showlegend=False,
        font=dict(color=INK, size=11),
    )
    fig.update_yaxes(title_text="Retorno médio (%)", gridcolor=LINE,
                     zeroline=True, zerolinecolor=LINE,
                     title_font=dict(color=SUBINK, size=10),
                     tickfont=dict(color=INK))
    fig.update_xaxes(gridcolor=LINE, showgrid=False, tickfont=dict(color=INK))
    return fig


def _intramonth_chart(current_path: pd.Series, mean_path: pd.Series,
                      std_path: pd.Series, month_name: str,
                      current_year: int) -> go.Figure:
    fig = go.Figure()

    if not mean_path.empty:
        upper = mean_path + std_path
        lower = mean_path - std_path
        fig.add_trace(go.Scatter(
            x=upper.index, y=upper.values,
            line=dict(width=0), showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=lower.index, y=lower.values,
            fill="tonexty", fillcolor="rgba(10,10,10,0.06)",
            line=dict(width=0), name="±1σ histórica",
            hoverinfo="skip", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=mean_path.index, y=mean_path.values,
            name=f"Média histórica ({month_name})",
            line=dict(color=MUTED, width=2, dash="dot"),
            mode="lines",
        ))

    if not current_path.empty:
        last_v = float(current_path.iloc[-1])
        color = UP if last_v >= 0 else DOWN
        fig.add_trace(go.Scatter(
            x=current_path.index, y=current_path.values,
            name=f"{month_name} {current_year}",
            line=dict(color=color, width=2.8),
            mode="lines+markers",
            marker=dict(size=5, color=color),
        ))

    fig.add_hline(y=0, line=dict(color=LINE, width=1))

    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    bgcolor="rgba(0,0,0,0)",
                    font=dict(color=INK, size=12)),
        plot_bgcolor=CARD_BG,
        paper_bgcolor=CARD_BG,
        hovermode="x unified",
        font=dict(color=INK, size=12),
    )
    fig.update_yaxes(title_text="Retorno acumulado (%)", gridcolor=LINE,
                     zeroline=False,
                     title_font=dict(color=SUBINK, size=10),
                     tickfont=dict(color=INK))
    fig.update_xaxes(title_text="Dia útil do mês", gridcolor=LINE,
                     tickfont=dict(color=INK),
                     title_font=dict(color=SUBINK, size=10))
    return fig


def _backtest_trades_chart(df: pd.DataFrame, hilo_n: int, bias_series: pd.Series,
                           trades_df: pd.DataFrame, months_back: int = 12) -> go.Figure:
    """Preço SB=F com entradas/saídas do backtest sobrepostas.

    Mesmo estilo do gráfico HiLo (candles + bandas + sombreado sazonal),
    mas em vez dos flips do indicador mostra os trades executados pelo
    backtest, ligando cada entrada à sua respectiva saída com cor por P&L.
    """
    h = hilo_activator(df, hilo_n)
    cutoff = df.index.max() - pd.DateOffset(months=months_back)
    view = df.loc[df.index >= cutoff].copy()
    view["sma_high"] = h["sma_high"]
    view["sma_low"]  = h["sma_low"]
    view["bias"]     = bias_series.reindex(view.index).fillna(0.0)

    fig = make_subplots(rows=1, cols=1)

    # Sombreado sazonal — discreto
    months = view.index.to_period("M").unique()
    for m in months:
        start = max(m.start_time, view.index.min())
        end   = min(m.end_time, view.index.max())
        seg = view.loc[(view.index >= start) & (view.index <= end), "bias"]
        if seg.empty:
            continue
        b = float(seg.iloc[0])
        if b > 0:
            color = "rgba(21, 128, 61, 0.05)"
        elif b < 0:
            color = "rgba(185, 28, 28, 0.05)"
        else:
            continue
        fig.add_vrect(x0=start, x1=end, fillcolor=color, line_width=0, layer="below")

    # Área entre as bandas HiLo
    fig.add_trace(go.Scatter(
        x=view.index, y=view["sma_high"],
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=view.index, y=view["sma_low"],
        fill="tonexty", fillcolor="rgba(10,10,10,0.04)",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))

    # Candles
    fig.add_trace(go.Candlestick(
        x=view.index,
        open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"],
        name="SB=F",
        increasing_line_color=INK, decreasing_line_color=INK,
        increasing_fillcolor="rgba(10,10,10,0)",
        decreasing_fillcolor=INK,
        line=dict(width=1),
        showlegend=False,
    ))

    # Bandas HiLo — mais finas para não competir com os marcadores de trade
    fig.add_trace(go.Scatter(
        x=view.index, y=view["sma_high"],
        name=f"HiLo High · SMA({hilo_n})",
        line=dict(color=DOWN, width=1.6, dash="dot"),
        mode="lines",
    ))
    fig.add_trace(go.Scatter(
        x=view.index, y=view["sma_low"],
        name=f"HiLo Low · SMA({hilo_n})",
        line=dict(color=UP, width=1.6, dash="dot"),
        mode="lines",
    ))

    # Filtra trades cuja entrada OU saída cai dentro do janela visível
    win_start = view.index.min()
    win_end   = view.index.max()
    if not trades_df.empty:
        t = trades_df.copy()
        t["entry_date"] = pd.to_datetime(t["entry_date"])
        t["exit_date"]  = pd.to_datetime(t["exit_date"])
        mask = (t["exit_date"] >= win_start) & (t["entry_date"] <= win_end)
        t = t.loc[mask]
    else:
        t = trades_df

    # Linhas conectando entrada → saída, coloridas por P&L
    if not t.empty:
        wins_x, wins_y = [], []
        loss_x, loss_y = [], []
        for _, row in t.iterrows():
            xs = [row["entry_date"], row["exit_date"], None]
            ys = [row["entry_price"], row["exit_price"], None]
            if row["pnl_usd"] >= 0:
                wins_x += xs
                wins_y += ys
            else:
                loss_x += xs
                loss_y += ys

        if wins_x:
            fig.add_trace(go.Scatter(
                x=wins_x, y=wins_y, mode="lines",
                line=dict(color=UP, width=1.6),
                name="Trade vencedor", hoverinfo="skip",
                connectgaps=False,
            ))
        if loss_x:
            fig.add_trace(go.Scatter(
                x=loss_x, y=loss_y, mode="lines",
                line=dict(color=DOWN, width=1.6),
                name="Trade perdedor", hoverinfo="skip",
                connectgaps=False,
            ))

        # Marcadores de ENTRADA
        longs  = t[t["direction"] == 1]
        shorts = t[t["direction"] == -1]
        if not longs.empty:
            fig.add_trace(go.Scatter(
                x=longs["entry_date"], y=longs["entry_price"],
                mode="markers", name="Entrada LONG",
                marker=dict(symbol="triangle-up", size=13, color=UP,
                            line=dict(color="white", width=1.2)),
                customdata=np.stack([
                    longs["entry_price"].values,
                    longs["exit_price"].values,
                    longs["pnl_usd"].values,
                ], axis=-1),
                hovertemplate=(
                    "<b>Entrada LONG</b><br>"
                    "%{x|%d/%m/%Y}<br>"
                    "Entry: %{customdata[0]:.2f}<br>"
                    "Exit: %{customdata[1]:.2f}<br>"
                    "P&L: US$ %{customdata[2]:,.0f}<extra></extra>"
                ),
            ))
        if not shorts.empty:
            fig.add_trace(go.Scatter(
                x=shorts["entry_date"], y=shorts["entry_price"],
                mode="markers", name="Entrada SHORT",
                marker=dict(symbol="triangle-down", size=13, color=DOWN,
                            line=dict(color="white", width=1.2)),
                customdata=np.stack([
                    shorts["entry_price"].values,
                    shorts["exit_price"].values,
                    shorts["pnl_usd"].values,
                ], axis=-1),
                hovertemplate=(
                    "<b>Entrada SHORT</b><br>"
                    "%{x|%d/%m/%Y}<br>"
                    "Entry: %{customdata[0]:.2f}<br>"
                    "Exit: %{customdata[1]:.2f}<br>"
                    "P&L: US$ %{customdata[2]:,.0f}<extra></extra>"
                ),
            ))

        # Marcadores de SAÍDA — símbolo varia por motivo
        for reason, symbol, label_pt in [
            ("flip", "circle", "Saída · flip"),
            ("stop", "x",      "Saída · stop ATR"),
            ("end",  "square", "Saída · fim do período"),
        ]:
            exits = t[t["exit_reason"] == reason]
            if exits.empty:
                continue
            colors = [UP if p >= 0 else DOWN for p in exits["pnl_usd"]]
            fig.add_trace(go.Scatter(
                x=exits["exit_date"], y=exits["exit_price"],
                mode="markers", name=label_pt,
                marker=dict(symbol=symbol, size=11, color=colors,
                            line=dict(color="white", width=1.2)),
                customdata=np.stack([
                    exits["entry_price"].values,
                    exits["exit_price"].values,
                    exits["pnl_usd"].values,
                ], axis=-1),
                hovertemplate=(
                    f"<b>{label_pt}</b><br>"
                    "%{x|%d/%m/%Y}<br>"
                    "Entry: %{customdata[0]:.2f}<br>"
                    "Exit: %{customdata[1]:.2f}<br>"
                    "P&L: US$ %{customdata[2]:,.0f}<extra></extra>"
                ),
            ))

    # Linha horizontal no preço atual + linha vertical no último dia
    last_close_val = float(view["Close"].iloc[-1])
    last_x = view.index[-1]
    fig.add_hline(y=last_close_val,
                  line=dict(color=SUBINK, width=1, dash="dash"),
                  annotation_text=f"Preço atual {last_close_val:.2f}",
                  annotation_position="top left",
                  annotation_font=dict(color=SUBINK, size=10))
    fig.add_vline(x=last_x, line=dict(color=SUBINK, width=1, dash="dot"))

    fig.update_layout(
        height=560,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_rangeslider_visible=False,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, x=0,
            font=dict(size=12, color=INK),
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="closest",
        plot_bgcolor=CARD_BG,
        paper_bgcolor=CARD_BG,
        font=dict(family="-apple-system, BlinkMacSystemFont, Inter, Segoe UI, Roboto",
                  color=INK, size=12),
    )
    fig.update_yaxes(title_text="USD / lb", gridcolor=LINE, zeroline=False,
                     title_font=dict(color=SUBINK, size=11),
                     tickfont=dict(color=INK))
    fig.update_xaxes(gridcolor=LINE, showspikes=True,
                     spikecolor=SUBINK, spikethickness=1, spikedash="dot",
                     spikemode="across", tickfont=dict(color=INK))
    return fig


def _equity_chart(equity: pd.Series, buy_hold: pd.Series) -> go.Figure:
    """Curva de equity da estrategia vs Buy & Hold, com subplot de drawdown.

    Ambas as series sao normalizadas para 100 no primeiro ponto, para que o
    eixo Y mostre retorno acumulado em % (linguagem natural para PF).
    """
    eq_norm = equity / equity.iloc[0] * 100
    bh_norm = buy_hold / buy_hold.iloc[0] * 100
    dd = (equity / equity.cummax() - 1.0) * 100

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.72, 0.28], vertical_spacing=0.04,
    )

    fig.add_trace(go.Scatter(
        x=bh_norm.index, y=bh_norm.values,
        name="Buy & Hold SB=F", mode="lines",
        line=dict(color=MUTED, width=1.6, dash="dot"),
        hovertemplate="%{x|%d/%m/%Y}<br>B&H: %{y:.1f}<extra></extra>",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=eq_norm.index, y=eq_norm.values,
        name="Estratégia HiLo", mode="lines",
        line=dict(color=INK, width=2.4),
        hovertemplate="%{x|%d/%m/%Y}<br>Estratégia: %{y:.1f}<extra></extra>",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=dd.index, y=dd.values,
        name="Drawdown", mode="lines",
        line=dict(color=DOWN, width=0.8),
        fill="tozeroy", fillcolor="rgba(185, 28, 28, 0.18)",
        hovertemplate="%{x|%d/%m/%Y}<br>DD: %{y:.2f}%<extra></extra>",
        showlegend=False,
    ), row=2, col=1)

    fig.update_layout(
        height=520,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, x=0,
            font=dict(size=12, color=INK),
            bgcolor="rgba(0,0,0,0)",
        ),
        plot_bgcolor=CARD_BG,
        paper_bgcolor=CARD_BG,
        hovermode="x unified",
        font=dict(family="-apple-system, BlinkMacSystemFont, Inter, Segoe UI, Roboto",
                  color=INK, size=12),
    )
    fig.update_yaxes(title_text="Capital (base 100)", gridcolor=LINE, zeroline=False,
                     title_font=dict(color=SUBINK, size=10),
                     tickfont=dict(color=INK), row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", gridcolor=LINE,
                     zeroline=True, zerolinecolor=LINE,
                     title_font=dict(color=SUBINK, size=10),
                     tickfont=dict(color=INK), row=2, col=1)
    fig.update_xaxes(gridcolor=LINE, tickfont=dict(color=INK), row=1, col=1)
    fig.update_xaxes(gridcolor=LINE, tickfont=dict(color=INK), row=2, col=1)
    return fig


# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.markdown(
        f"<div style='font-size:0.7rem; color:{SUBINK}; letter-spacing:0.12em; "
        f"text-transform:uppercase; margin-bottom:0.4rem;'>Parâmetros</div>",
        unsafe_allow_html=True,
    )
    # A janela de hedge (HiLo) é controlada por um slider dentro da própria aba
    # HiLo. Aqui só garantimos o valor inicial para o cabeçalho/estado atual,
    # que são calculados antes das abas.
    if "win_hedge" not in st.session_state:
        st.session_state["win_hedge"] = CONFIG.hilo_n_hedge
    hilo_n = st.session_state["win_hedge"]
    seasonality_on = st.toggle("Filtro de sazonalidade", value=CONFIG.seasonality_enabled,
                               help="Bloqueia trades contra o ciclo sazonal histórico.")
    st.markdown("<hr/>", unsafe_allow_html=True)
    refresh = st.button("Atualizar preços", use_container_width=True)
    st.caption("Fonte: Yahoo Finance · cache de 1h")


df = _load(refresh=refresh)

# ============================================================================
# ESTADO ATUAL
# ============================================================================
h = hilo_activator(df, hilo_n)
bias = monthly_bias(df, min_years=CONFIG.seasonality_min_years,
                    threshold=CONFIG.seasonality_threshold) if seasonality_on \
       else pd.Series(0.0, index=df.index)

last_close = float(df["Close"].iloc[-1])
prev_close = float(df["Close"].iloc[-2])
day_chg_pct = (last_close / prev_close - 1.0) * 100
last_date = df.index[-1].strftime("%Y-%m-%d")
last_trend = int(h["trend"].iloc[-1])
last_bias  = float(bias.iloc[-1])
current_month = df.index[-1].month

last_sma_high = float(h["sma_high"].iloc[-1])
last_sma_low  = float(h["sma_low"].iloc[-1])
if last_trend == 1:
    flip_target = last_sma_low
    flip_label  = "Flip BAIXA se fechar abaixo de"
    flip_dist_pct = (last_close / last_sma_low - 1.0) * 100
elif last_trend == -1:
    flip_target = last_sma_high
    flip_label  = "Flip ALTA se fechar acima de"
    flip_dist_pct = (last_sma_high / last_close - 1.0) * 100
else:
    flip_target = last_sma_high
    flip_label  = "Aguardando definição"
    flip_dist_pct = 0.0

label, rec_color, rec_bg, trend_text, cycle_text = _recommendation(last_trend, last_bias)

# ============================================================================
# HEADER — barra preta sólida com "HiLo Sugar"
# ============================================================================
chg_sign = "+" if day_chg_pct >= 0 else ""
# Cores claras sobre fundo preto (não usar UP/DOWN escuros sobre INK)
chg_color = "#4ADE80" if day_chg_pct >= 0 else "#F87171"

st.markdown(
    f"""
    <div style="background:{BRAND_BG}; color:{BRAND_FG};
                padding:18px 22px; border-radius:6px;
                display:flex; justify-content:space-between; align-items:center;
                flex-wrap:wrap; gap:1rem;">
      <div>
        <div style="font-size:0.7rem; color:#A1A1AA; letter-spacing:0.18em;
                    text-transform:uppercase; margin-bottom:2px;">
          Açúcar · Futuros SB=F
        </div>
        <div style="font-size:1.7rem; font-weight:700; color:{BRAND_FG};
                    letter-spacing:-0.02em;">HiLo Sugar</div>
      </div>
      <div style="text-align:right;">
        <div style="font-size:2rem; font-weight:700; color:{BRAND_FG}; line-height:1;">
          {last_close:.2f}
          <span style="color:{chg_color}; font-size:1rem; font-weight:600;
                       margin-left:10px;">
            {chg_sign}{day_chg_pct:.2f}%
          </span>
        </div>
        <div style="font-size:0.78rem; color:#A1A1AA; margin-top:6px;
                    letter-spacing:0.04em;">{last_date}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

# ============================================================================
# RECOMENDAÇÃO — fundo tonificado por cor (sem branco sobre branco)
# ============================================================================
st.markdown(
    f"""
    <div style="background:{rec_bg}; border:1px solid {LINE};
                border-left:5px solid {rec_color};
                padding:18px 22px; border-radius:4px;
                display:flex; justify-content:space-between; align-items:center;
                flex-wrap:wrap; gap:1rem;">
      <div>
        <div style="font-size:0.7rem; color:{SUBINK}; letter-spacing:0.14em;
                    text-transform:uppercase;">Recomendação do dia</div>
        <div style="font-size:1.7rem; font-weight:700; color:{rec_color};
                    margin-top:4px; letter-spacing:0.01em;">{label}</div>
      </div>
      <div style="display:flex; gap:2.5rem;">
        <div>
          <div style="font-size:0.68rem; color:{SUBINK}; letter-spacing:0.12em;
                      text-transform:uppercase;">HiLo</div>
          <div style="font-size:1.1rem; font-weight:600; color:{INK}; margin-top:2px;">
            {trend_text}
          </div>
        </div>
        <div>
          <div style="font-size:0.68rem; color:{SUBINK}; letter-spacing:0.12em;
                      text-transform:uppercase;">Sazonal</div>
          <div style="font-size:1.1rem; font-weight:600; color:{INK}; margin-top:2px;">
            {cycle_text}
          </div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("O que isso significa"):
    st.markdown(_rec_explanation(label))

st.write("")

# ============================================================================
# TABS
# ============================================================================
tab_main, tab_backtest, tab_help = st.tabs(["HiLo", "Backtest", "Como ler"])

with tab_main:
    # Janela do módulo de HEDGE — independente da janela de day trade.
    hilo_n = st.slider("Janela Hedge — HiLo N", CONFIG.hilo_n_hedge_min,
                       CONFIG.hilo_n_hedge_max, step=1, key="win_hedge",
                       help="Janela das médias móveis (máximas/mínimas) do módulo de "
                            "hedge da usina. Fixa ao abrir; ajuste livre e independente "
                            "da janela de day trade.")

    # --- Linha de status do HiLo ---
    trend_color = UP if last_trend == 1 else (DOWN if last_trend == -1 else SUBINK)
    trend_bg    = UP_SOFT if last_trend == 1 else (DOWN_SOFT if last_trend == -1 else NEUTRAL_SOFT)
    arrow = "▲" if last_trend == 1 else ("▼" if last_trend == -1 else "—")

    sc1, sc2, sc3, sc4 = st.columns([1.2, 1, 1, 1.3])
    with sc1:
        st.markdown(
            f"""
            <div style="background:{trend_bg}; border:1px solid {LINE};
                        padding:14px 16px; border-radius:4px;">
              <div style="font-size:0.68rem; color:{SUBINK}; letter-spacing:0.12em;
                          text-transform:uppercase;">Tendência HiLo</div>
              <div style="font-size:1.4rem; font-weight:700; color:{trend_color};
                          margin-top:4px;">{arrow} {trend_text}</div>
            </div>
            """, unsafe_allow_html=True,
        )
    with sc2:
        st.markdown(
            f"""
            <div style="background:{CARD_BG}; border:1px solid {LINE};
                        padding:14px 16px; border-radius:4px;">
              <div style="font-size:0.68rem; color:{SUBINK}; letter-spacing:0.12em;
                          text-transform:uppercase;">SMA High ({hilo_n})</div>
              <div style="font-size:1.4rem; font-weight:700; color:{DOWN};
                          margin-top:4px;">{last_sma_high:.2f}</div>
            </div>
            """, unsafe_allow_html=True,
        )
    with sc3:
        st.markdown(
            f"""
            <div style="background:{CARD_BG}; border:1px solid {LINE};
                        padding:14px 16px; border-radius:4px;">
              <div style="font-size:0.68rem; color:{SUBINK}; letter-spacing:0.12em;
                          text-transform:uppercase;">SMA Low ({hilo_n})</div>
              <div style="font-size:1.4rem; font-weight:700; color:{UP};
                          margin-top:4px;">{last_sma_low:.2f}</div>
            </div>
            """, unsafe_allow_html=True,
        )
    with sc4:
        st.markdown(
            f"""
            <div style="background:{CARD_BG}; border:1px solid {LINE};
                        padding:14px 16px; border-radius:4px;">
              <div style="font-size:0.68rem; color:{SUBINK}; letter-spacing:0.12em;
                          text-transform:uppercase;">{flip_label}</div>
              <div style="font-size:1.4rem; font-weight:700; color:{INK};
                          margin-top:4px;">{flip_target:.2f}
                <span style="font-size:0.85rem; color:{SUBINK}; font-weight:500;
                             margin-left:6px;">({flip_dist_pct:+.2f}%)</span>
              </div>
            </div>
            """, unsafe_allow_html=True,
        )

    st.write("")

    # --- Gráfico HiLo (full width) ---
    st.markdown(
        f"<div style='font-size:0.78rem; color:{SUBINK}; letter-spacing:0.1em; "
        f"text-transform:uppercase; margin-bottom:6px;'>"
        f"SB=F · HiLo Activator · 12 meses</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        _signal_chart(df, hilo_n, bias, months_back=12),
        use_container_width=True,
    )

    st.write("")

    # --- Sazonalidade + próximos meses ---
    col_season, col_table = st.columns([2, 1])

    with col_season:
        _, years_label = _seasonality_years_info(df)
        st.markdown(
            f"<div style='font-size:0.78rem; color:{SUBINK}; letter-spacing:0.1em; "
            f"text-transform:uppercase; margin-bottom:6px;'>"
            f"Sazonalidade histórica · média mensal · {years_label}</div>",
            unsafe_allow_html=True,
        )
        monthly_mean = _historical_monthly_returns(df)
        st.plotly_chart(_seasonality_chart(monthly_mean, current_month),
                        use_container_width=True)
        st.caption(
            f"Mês corrente: **{MONTH_PT[current_month]}** "
            f"({monthly_mean.get(current_month, 0.0):+.1f}% média histórica) · "
            f"base: **{years_label}**"
        )

    with col_table:
        st.markdown(
            f"<div style='font-size:0.78rem; color:{SUBINK}; letter-spacing:0.1em; "
            f"text-transform:uppercase; margin-bottom:6px;'>Próximos 3 meses</div>",
            unsafe_allow_html=True,
        )
        next_months = [(current_month % 12) + i for i in range(1, 4)]
        next_months = [(m - 1) % 12 + 1 for m in next_months]
        nm_df = pd.DataFrame({
            "Mês": [MONTH_PT[m] for m in next_months],
            "Média (%)": [f"{monthly_mean.get(m, 0.0):+.2f}" for m in next_months],
            "Viés": ["Bullish" if monthly_mean.get(m, 0.0) > 0.5
                     else "Bearish" if monthly_mean.get(m, 0.0) < -0.5
                     else "Neutro" for m in next_months],
        })
        st.dataframe(nm_df, hide_index=True, use_container_width=True)

    st.write("")

    # --- Desempenho intra-mês: corrente vs média 10 anos ---
    current_year_val = int(df.index[-1].year)
    cur_p, mean_p, std_p, n_y = _intramonth_paths(
        df, current_month, current_year_val, years_back=10,
    )

    if not mean_p.empty:
        st.markdown(
            f"<div style='font-size:0.78rem; color:{SUBINK}; letter-spacing:0.1em; "
            f"text-transform:uppercase; margin-bottom:6px;'>"
            f"Desempenho intra-mês · {MONTH_PT[current_month]} {current_year_val} "
            f"vs média histórica ({n_y} anos)</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            _intramonth_chart(cur_p, mean_p, std_p,
                              MONTH_PT[current_month], current_year_val),
            use_container_width=True,
        )

        if not cur_p.empty:
            day_idx = len(cur_p)
            current_so_far = float(cur_p.iloc[-1])
            hist_same_day = float(mean_p.iloc[min(day_idx, len(mean_p)) - 1])
            hist_full = float(mean_p.iloc[-1])
            delta = current_so_far - hist_same_day
            st.caption(
                f"Acumulado em {MONTH_PT[current_month]}/{current_year_val} "
                f"(dia útil {day_idx}): **{current_so_far:+.2f}%** · "
                f"Média histórica no mesmo dia útil: **{hist_same_day:+.2f}%** · "
                f"Desvio: **{delta:+.2f} pp** · "
                f"Média histórica do mês completo: **{hist_full:+.2f}%**"
            )


with tab_backtest:
    # Janela do módulo de DAY TRADE — independente da janela de hedge (HiLo).
    bt_hilo_n = st.slider("Janela Day Trade — HiLo N", CONFIG.hilo_n_daytrade_min,
                          CONFIG.hilo_n_daytrade_max, value=CONFIG.hilo_n_daytrade,
                          step=1, key="win_daytrade",
                          help="Janela das médias móveis do módulo de day trade. "
                               "Mais sensível (curta) que a de hedge. Fixa ao abrir; "
                               "ajuste livre e independente da janela de hedge.")
    h_bt = hilo_activator(df, bt_hilo_n)

    sig = _current_signal_info(h_bt, df)
    bt_result, bt_summary, bt_trades_df, bh_total_pct, init_capital = \
        _run_backtest_cached(df, bt_hilo_n, seasonality_on)

    # ------------------------------------------------------------------
    # SINAL ATUAL
    # ------------------------------------------------------------------
    st.markdown(
        f"<div style='font-size:0.7rem; color:{SUBINK}; letter-spacing:0.14em; "
        f"text-transform:uppercase; margin:0.3rem 0 0.5rem;'>Sinal atual da estratégia</div>",
        unsafe_allow_html=True,
    )

    pos_dir = sig["direction"]
    if pos_dir == 1:
        pos_text, pos_color, pos_bg, pos_arrow = "LONG", UP, UP_SOFT, "▲"
    elif pos_dir == -1:
        pos_text, pos_color, pos_bg, pos_arrow = "SHORT", DOWN, DOWN_SOFT, "▼"
    else:
        pos_text, pos_color, pos_bg, pos_arrow = "FORA", SUBINK, NEUTRAL_SOFT, "—"

    flip_txt = sig["flip_date"].strftime("%d/%m/%Y") if sig["flip_date"] is not None else "—"
    days_txt = f"{sig['days_since']} dias atrás" if sig["days_since"] is not None else "—"
    entry_txt = f"{sig['entry_price']:.2f}" if sig["entry_price"] is not None else "—"
    pnl_val = sig["pnl_pct"]
    if pnl_val is None:
        pnl_txt = "—"
        pnl_color = SUBINK
    else:
        pnl_txt = f"{pnl_val:+.2f}%"
        pnl_color = UP if pnl_val >= 0 else DOWN

    bc1, bc2, bc3, bc4 = st.columns([1.2, 1.2, 1, 1])
    with bc1:
        st.markdown(
            f"""
            <div style="background:{pos_bg}; border:1px solid {LINE};
                        padding:14px 16px; border-radius:4px;">
              <div style="font-size:0.68rem; color:{SUBINK}; letter-spacing:0.12em;
                          text-transform:uppercase;">Posição teórica</div>
              <div style="font-size:1.4rem; font-weight:700; color:{pos_color};
                          margin-top:4px;">{pos_arrow} {pos_text}</div>
            </div>
            """, unsafe_allow_html=True,
        )
    with bc2:
        st.markdown(
            f"""
            <div style="background:{CARD_BG}; border:1px solid {LINE};
                        padding:14px 16px; border-radius:4px;">
              <div style="font-size:0.68rem; color:{SUBINK}; letter-spacing:0.12em;
                          text-transform:uppercase;">Sinal dado em</div>
              <div style="font-size:1.4rem; font-weight:700; color:{INK};
                          margin-top:4px;">{flip_txt}
                <span style="font-size:0.78rem; color:{SUBINK}; font-weight:500;
                             margin-left:6px;">({days_txt})</span>
              </div>
            </div>
            """, unsafe_allow_html=True,
        )
    with bc3:
        st.markdown(
            f"""
            <div style="background:{CARD_BG}; border:1px solid {LINE};
                        padding:14px 16px; border-radius:4px;">
              <div style="font-size:0.68rem; color:{SUBINK}; letter-spacing:0.12em;
                          text-transform:uppercase;">Entry teórico</div>
              <div style="font-size:1.4rem; font-weight:700; color:{INK};
                          margin-top:4px;">{entry_txt}</div>
            </div>
            """, unsafe_allow_html=True,
        )
    with bc4:
        st.markdown(
            f"""
            <div style="background:{CARD_BG}; border:1px solid {LINE};
                        padding:14px 16px; border-radius:4px;">
              <div style="font-size:0.68rem; color:{SUBINK}; letter-spacing:0.12em;
                          text-transform:uppercase;">P&L em aberto</div>
              <div style="font-size:1.4rem; font-weight:700; color:{pnl_color};
                          margin-top:4px;">{pnl_txt}</div>
            </div>
            """, unsafe_allow_html=True,
        )

    st.caption(
        "P&L em aberto é a variação do preço atual contra o Open do pregão seguinte ao último flip do HiLo "
        "(execução real da estratégia). Não inclui custos do round-trip — esses só entram quando a posição fecha."
    )

    st.write("")

    # ------------------------------------------------------------------
    # COMPARAÇÃO GRANDE — Estratégia vs Buy & Hold
    # ------------------------------------------------------------------
    strat_ret = bt_summary["total_return_pct"]
    if strat_ret > bh_total_pct:
        cmp_color, cmp_bg = UP, UP_SOFT
        cmp_label = "ESTRATÉGIA SUPERIOR"
    elif strat_ret < bh_total_pct:
        cmp_color, cmp_bg = DOWN, DOWN_SOFT
        cmp_label = "ESTRATÉGIA INFERIOR"
    else:
        cmp_color, cmp_bg = SUBINK, NEUTRAL_SOFT
        cmp_label = "EMPATE"

    sample_start = bt_result.equity.index[0].strftime("%m/%Y")
    sample_end = bt_result.equity.index[-1].strftime("%m/%Y")

    st.markdown(
        f"""
        <div style="background:{cmp_bg}; border:1px solid {LINE};
                    border-left:5px solid {cmp_color};
                    padding:18px 22px; border-radius:4px;
                    display:flex; justify-content:space-between; align-items:center;
                    flex-wrap:wrap; gap:1rem;">
          <div>
            <div style="font-size:0.7rem; color:{SUBINK}; letter-spacing:0.14em;
                        text-transform:uppercase;">Performance histórica · {sample_start}–{sample_end}</div>
            <div style="font-size:1.5rem; font-weight:700; color:{cmp_color};
                        margin-top:4px;">{cmp_label}</div>
          </div>
          <div style="display:flex; gap:2.5rem;">
            <div>
              <div style="font-size:0.68rem; color:{SUBINK}; letter-spacing:0.12em;
                          text-transform:uppercase;">Estratégia HiLo</div>
              <div style="font-size:1.6rem; font-weight:700; color:{INK}; margin-top:2px;">
                {strat_ret:+.2f}%
              </div>
            </div>
            <div>
              <div style="font-size:0.68rem; color:{SUBINK}; letter-spacing:0.12em;
                          text-transform:uppercase;">Buy & Hold SB=F</div>
              <div style="font-size:1.6rem; font-weight:700; color:{INK}; margin-top:2px;">
                {bh_total_pct:+.2f}%
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # ------------------------------------------------------------------
    # GRÁFICO — Entradas e saídas vs preço SB=F
    # ------------------------------------------------------------------
    bt_window_label = st.selectbox(
        "Janela do gráfico",
        ["3 meses", "6 meses", "12 meses", "24 meses", "5 anos", "Tudo"],
        index=2,
        key="bt_chart_window",
    )
    _months_map = {
        "3 meses": 3, "6 meses": 6, "12 meses": 12,
        "24 meses": 24, "5 anos": 60,
    }
    if bt_window_label == "Tudo":
        total_days = (df.index.max() - df.index.min()).days
        bt_months_back = max(1, int(total_days / 30) + 1)
    else:
        bt_months_back = _months_map[bt_window_label]

    st.markdown(
        f"<div style='font-size:0.7rem; color:{SUBINK}; letter-spacing:0.14em; "
        f"text-transform:uppercase; margin:0.4rem 0 0.3rem;'>"
        f"Entradas e saídas · SB=F · {bt_window_label.lower()}</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        _backtest_trades_chart(df, bt_hilo_n, bias, bt_trades_df,
                               months_back=bt_months_back),
        use_container_width=True,
        config={"displayModeBar": False},
    )
    st.caption(
        "Triângulos: entradas (▲ LONG, ▼ SHORT). Círculo = saída por flip do HiLo · "
        "X = saída por stop ATR · Quadrado = fim do período. "
        "Linha verde/vermelha liga entrada à saída conforme o trade foi vencedor ou perdedor. "
        "Linha pontilhada horizontal marca o preço atual do SB=F."
    )

    st.write("")

    # ------------------------------------------------------------------
    # MÉTRICAS HISTÓRICAS
    # ------------------------------------------------------------------
    st.markdown(
        f"<div style='font-size:0.7rem; color:{SUBINK}; letter-spacing:0.14em; "
        f"text-transform:uppercase; margin:0.6rem 0 0.5rem;'>Métricas do backtest</div>",
        unsafe_allow_html=True,
    )

    pf = bt_summary["profit_factor"]
    pf_txt = "∞" if pf == float("inf") else f"{pf:.2f}"
    m1, m2 = st.columns(2)
    m1.metric("Retorno total", f"{bt_summary['total_return_pct']:+.2f}%")
    m2.metric("Profit factor", pf_txt)

    n1, n2, n3, n4, n5, n6 = st.columns(6)
    n1.metric("Trades", f"{bt_summary['n_trades']}")
    n2.metric("Longs", f"{bt_summary['longs']}")
    n3.metric("Shorts", f"{bt_summary['shorts']}")
    n4.metric("Stops", f"{bt_summary['stops']}")
    n5.metric("Flips", f"{bt_summary['flips']}")
    n6.metric("Bars/trade", f"{bt_summary['avg_bars_held']:.1f}")

    st.write("")

    # ------------------------------------------------------------------
    # EQUITY CURVE
    # ------------------------------------------------------------------
    st.markdown(
        f"<div style='font-size:0.7rem; color:{SUBINK}; letter-spacing:0.14em; "
        f"text-transform:uppercase; margin:0.4rem 0 0.3rem;'>Evolução do capital · base 100</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        _equity_chart(bt_result.equity, bt_result.buy_hold_equity),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    # ------------------------------------------------------------------
    # TABELA DE TRADES
    # ------------------------------------------------------------------
    st.markdown(
        f"<div style='font-size:0.7rem; color:{SUBINK}; letter-spacing:0.14em; "
        f"text-transform:uppercase; margin:1rem 0 0.3rem;'>Histórico de trades</div>",
        unsafe_allow_html=True,
    )

    if bt_trades_df.empty:
        st.info("Nenhum trade nesta configuração de parâmetros.")
    else:
        trades_view = bt_trades_df.copy()
        trades_view["entry_date"] = pd.to_datetime(trades_view["entry_date"])
        trades_view["exit_date"] = pd.to_datetime(trades_view["exit_date"])
        trades_view["year"] = trades_view["entry_date"].dt.year

        fc1, fc2, fc3 = st.columns(3)
        years = ["Todos"] + sorted(trades_view["year"].unique().tolist(), reverse=True)
        sel_year = fc1.selectbox("Ano de entrada", years, index=0)
        sel_dir = fc2.selectbox("Direção", ["Todas", "Long", "Short"], index=0)
        sel_res = fc3.selectbox("Resultado", ["Todos", "Ganhos", "Perdas"], index=0)

        flt = trades_view
        if sel_year != "Todos":
            flt = flt[flt["year"] == sel_year]
        if sel_dir == "Long":
            flt = flt[flt["direction"] == 1]
        elif sel_dir == "Short":
            flt = flt[flt["direction"] == -1]
        if sel_res == "Ganhos":
            flt = flt[flt["pnl_usd"] > 0]
        elif sel_res == "Perdas":
            flt = flt[flt["pnl_usd"] < 0]

        display = pd.DataFrame({
            "Entrada": flt["entry_date"].dt.strftime("%d/%m/%Y"),
            "Saída":   flt["exit_date"].dt.strftime("%d/%m/%Y"),
            "Direção": flt["direction"].map({1: "LONG", -1: "SHORT"}),
            "Entry":   flt["entry_price"].round(2),
            "Exit":    flt["exit_price"].round(2),
            "Pontos":  flt["points"].round(2),
            "P&L (%)": flt["pnl_pct_capital"].round(2),
            "Motivo":  flt["exit_reason"].map(
                {"flip": "Flip HiLo", "stop": "Stop ATR", "end": "Fim do período"}
            ),
            "Barras":  flt["bars_held"],
        })

        st.dataframe(display, use_container_width=True, hide_index=True, height=380)

        wins_filt = int((flt["pnl_usd"] > 0).sum())
        total_filt = len(flt)
        wr_filt = (wins_filt / total_filt * 100) if total_filt else 0.0
        sum_pnl_pct = flt["pnl_pct_capital"].sum()
        st.caption(
            f"Filtro atual: **{total_filt} trades** · Win rate: **{wr_filt:.1f}%** "
            f"({wins_filt} ganhos / {total_filt - wins_filt} perdas) · "
            f"Soma de P&L: **{sum_pnl_pct:+.2f}%** sobre o capital."
        )

        csv_bytes = bt_trades_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Baixar todos os trades (CSV)",
            data=csv_bytes,
            file_name=f"trades_hilo_{bt_hilo_n}_{'saz' if seasonality_on else 'nosaz'}.csv",
            mime="text/csv",
        )


with tab_help:
    st.markdown(f"""
##### Como usar este painel

**1. Recomendação do dia**
Combina dois sinais:
- **Tendência HiLo**: o preço de fechamento rompeu a média das máximas (alta) ou a média das mínimas (baixa) dos últimos N dias?
- **Ciclo sazonal**: o mês atual historicamente tende a subir ou cair no açúcar?

| Tendência | Sazonal | Recomendação |
|---|---|---|
| Baixa | Bearish/Neutro | **Acelerar hedge** (vender mais futuros agora) |
| Alta | Bullish/Neutro | **Postergar hedge** (segurar para captar alta) |
| Alta | Bearish | Hedge parcial (sinais divergentes) |
| Baixa | Bullish | Hedge parcial (sinais divergentes) |
| Filtrada | — | Hedge normal (sem sinal claro) |

**2. HiLo N (duas janelas independentes)**
A plataforma tem **dois módulos** com janelas HiLo separadas — alterar uma **não** afeta a outra:
- **Hedge da usina (página HiLo / sidebar):** janela mais longa e estável. Em uso agora: **{hilo_n} pregões**. Fixa em **{CONFIG.hilo_n_hedge}** ao abrir, ajustável de {CONFIG.hilo_n_hedge_min} a {CONFIG.hilo_n_hedge_max} na sidebar.
- **Day trade (página Backtest):** janela mais curta/sensível. Em uso agora: **{bt_hilo_n} pregões**. Fixa em **{CONFIG.hilo_n_daytrade}** ao abrir, ajustável de {CONFIG.hilo_n_daytrade_min} a {CONFIG.hilo_n_daytrade_max} no topo da aba Backtest.

O parâmetro **HiLo N** é o número de **sessões diárias** usadas nas médias móveis da máxima (`SMA High`) e da mínima (`SMA Low`) que formam o canal HiLo.
- Com dados em intervalo **{CONFIG.interval}**, cada unidade de N corresponde a **1 dia útil com negociação** na série — não são dias corridos de calendário.
- A banda superior usa a média das máximas dos últimos **N** pregões; a inferior, a média das mínimas dos mesmos **N** pregões. O flip de tendência ocorre quando o **fechamento** rompe uma dessas bandas.
- O gráfico principal mostra **12 meses** de histórico para visualização; isso é independente da janela N (N só define a “largura” das bandas, não o zoom do gráfico).

**3. Gráfico HiLo (12 meses)**
- **Linha vermelha** = SMA das máximas (banda superior do HiLo) — atua como resistência.
- **Linha verde** = SMA das mínimas (banda inferior do HiLo) — atua como suporte.
- **Triângulo verde para cima** = momento em que o HiLo virou para ALTA.
- **Triângulo vermelho para baixo** = momento em que o HiLo virou para BAIXA.
- **Fundo levemente verde/vermelho** = meses historicamente bullish/bearish.

**4. Sazonalidade (barras)**
Retorno médio do açúcar em cada mês do calendário, sobre toda a série histórica disponível. O mês corrente aparece em preto.

---

> **Importante**: o sistema é uma **ferramenta de suporte à decisão**, não substitui análise fundamental (clima, política de etanol, FX USD/BRL, frete marítimo). Use junto com a inteligência comercial da usina.
    """)
