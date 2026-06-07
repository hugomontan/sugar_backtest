from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


@dataclass
class Config:
    ticker: str = "SB=F"
    years_back: int = 10
    interval: str = "1d"

    hilo_n: int = 13

    # Janelas HiLo (N) independentes por módulo. Fixas ao abrir o app,
    # ajustáveis pelos respectivos sliders.
    hilo_n_hedge: int = 20         # módulo de hedge da usina (página HiLo)
    hilo_n_hedge_min: int = 10
    hilo_n_hedge_max: int = 40
    hilo_n_daytrade: int = 14      # módulo de day trade (página Backtest)
    hilo_n_daytrade_min: int = 3
    hilo_n_daytrade_max: int = 20

    atr_period: int = 14
    atr_k: float = 2.0

    initial_capital: float = 100_000.0
    risk_per_trade: float = 0.01

    contract_size_lbs: float = 112_000.0
    tick_size: float = 0.0001
    tick_value_usd: float = 11.20
    commission_per_round_trip: float = 5.0
    slippage_ticks: float = 2.0

    train_frac: float = 0.70
    grid_n: tuple = (5, 8, 10, 13, 15, 20, 25, 30, 40)
    grid_k_atr: tuple = (1.5, 2.0, 2.5, 3.0)

    seasonality_enabled: bool = True
    seasonality_min_years: int = 5
    seasonality_threshold: float = 0.005  # |mean monthly log-ret| below this -> neutral

    trading_days_per_year: int = 252


CONFIG = Config()
