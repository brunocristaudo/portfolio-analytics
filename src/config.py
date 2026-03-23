from dataclasses import dataclass
from pathlib import Path

# Numero di giorni di trading per anno (convenzione standard)
TRADING_DAYS_PER_YEAR = 252

# Tasso risk-free annuale usato per Sharpe ratio (0 = nessun aggiustamento)
# Aggiorna con il tasso BOT/OAT corrente se vuoi un Sharpe più preciso
RISK_FREE_ANNUAL = 0.0

# INITIAL_CASH rimosso: i depositi iniziali sono gestiti tramite external_cashflows.csv


@dataclass(frozen=True)
class Paths:
    root: Path
    data: Path
    cache: Path
    outputs: Path
    charts: Path


def get_paths() -> Paths:
    root = Path(__file__).resolve().parents[1]
    data = root / "data"
    cache = root / "cache"
    outputs = root / "outputs"
    charts = outputs / "charts"

    for p in (data, cache, outputs, charts):
        p.mkdir(parents=True, exist_ok=True)

    return Paths(root=root, data=data, cache=cache, outputs=outputs, charts=charts)
