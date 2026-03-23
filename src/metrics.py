from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq, newton

from .config import TRADING_DAYS_PER_YEAR


def equity_curve(returns: pd.Series, base: float = 1.0) -> pd.Series:
    """
    Costruisce la curva del capitale a partire dai rendimenti giornalieri.
    Il primo giorno viene forzato a `base` (es. 1.0) invece di essere NaN.
    """
    r = returns.copy()
    if r.empty:
        return r

    eq = pd.Series(np.nan, index=r.index)
    first_valid = r.first_valid_index()
    if first_valid is None:
        return eq

    r_valid = r.loc[first_valid:]
    compound = (1.0 + r_valid.fillna(0.0)).cumprod() * base
    compound.iloc[0] = base
    eq.loc[first_valid:] = compound
    return eq


def drawdown(equity: pd.Series) -> pd.Series:
    """Drawdown percentuale dalla peak precedente."""
    eq = equity.dropna()
    peak = eq.cummax()
    dd = eq / peak - 1.0
    return dd.reindex(equity.index)


def max_drawdown(equity: pd.Series) -> float:
    """Maximum drawdown (numero negativo, es. -0.25 = -25%)."""
    return float(drawdown(equity).min())


def annualized_return(returns: pd.Series) -> float:
    """Rendimento annualizzato geometrico (CAGR)."""
    r = returns.dropna()
    if r.empty:
        return np.nan
    r = r[r > -1.0]
    if r.empty:
        return np.nan
    total = float((1.0 + r).prod())
    years = len(r) / TRADING_DAYS_PER_YEAR
    if years <= 0 or total <= 0:
        return np.nan
    return float(total ** (1.0 / years) - 1.0)


def annualized_vol(returns: pd.Series) -> float:
    """Volatilità annualizzata (deviazione standard * sqrt(252))."""
    r = returns.dropna()
    if r.empty:
        return np.nan
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def sharpe_ratio(returns: pd.Series, risk_free_annual: float = 0.0) -> float:
    """
    Sharpe Ratio annualizzato.
    Usa ddof=1 (deviazione standard campionaria), convenzione standard
    nelle implementazioni pratiche (es. pyfolio, QuantLib).
    """
    r = returns.dropna()
    if r.empty:
        return np.nan
    rf_daily = (1.0 + risk_free_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess = r - rf_daily
    sd = excess.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return np.nan
    return float(excess.mean() / sd * np.sqrt(TRADING_DAYS_PER_YEAR))


def sortino_ratio(returns: pd.Series, risk_free_annual: float = 0.0) -> float:
    """
    Sortino Ratio annualizzato.
    Come Sharpe ma considera solo la volatilità negativa (downside deviation).
    Più giusto per distribuzioni asimmetriche dei rendimenti.
    """
    r = returns.dropna()
    if r.empty:
        return np.nan
    rf_daily = (1.0 + risk_free_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess = r - rf_daily
    downside = excess[excess < 0]
    if downside.empty:
        return np.nan
    downside_std = downside.std(ddof=1)
    if downside_std == 0 or np.isnan(downside_std):
        return np.nan
    return float(excess.mean() / downside_std * np.sqrt(TRADING_DAYS_PER_YEAR))


def calmar_ratio(returns: pd.Series) -> float:
    """
    Calmar Ratio = rendimento annualizzato / |max drawdown|.
    Misura quanto rendimento ottieni per unità di drawdown massimo sopportato.
    Valori > 1 sono considerati buoni.
    """
    ann_ret = annualized_return(returns)
    eq = equity_curve(returns)
    mdd = max_drawdown(eq)
    if np.isnan(ann_ret) or np.isnan(mdd) or mdd == 0:
        return np.nan
    return float(ann_ret / abs(mdd))


def beta_alpha(port_returns: pd.Series, bench_returns: pd.Series) -> dict[str, float]:
    """
    Stima OLS di beta e alpha rispetto al benchmark.
    Minimo 60 osservazioni per una stima stabile.
    Alpha annualizzata va interpretata con cautela su dati giornalieri.
    """
    df = pd.concat(
        [port_returns.rename("p"), bench_returns.rename("b")], axis=1
    ).dropna()
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    if len(df) < 60:
        return {"beta": np.nan, "alpha_annual": np.nan, "r2": np.nan}
    cov = np.cov(df["p"], df["b"], ddof=1)[0, 1]
    var = np.var(df["b"], ddof=1)
    beta = cov / var if var != 0 else np.nan
    alpha_daily = df["p"].mean() - beta * df["b"].mean()
    alpha_annual = (1.0 + alpha_daily) ** TRADING_DAYS_PER_YEAR - 1.0
    corr = np.corrcoef(df["p"], df["b"])[0, 1]
    r2 = corr**2
    return {"beta": float(beta), "alpha_annual": float(alpha_annual), "r2": float(r2)}


def tracking_error(port_returns: pd.Series, bench_returns: pd.Series) -> float:
    """
    Tracking Error annualizzato = volatilità dei rendimenti attivi (port - bench).
    Alto = stai facendo scelte molto diverse dal benchmark.
    """
    active = (port_returns - bench_returns).dropna()
    if active.empty:
        return np.nan
    return float(active.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def information_ratio(port_returns: pd.Series, bench_returns: pd.Series) -> float:
    """
    Information Ratio = rendimento attivo annualizzato / Tracking Error.
    Valori > 0.5 sono considerati buoni. Negativo = sottoperformance vs benchmark.
    """
    active = (port_returns - bench_returns).dropna()
    if active.empty:
        return np.nan
    te = active.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    if te == 0 or np.isnan(te):
        return np.nan
    return float(active.mean() * TRADING_DAYS_PER_YEAR / te)


# =============================================================================
# ROLLING METRICS
# =============================================================================
# Le metriche rolling calcolano Sharpe, volatilità e beta su una finestra
# mobile di N giorni (default 180 = circa 9 mesi di trading).
#
# Invece di un singolo numero per tutto il periodo storico, ottieni una
# serie temporale che mostra come il profilo rischio/rendimento è cambiato
# nel tempo. Questo è fondamentale per:
#
#   - Identificare periodi di stress (es. Sharpe che crolla nel 2022)
#   - Vedere se il beta sta aumentando o diminuendo nel tempo
#   - Capire se la volatilità è strutturalmente cambiata
#
# I primi `window` giorni sono NaN perché non ci sono ancora abbastanza
# osservazioni per riempire la finestra.
# =============================================================================


def rolling_sharpe(
    returns: pd.Series,
    window: int = 180,
    risk_free_annual: float = 0.0,
) -> pd.Series:
    """
    Sharpe Ratio su finestra mobile di `window` giorni di trading.

    Ogni punto risponde a: "qual era lo Sharpe negli ultimi 180 giorni?"
    Un calo dello Sharpe rolling segnala un periodo di sottoperformance
    corretta per il rischio.

    Parametri:
        window: giorni di trading nella finestra (default 180 ≈ 9 mesi)
        risk_free_annual: tasso risk-free annuale
    """
    rf_daily = (1.0 + risk_free_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess = returns - rf_daily

    roll_mean = excess.rolling(window=window, min_periods=window).mean()
    roll_std = excess.rolling(window=window, min_periods=window).std(ddof=1)

    sharpe = roll_mean / roll_std * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe.name = f"rolling_sharpe_{window}d"
    return sharpe


def rolling_vol(
    returns: pd.Series,
    window: int = 180,
) -> pd.Series:
    """
    Volatilità annualizzata su finestra mobile di `window` giorni.

    Ogni punto risponde a: "quanto era volatile il portafoglio negli
    ultimi 180 giorni?" Utile per identificare regimi di alta/bassa volatilità.

    Parametri:
        window: giorni di trading nella finestra (default 180)
    """
    roll_std = returns.rolling(window=window, min_periods=window).std(ddof=1)
    vol = roll_std * np.sqrt(TRADING_DAYS_PER_YEAR)
    vol.name = f"rolling_vol_{window}d"
    return vol


def rolling_beta(
    port_returns: pd.Series,
    bench_returns: pd.Series,
    window: int = 180,
) -> pd.Series:
    """
    Beta vs benchmark su finestra mobile di `window` giorni.

    Ogni punto risponde a: "quanto era correlato il portafoglio al mercato
    negli ultimi 180 giorni?" Un beta crescente indica esposizione crescente
    al mercato; un beta decrescente indica che il portafoglio si sta
    muovendo sempre più indipendentemente dall'indice.

    Parametri:
        window: giorni di trading nella finestra (default 180)
    """
    df = pd.concat(
        [port_returns.rename("p"), bench_returns.rename("b")], axis=1
    ).dropna()

    roll_cov = df["p"].rolling(window=window, min_periods=window).cov(df["b"])
    roll_var = df["b"].rolling(window=window, min_periods=window).var(ddof=1)

    beta = (roll_cov / roll_var).reindex(port_returns.index)
    beta.name = f"rolling_beta_{window}d"
    return beta


def rolling_metrics_table(
    port_returns: pd.Series,
    bench_returns: pd.Series,
    window: int = 180,
    risk_free_annual: float = 0.0,
) -> pd.DataFrame:
    """
    Calcola tutte le rolling metrics in un unico DataFrame pronti per CSV e grafici.

    Colonne restituite:
        rolling_sharpe_Nd    : Sharpe ratio rolling del portafoglio
        rolling_vol_port_Nd  : Volatilità rolling del portafoglio
        rolling_vol_bench_Nd : Volatilità rolling del benchmark (per confronto)
        rolling_beta_Nd      : Beta rolling del portafoglio vs benchmark

    Parametri:
        port_returns   : rendimenti giornalieri del portafoglio
        bench_returns  : rendimenti giornalieri del benchmark
        window         : giorni nella finestra mobile (default 180)
        risk_free_annual: tasso risk-free annuale
    """
    rs = rolling_sharpe(port_returns, window=window, risk_free_annual=risk_free_annual)

    rv_port = rolling_vol(port_returns, window=window)
    rv_port.name = f"rolling_vol_port_{window}d"

    rv_bench = rolling_vol(bench_returns, window=window)
    rv_bench.name = f"rolling_vol_bench_{window}d"

    rb = rolling_beta(port_returns, bench_returns, window=window)

    df = pd.concat([rs, rv_port, rv_bench, rb], axis=1)
    df.index.name = "Date"
    return df


# =============================================================================
# XIRR
# =============================================================================


def xnpv(rate: float, cashflows: list[tuple[pd.Timestamp, float]]) -> float:
    """Net Present Value con date irregolari (base 365 giorni)."""
    t0 = cashflows[0][0]
    total = 0.0
    for t, cf in cashflows:
        days = (t - t0).days
        total += cf / ((1.0 + rate) ** (days / 365.0))
    return total


def xirr(cashflows: list[tuple[pd.Timestamp, float]], guess: float = 0.1) -> float:
    """
    XIRR: tasso interno di rendimento su flussi a date irregolari.

    Primo tentativo con Newton-Raphson (veloce), fallback con Brent (robusto).
    Se entrambi falliscono restituisce NaN.
    """
    cashflows = sorted(cashflows, key=lambda x: x[0])
    if len(cashflows) < 2:
        return np.nan

    def f(r: float) -> float:
        return xnpv(r, cashflows)

    try:
        result = float(newton(f, guess, maxiter=200))
        if -1.0 < result < 100.0:
            return result
    except Exception:
        pass

    try:
        return float(brentq(f, -0.999, 100.0, maxiter=500))
    except Exception:
        return np.nan
