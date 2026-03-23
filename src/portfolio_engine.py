from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PortfolioSeries:
    calendar: pd.DatetimeIndex
    shares: pd.DataFrame  # azioni detenute per ogni ticker, ogni giorno
    cash: pd.Series  # liquidità totale (EUR)
    mv_assets: pd.Series  # market value degli asset (EUR)
    mv_total: pd.Series  # market value totale = asset + cash (EUR)
    external_flows: pd.Series  # depositi/prelievi esterni (EUR)
    r_twr_daily: pd.Series  # rendimento giornaliero TWR


def build_daily_positions(
    ledger: pd.DataFrame, calendar: pd.DatetimeIndex
) -> pd.DataFrame:
    """
    Costruisce la tabella delle posizioni giornaliere (azioni detenute per ticker).
    Ogni cella = numero di azioni detenute a fine giornata.
    """
    trades = ledger[ledger["shares_delta"].ne(0)].copy()
    if trades.empty:
        return pd.DataFrame(index=calendar)

    piv = trades.pivot_table(
        index="date", columns="ticker", values="shares_delta", aggfunc="sum"
    ).fillna(0.0)

    piv = piv.reindex(calendar).fillna(0.0)
    return piv.cumsum()


def build_cash_total(
    ledger: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    external_flows: pd.Series,
) -> pd.Series:
    """
    Calcola la liquidità giornaliera del portafoglio.

    Flussi interni = cash generato/assorbito da trade e dividendi (dal ledger).
    Flussi esterni = depositi e prelievi dall'esterno (da external_cashflows.csv).
    La somma cumulata dà la cassa disponibile ogni giorno.

    NOTA: INITIAL_CASH rimosso. Il saldo iniziale va inserito come primo
    record in external_cashflows.csv con la data del primo deposito.
    """
    internal = (
        ledger.groupby("date")["cash_flow_eur"].sum().reindex(calendar).fillna(0.0)
    )
    external = external_flows.reindex(calendar).fillna(0.0)
    cash = (internal + external).cumsum()
    cash.name = "cash_eur"
    return cash


def compute_market_values(
    shares: pd.DataFrame, close_eur: pd.DataFrame, cash: pd.Series
) -> tuple[pd.Series, pd.Series]:
    """
    Calcola il market value degli asset e del portafoglio totale.

    FIX rispetto alla versione precedente:
    - ffill con limit=5: se un prezzo manca per più di 5 giorni consecutivi,
      il valore di quel giorno diventa NaN invece di usare un prezzo obsoleto.
      5 giorni = tolleranza per festività e brevi sospensioni di trading.
      Oltre quella soglia, il dato è probabilmente delisting o errore.
    """
    # Forward fill con limite: max 5 giorni senza prezzo prima di segnalare NaN
    shares_al = shares.reindex(close_eur.index).ffill(limit=5).fillna(0.0)
    prices_al = close_eur.reindex(close_eur.index).ffill(limit=5)

    # Giorni in cui ho posizioni aperte ma il prezzo è mancante → invalido
    mask_missing_price = (shares_al > 0) & prices_al.isna()
    invalid_days = mask_missing_price.any(axis=1)

    mv_assets = (shares_al * prices_al).sum(axis=1)
    mv_assets[invalid_days] = pd.NA
    mv_assets.name = "mv_assets_eur"

    cash_al = cash.reindex(close_eur.index).ffill(limit=5).fillna(0.0)
    mv_total = mv_assets + cash_al
    mv_total[invalid_days] = pd.NA
    mv_total.name = "mv_total_eur"

    return mv_assets, mv_total


def compute_twr_returns(mv_total: pd.Series, external_flows: pd.Series) -> pd.Series:
    """
    Calcola i rendimenti giornalieri TWR (Time-Weighted Return).

    Formula: r_t = (MV_t - CF_t) / MV_{t-1} - 1

    ASSUNZIONE SUL TIMING DEI FLUSSI:
    I flussi esterni (depositi/prelievi) sono assunti arrivare a FINE giornata,
    quindi vengono sottratti dal numeratore (MV_t).
    Se nella realtà un deposito arriva a inizio giornata, il denominatore
    dovrebbe essere MV_{t-1} + CF_t — ma questo richiede informazioni
    orarie che tipicamente non abbiamo dagli estratti conto.
    L'errore introdotto è trascurabile su depositi piccoli rispetto al NAV.
    """
    mv = mv_total.astype(float)
    cf = external_flows.reindex(mv.index).fillna(0.0).astype(float)
    prev = mv.shift(1)

    # Rendimento calcolabile solo dove sia prev che mv sono validi
    valid = prev.notna() & mv.notna()

    # DOPO
    r = pd.Series(np.nan, index=mv.index, name="r_twr_daily", dtype=float)
    r[valid] = (mv[valid] - cf[valid]) / prev[valid] - 1.0

    return r


def build_portfolio_series(
    ledger: pd.DataFrame,
    close_eur: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    external_flows: pd.Series,
) -> PortfolioSeries:
    """
    Punto di ingresso principale: costruisce tutte le serie del portafoglio.

    NOTA: il parametro initial_cash è stato rimosso.
    Inserisci il deposito iniziale in external_cashflows.csv.
    """
    shares = build_daily_positions(ledger, calendar)
    cash = build_cash_total(ledger, calendar, external_flows=external_flows)

    close_eur = close_eur.reindex(calendar).ffill(limit=5)
    mv_assets, mv_total = compute_market_values(shares, close_eur, cash)
    r_twr = compute_twr_returns(mv_total, external_flows)

    return PortfolioSeries(
        calendar=calendar,
        shares=shares.reindex(calendar).ffill(limit=5).fillna(0.0),
        cash=cash.reindex(calendar).ffill(limit=5).fillna(0.0),
        mv_assets=mv_assets,
        mv_total=mv_total,
        external_flows=external_flows.reindex(calendar).fillna(0.0),
        r_twr_daily=r_twr,
    )
