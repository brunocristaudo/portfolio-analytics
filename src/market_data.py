from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yfinance as yf


@dataclass
class PriceBundle:
    close_native: pd.DataFrame   # prezzi nella valuta originale di quotazione
    close_eur: pd.DataFrame      # prezzi convertiti in EUR
    fx_to_eur: pd.DataFrame      # tassi di cambio EUR per 1 unità di valuta


def _normalize_index_to_date(df: pd.DataFrame) -> pd.DataFrame:
    """Rimuove timezone e normalizza l'indice a mezzanotte (date pure)."""
    out = df.copy()
    out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
    return out


def download_close(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """
    Scarica i prezzi di chiusura da Yahoo Finance per una lista di ticker.
    Restituisce un DataFrame con una colonna per ticker, indice = data.
    """
    tickers = sorted(
        {t for t in tickers if isinstance(t, str) and t.strip() and t != "nan"}
    )
    if not tickers:
        return pd.DataFrame()

    data = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=False,
        actions=False,
        progress=False,
        group_by="column",
        threads=True,
    )

    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"].copy()
    else:
        close = data[["Close"]].copy()
        close.columns = tickers

    close = _normalize_index_to_date(close).sort_index()
    return close


def cache_read_parquet(path: Path) -> pd.DataFrame | None:
    """Legge la cache prezzi da file parquet. Restituisce None se non esiste."""
    if path.exists():
        df = pd.read_parquet(path)
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        return df
    return None


def cache_write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Salva i prezzi in cache parquet."""
    df.to_parquet(path)


def build_trading_calendar(
    reference_series: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DatetimeIndex:
    """
    Costruisce il calendario di trading a partire da una serie di riferimento
    (tipicamente il benchmark S&P 500): include solo i giorni in cui il
    mercato era aperto nell'intervallo [start, end].
    """
    idx = pd.to_datetime(reference_series.index).tz_localize(None).normalize()
    idx = idx[(idx >= start) & (idx <= end)]
    return pd.DatetimeIndex(idx).unique().sort_values()


def align_to_calendar(
    df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    ffill_limit: int = 5,
) -> pd.DataFrame:
    """
    Allinea un DataFrame al calendario di trading con forward fill limitato.

    FIX rispetto alla versione precedente:
    - Aggiunto parametro `ffill_limit` (default 5 giorni).
      Prima il ffill era illimitato: se un ticker smetteva di fare trading
      (delisting, sospensione prolungata), l'ultimo prezzo noto veniva
      propagato indefinitamente, falsando i calcoli di P&L e attribution.
      Con limit=5, oltre 5 giorni senza prezzo il valore diventa NaN,
      segnalando esplicitamente il problema invece di nasconderlo.

    5 giorni è la tolleranza per coprire festività e ponti internazionali.
    """
    if df.empty:
        return pd.DataFrame(index=calendar)
    return df.reindex(calendar).ffill(limit=ffill_limit)


def build_fx_to_eur(calendar: pd.DatetimeIndex, ccy_set: set[str]) -> pd.DataFrame:
    """
    Scarica e costruisce la tabella dei tassi di cambio verso EUR.

    Yahoo Finance fornisce:
      EURUSD=X → USD per 1 EUR → invertiamo per ottenere EUR per 1 USD
      EURGBP=X → GBP per 1 EUR → invertiamo per ottenere EUR per 1 GBP
    """
    fx_tickers: list[str] = []
    if "USD" in ccy_set:
        fx_tickers.append("EURUSD=X")
    if "GBP" in ccy_set:
        fx_tickers.append("EURGBP=X")

    if not fx_tickers:
        return pd.DataFrame(index=calendar)

    fx = download_close(
        fx_tickers,
        start=str(calendar.min().date()),
        end=str((calendar.max() + pd.Timedelta(days=1)).date()),
    )
    fx = align_to_calendar(fx, calendar)

    out = pd.DataFrame(index=calendar)

    if "EURUSD=X" in fx.columns:
        out["USD"] = 1.0 / fx["EURUSD=X"]
    if "EURGBP=X" in fx.columns:
        out["GBP"] = 1.0 / fx["EURGBP=X"]

    return out


def make_price_bundle_eur(
    close_native: pd.DataFrame,
    ticker_currency: dict[str, str],
    fx_cache_path: Path,
) -> PriceBundle:
    """
    Converte tutti i prezzi in EUR usando i tassi di cambio FX.

    ticker_currency: dizionario ticker → valuta di quotazione.
      Valori supportati: "EUR", "USD", "GBP", "GBp" (pence sterline).
      "GBp" viene convertito a GBP dividendo il prezzo per 100,
      poi convertito in EUR come normale GBP.

    La mappa delle valute deve venire da isin_ticker.csv (colonna `currency`),
    NON hardcodata nel codice — vedi main.py per come costruirla.
    """
    calendar = close_native.index
    ticker_ccy = dict(ticker_currency)
    close_eur = close_native.copy()

    # Pence → GBP a livello di prezzo
    for tkr, ccy in list(ticker_ccy.items()):
        if ccy == "GBp" and tkr in close_eur.columns:
            close_eur[tkr] = close_eur[tkr] / 100.0
            ticker_ccy[tkr] = "GBP"

    ccy_set = set(ticker_ccy.values())

    fx_cached = cache_read_parquet(fx_cache_path)
    if fx_cached is None:
        fx_to_eur = build_fx_to_eur(calendar, ccy_set)
        cache_write_parquet(fx_to_eur, fx_cache_path)
    else:
        fx_to_eur = fx_cached.reindex(calendar).ffill(limit=5)

    # Converti ogni ticker non-EUR moltiplicando per il tasso FX
    for tkr in close_eur.columns:
        ccy = ticker_ccy.get(tkr, "EUR")
        if ccy == "EUR":
            continue
        if ccy not in fx_to_eur.columns:
            raise ValueError(
                f"Tasso FX mancante per valuta '{ccy}' (ticker: {tkr}). "
                f"Controlla la colonna 'currency' in isin_ticker.csv."
            )
        close_eur[tkr] = close_eur[tkr] * fx_to_eur[ccy]

    return PriceBundle(
        close_native=close_native, close_eur=close_eur, fx_to_eur=fx_to_eur
    )
