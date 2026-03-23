from __future__ import annotations

import numpy as np
import pandas as pd


def compute_weights(
    shares: pd.DataFrame,
    prices_eur: pd.DataFrame,
    mv_assets: pd.Series,
) -> pd.DataFrame:
    """
    Calcola i pesi di portafoglio per l'attribution.

    w_{i,t} = MV_{i,t} / MV_assets_t

    FIX CRITICO rispetto alla versione precedente:
    Il denominatore era mv_total (asset + cash). Questo era sbagliato:
    - Se hai 50% cash, tutti i pesi si dimezzano e la somma fa ~0.5
    - La somma delle contribuzioni non converge al rendimento del portafoglio
    - Un titolo che sale del 10% con peso "vero" 20% contribuisce 2%,
      ma con peso distorto 10% (per il cash) contribuisce solo 1%: errore netto.

    Ora il denominatore è mv_assets (solo il valore degli asset investiti),
    quindi i pesi sommano sempre a 1 sui giorni in cui sei investito.
    La cash drag (impatto della liquidità sulla performance) non è catturata
    dall'attribution per ticker, ma è visibile nel confronto port vs benchmark.
    """
    shares_al = shares.reindex(prices_eur.index).ffill(limit=5).fillna(0.0)
    mv_asset_matrix = shares_al * prices_eur

    # Usa mv_assets (solo asset, senza cash) come denominatore
    w = mv_asset_matrix.div(mv_assets, axis=0)

    # Dove mv_assets è zero o NaN (nessuna posizione aperta), i pesi sono NaN
    return w


def contribution_daily(
    shares: pd.DataFrame,
    prices_eur: pd.DataFrame,
    mv_assets: pd.Series,
) -> pd.DataFrame:
    """
    Attribution giornaliera per ticker (metodo log-return).

    contrib_{i,t} = w_{i,t-1} * ln(1 + r_{i,t})

    Sommare i log-contributi nel tempo è coerente con la composizione
    dei rendimenti: exp(sum(contrib_i)) - 1 ≈ contributo totale del titolo i.

    NOTA: l'attribution è sul rendimento degli asset investiti.
    La cash drag (rendimento perso tenendo liquidità invece di investire)
    non è attribuita a nessun ticker specifico.
    """
    r_assets = prices_eur.pct_change()
    lr_assets = np.log1p(r_assets)  # log(1 + r) per coerenza nella composizione

    w = compute_weights(shares=shares, prices_eur=prices_eur, mv_assets=mv_assets)
    w_prev = w.shift(1)  # pesi di ieri determinano la contribuzione di oggi

    contrib = w_prev * lr_assets
    return contrib


def contribution_total(contrib_daily: pd.DataFrame) -> pd.Series:
    """
    Contribuzione totale per ticker sull'intero periodo.

    Converte la somma dei log-contributi in rendimento percentuale:
    total_i = exp(sum_t contrib_{i,t}) - 1
    """
    s = contrib_daily.sum(skipna=True)
    return np.expm1(s).sort_values(ascending=False)


def contribution_by_year(contrib_daily: pd.DataFrame) -> pd.DataFrame:
    """
    Attribution aggregata per anno.

    Restituisce un DataFrame con:
    - una riga per ogni anno
    - una colonna per ogni ticker
    - una colonna aggiuntiva `is_partial_year` (True per l'anno corrente)

    FIX rispetto alla versione precedente:
    Aggiunta colonna `is_partial_year` per segnalare che l'anno in corso
    ha meno di 252 giorni: il rendimento mostrato è YTD, non annualizzato.
    Senza questo flag, i numeri dell'anno corrente sembrano bassi e si
    potrebbe confrontarli erroneamente con anni completi.
    """
    df = contrib_daily.copy()
    df.index = pd.to_datetime(df.index)

    current_year = pd.Timestamp.today().year

    summed = df.groupby(df.index.year).sum(min_count=1)
    result = np.expm1(summed)

    # Conta i giorni di trading effettivi per anno
    trading_days_per_year = df.groupby(df.index.year).count().max(axis=1)
    result["is_partial_year"] = trading_days_per_year < 200  # soglia ~anno pieno
    result.loc[current_year, "is_partial_year"] = True  # anno corrente sempre parziale

    return result


def reconcile_lastday_table(
    shares: pd.DataFrame,
    prices_eur: pd.DataFrame,
    cash: pd.Series,
    ticker_ccy: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    Tabella di riconciliazione all'ultimo giorno disponibile.

    Mostra per ogni ticker: azioni detenute, ultimo prezzo EUR, valore totale.
    Aggiunge righe di riepilogo per cash, totale asset e totale portafoglio.
    """
    ticker_ccy = ticker_ccy or {}

    shares_al = shares.reindex(prices_eur.index).ffill(limit=5).fillna(0.0)
    last_day = prices_eur.index.max()

    shares_last = shares_al.loc[last_day]
    prices_last = prices_eur.loc[last_day]
    values_last = shares_last * prices_last

    out = pd.DataFrame(
        {
            "ticker": prices_eur.columns,
            "shares": shares_last.reindex(prices_eur.columns).values,
            "last_price_eur": prices_last.reindex(prices_eur.columns).values,
            "value_eur": values_last.reindex(prices_eur.columns).values,
            "ccy_hint": [ticker_ccy.get(t, "EUR") for t in prices_eur.columns],
        }
    ).sort_values("value_eur", ascending=False)

    cash_last = float(cash.reindex(prices_eur.index).ffill(limit=5).iloc[-1])
    total_assets = float(out["value_eur"].sum())
    total_portfolio = total_assets + cash_last

    summary = pd.DataFrame(
        [
            {
                "ticker": "__CASH__",
                "shares": None,
                "last_price_eur": None,
                "value_eur": cash_last,
                "ccy_hint": "EUR",
            },
            {
                "ticker": "__TOTAL_ASSETS__",
                "shares": None,
                "last_price_eur": None,
                "value_eur": total_assets,
                "ccy_hint": "EUR",
            },
            {
                "ticker": "__TOTAL_PORTFOLIO__",
                "shares": None,
                "last_price_eur": None,
                "value_eur": total_portfolio,
                "ccy_hint": "EUR",
            },
        ]
    )

    return pd.concat([out, summary], ignore_index=True)
