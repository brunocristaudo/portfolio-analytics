from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt  # pyright: ignore
import matplotlib.ticker as mticker
import pandas as pd


# =============================================================================
# STILE GLOBALE
# Impostazioni comuni a tutti i grafici per coerenza visiva.
# =============================================================================
COLORS = {
    "portfolio": "#2563EB",  # blu
    "benchmark": "#DC2626",  # rosso
    "positive": "#16A34A",  # verde
    "negative": "#DC2626",  # rosso
    "neutral": "#6B7280",  # grigio
    "beta": "#9333EA",  # viola
}


def _apply_common_style(ax: plt.Axes, title: str) -> None:
    """Applica stile comune a tutti i grafici: griglia, titolo, sfondo."""
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# =============================================================================
# GRAFICI STANDARD
# =============================================================================


def plot_equity_curves(
    port_eq: pd.Series,
    bench_eq: pd.Series,
    outpath: Path,
) -> None:
    """
    Grafico della curva del capitale: portafoglio vs S&P 500 Total Return.
    Entrambe le serie sono indicizzate a 1.0 al primo giorno.
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    port_clean = port_eq.dropna()
    bench_clean = bench_eq.dropna()

    ax.plot(
        port_clean.index,
        port_clean.values,
        label="Portfolio",
        color=COLORS["portfolio"],
        linewidth=2,
    )
    ax.plot(
        bench_clean.index,
        bench_clean.values,
        label="S&P 500 TR",
        color=COLORS["benchmark"],
        linewidth=2,
        linestyle="--",
    )

    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}x"))
    ax.legend(fontsize=11)
    _apply_common_style(ax, "Equity Curve — Portfolio vs S&P 500 TR")
    ax.set_xlabel("")

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_drawdown(dd: pd.Series, outpath: Path) -> None:
    """
    Grafico del drawdown del portafoglio nel tempo.
    L'area sotto zero è colorata in rosso per evidenziare i periodi di perdita.
    """
    fig, ax = plt.subplots(figsize=(12, 4))

    dd_clean = dd.dropna()
    ax.fill_between(
        dd_clean.index, dd_clean.values, 0, color=COLORS["negative"], alpha=0.3
    )
    ax.plot(dd_clean.index, dd_clean.values, color=COLORS["negative"], linewidth=1.5)

    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    _apply_common_style(ax, "Portfolio Drawdown")
    ax.set_xlabel("")

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_contribution_bar(
    contrib: pd.Series,
    title: str,
    outpath: Path,
    top_n: int = 10,
) -> None:
    """
    Grafico a barre della contribuzione totale al rendimento per ticker.
    Le barre positive sono verdi, quelle negative rosse.
    Mostra i top_n titoli per contribuzione assoluta.
    """
    s = contrib.dropna().sort_values(ascending=False).head(top_n)
    colors = [COLORS["positive"] if v >= 0 else COLORS["negative"] for v in s]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(s.index, s.values, color=colors, edgecolor="white", linewidth=0.5)

    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
    ax.tick_params(axis="x", rotation=30)
    _apply_common_style(ax, title)

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


# =============================================================================
# GRAFICI ROLLING
# =============================================================================


def plot_rolling_sharpe(
    rolling_df: pd.DataFrame,
    outpath: Path,
    window: int = 180,
) -> None:
    """
    Grafico dello Sharpe Ratio rolling del portafoglio.

    Mostra come il profilo rischio/rendimento è cambiato nel tempo.
    La linea tratteggiata a 0 separa i periodi positivi da quelli negativi.
    La linea a 1.0 indica il livello considerato buono.
    """
    col = f"rolling_sharpe_{window}d"
    if col not in rolling_df.columns:
        return

    fig, ax = plt.subplots(figsize=(12, 4))

    series = rolling_df[col].dropna()
    ax.plot(series.index, series.values, color=COLORS["portfolio"], linewidth=1.8)

    # Linee di riferimento
    ax.axhline(0, color=COLORS["negative"], linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axhline(1.0, color=COLORS["positive"], linestyle="--", linewidth=1.0, alpha=0.7)

    # Colora l'area: verde sopra 0, rosso sotto 0
    ax.fill_between(
        series.index,
        series.values,
        0,
        where=(series.values >= 0),
        color=COLORS["positive"],
        alpha=0.15,
    )
    ax.fill_between(
        series.index,
        series.values,
        0,
        where=(series.values < 0),
        color=COLORS["negative"],
        alpha=0.15,
    )

    _apply_common_style(ax, f"Rolling Sharpe Ratio ({window}-day window)")
    ax.set_xlabel("")

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_rolling_vol(
    rolling_df: pd.DataFrame,
    outpath: Path,
    window: int = 180,
) -> None:
    """
    Grafico della volatilità rolling: portafoglio vs benchmark.

    Mostra quanto è stato volatile il portafoglio rispetto all'S&P 500
    negli ultimi `window` giorni. Quando la linea blu è sotto quella rossa,
    il portafoglio è meno volatile del benchmark.

    FIX: usa ax.plot() invece di series.plot(ax=ax) per evitare il warning
    "This axis already has a converter set" che si generava quando pandas
    e matplotlib si sovrappongono nella gestione dell'asse delle date.
    """
    col_port = f"rolling_vol_port_{window}d"
    col_bench = f"rolling_vol_bench_{window}d"

    if col_port not in rolling_df.columns:
        return

    fig, ax = plt.subplots(figsize=(12, 4))

    port_clean = rolling_df[col_port].dropna()
    ax.plot(
        port_clean.index,
        port_clean.values,
        label="Portfolio",
        color=COLORS["portfolio"],
        linewidth=2,
    )

    if col_bench in rolling_df.columns:
        bench_clean = rolling_df[col_bench].dropna()
        ax.plot(
            bench_clean.index,
            bench_clean.values,
            label="S&P 500 TR",
            color=COLORS["benchmark"],
            linewidth=2,
            linestyle="--",
        )

    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.legend(fontsize=11)
    _apply_common_style(ax, f"Rolling Volatility ({window}-day window)")
    ax.set_xlabel("")

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_rolling_beta(
    rolling_df: pd.DataFrame,
    outpath: Path,
    window: int = 180,
) -> None:
    """
    Grafico del beta rolling del portafoglio vs S&P 500.

    Mostra come è cambiata la sensibilità al mercato nel tempo.
    La linea tratteggiata a 1.0 indica il beta del mercato stesso.
    Beta < 1 = portafoglio difensivo, beta > 1 = portafoglio aggressivo.
    """
    col = f"rolling_beta_{window}d"
    if col not in rolling_df.columns:
        return

    fig, ax = plt.subplots(figsize=(12, 4))

    series = rolling_df[col].dropna()
    ax.plot(series.index, series.values, color=COLORS["beta"], linewidth=1.8)

    # Linee di riferimento
    ax.axhline(
        1.0,
        color=COLORS["neutral"],
        linestyle="--",
        linewidth=1.0,
        alpha=0.7,
        label="Beta = 1 (mercato)",
    )
    ax.axhline(0.0, color=COLORS["neutral"], linestyle=":", linewidth=0.8, alpha=0.5)

    ax.legend(fontsize=10)
    _apply_common_style(ax, f"Rolling Beta vs S&P 500 ({window}-day window)")
    ax.set_xlabel("")

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
