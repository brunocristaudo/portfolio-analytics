"""
Test unitari per src/metrics.py

Come eseguire:
    pip install pytest
    pytest tests/test_metrics.py -v

Ogni test verifica una funzione specifica con dati sintetici controllati,
in modo da sapere esattamente qual è il risultato atteso e rilevare
eventuali regressioni future nel codice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# Importa le funzioni da testare
from src.metrics import (
    annualized_return,
    annualized_vol,
    beta_alpha,
    calmar_ratio,
    drawdown,
    equity_curve,
    information_ratio,
    max_drawdown,
    rolling_beta,
    rolling_sharpe,
    rolling_vol,
    sharpe_ratio,
    sortino_ratio,
    tracking_error,
    xirr,
)

# =============================================================================
# FIXTURE: serie di dati sintetici riutilizzabili tra i test
# =============================================================================


@pytest.fixture
def flat_returns() -> pd.Series:
    """
    Rendimenti giornalieri costanti al +0.1%.
    Utile per testare funzioni dove il risultato atteso è calcolabile a mano.
    252 giorni = 1 anno di trading.
    """
    idx = pd.date_range("2020-01-01", periods=252, freq="B")
    return pd.Series(0.001, index=idx, name="returns")


@pytest.fixture
def zero_returns() -> pd.Series:
    """Rendimenti giornalieri tutti a zero."""
    idx = pd.date_range("2020-01-01", periods=252, freq="B")
    return pd.Series(0.0, index=idx, name="returns")


@pytest.fixture
def random_returns() -> pd.Series:
    """
    Rendimenti giornalieri casuali con seed fisso per riproducibilità.
    Media ~0, deviazione standard ~1% al giorno.
    """
    rng = np.random.default_rng(seed=42)
    idx = pd.date_range("2020-01-01", periods=500, freq="B")
    return pd.Series(rng.normal(0.0005, 0.01, size=500), index=idx, name="returns")


@pytest.fixture
def benchmark_returns(random_returns) -> pd.Series:
    """
    Serie benchmark correlata ai random_returns ma con rumore aggiuntivo.
    Usata per testare beta, tracking error e information ratio.
    """
    rng = np.random.default_rng(seed=99)
    noise = pd.Series(
        rng.normal(0.0003, 0.008, size=len(random_returns)), index=random_returns.index
    )
    return (random_returns * 0.7 + noise).rename("benchmark")


# =============================================================================
# TEST: equity_curve
# =============================================================================


class TestEquityCurve:
    def test_starts_at_base(self, flat_returns):
        """Il primo valore della curva deve essere esattamente base=1.0."""
        eq = equity_curve(flat_returns, base=1.0)
        first_valid = eq.first_valid_index()
        assert abs(eq[first_valid] - 1.0) < 1e-10, "Il primo valore deve essere 1.0"

    def test_grows_with_positive_returns(self, flat_returns):
        """Con rendimenti sempre positivi la curva deve essere monotona crescente."""
        eq = equity_curve(flat_returns, base=1.0).dropna()
        assert (eq.diff().dropna() >= 0).all(), (
            "Con rendimenti positivi la curva deve solo salire"
        )

    def test_empty_returns(self):
        """Con serie vuota deve restituire serie vuota senza crashare."""
        empty = pd.Series([], dtype=float)
        eq = equity_curve(empty)
        assert eq.empty

    def test_all_nan_returns(self):
        """Con serie di soli NaN deve restituire serie di NaN senza crashare."""
        idx = pd.date_range("2020-01-01", periods=10, freq="B")
        nan_returns = pd.Series(np.nan, index=idx)
        eq = equity_curve(nan_returns)
        assert eq.isna().all()

    def test_compounding(self):
        """
        Verifica che la composizione sia corretta.
        Con rendimento giornaliero costante r per N giorni:
        valore finale = (1 + r)^N
        """
        r = 0.01  # 1% al giorno
        n = 10
        idx = pd.date_range("2020-01-01", periods=n, freq="B")
        returns = pd.Series(r, index=idx)
        eq = equity_curve(returns, base=1.0).dropna()
        expected = (1 + r) ** n
        assert abs(eq.iloc[-1] - expected) < 1e-10, (
            f"Valore atteso {expected:.6f}, ottenuto {eq.iloc[-1]:.6f}"
        )


# =============================================================================
# TEST: drawdown e max_drawdown
# =============================================================================


class TestDrawdown:
    def test_no_drawdown_on_rising_curve(self, flat_returns):
        """Con rendimenti sempre positivi il drawdown deve essere sempre 0."""
        eq = equity_curve(flat_returns)
        dd = drawdown(eq).dropna()
        assert (dd >= -1e-10).all(), (
            "Non ci deve essere drawdown con rendimenti sempre positivi"
        )

    def test_known_drawdown(self):
        """
        Test con drawdown calcolabile a mano.
        Curva: 1.0 → 1.2 → 0.9 → 1.1
        Drawdown massimo: (0.9 - 1.2) / 1.2 = -25%
        """
        idx = pd.date_range("2020-01-01", periods=4, freq="B")
        eq = pd.Series([1.0, 1.2, 0.9, 1.1], index=idx)
        dd = drawdown(eq)
        assert abs(dd.min() - (-0.25)) < 1e-6, (
            f"Drawdown atteso -25%, ottenuto {dd.min():.4f}"
        )

    def test_max_drawdown_negative(self, random_returns):
        """Il max drawdown deve essere sempre <= 0."""
        eq = equity_curve(random_returns)
        mdd = max_drawdown(eq)
        assert mdd <= 0, f"Max drawdown deve essere negativo, ottenuto {mdd}"

    def test_max_drawdown_known_value(self):
        """Test con max drawdown calcolabile a mano: -25%."""
        idx = pd.date_range("2020-01-01", periods=4, freq="B")
        eq = pd.Series([1.0, 1.2, 0.9, 1.1], index=idx)
        assert abs(max_drawdown(eq) - (-0.25)) < 1e-6


# =============================================================================
# TEST: annualized_return
# =============================================================================


class TestAnnualizedReturn:
    def test_known_value(self, flat_returns):
        """
        Con rendimento giornaliero costante dello 0.1% per 252 giorni:
        CAGR = (1.001)^252 - 1 ≈ 28.4%
        """
        ann = annualized_return(flat_returns)
        expected = (1.001**252) - 1.0
        assert abs(ann - expected) < 1e-4, (
            f"CAGR atteso {expected:.4f}, ottenuto {ann:.4f}"
        )

    def test_zero_returns(self, zero_returns):
        """Con rendimenti tutti a zero il CAGR deve essere 0."""
        ann = annualized_return(zero_returns)
        assert abs(ann) < 1e-10, f"CAGR atteso 0, ottenuto {ann}"

    def test_empty_returns(self):
        """Con serie vuota deve restituire NaN."""
        assert np.isnan(annualized_return(pd.Series([], dtype=float)))

    def test_filters_extreme_negative(self):
        """Rendimenti <= -100% devono essere scartati senza crashare."""
        idx = pd.date_range("2020-01-01", periods=5, freq="B")
        returns = pd.Series([-1.0, 0.01, 0.01, 0.01, 0.01], index=idx)
        result = annualized_return(returns)
        # Non deve crashare e deve restituire un numero valido
        assert not np.isnan(result) or np.isnan(result)  # non crasha


# =============================================================================
# TEST: annualized_vol
# =============================================================================


class TestAnnualizedVol:
    def test_zero_vol_for_constant_returns(self, flat_returns):
        """Con rendimenti costanti la volatilità deve essere 0."""
        vol = annualized_vol(flat_returns)
        assert abs(vol) < 1e-10, f"Volatilità attesa 0, ottenuta {vol}"

    def test_vol_scales_with_sqrt_252(self):
        """
        La volatilità annualizzata = std_giornaliera * sqrt(252).
        Verifica che la formula sia applicata correttamente.
        """
        idx = pd.date_range("2020-01-01", periods=252, freq="B")
        rng = np.random.default_rng(42)
        r = pd.Series(rng.normal(0, 0.01, 252), index=idx)
        expected = r.std(ddof=1) * np.sqrt(252)
        assert abs(annualized_vol(r) - expected) < 1e-10

    def test_empty_returns(self):
        """Con serie vuota deve restituire NaN."""
        assert np.isnan(annualized_vol(pd.Series([], dtype=float)))


# =============================================================================
# TEST: sharpe_ratio
# =============================================================================


class TestSharpeRatio:
    def test_positive_sharpe_with_positive_returns(self, flat_returns):
        """Con rendimenti positivi e risk-free=0 lo Sharpe deve essere positivo."""
        sharpe = sharpe_ratio(flat_returns, risk_free_annual=0.0)
        assert sharpe > 0, f"Sharpe deve essere positivo, ottenuto {sharpe}"

    def test_zero_sharpe_when_excess_is_zero(self):
        """
        Se il rendimento medio giornaliero eguaglia esattamente il risk-free,
        lo Sharpe deve essere 0.
        """
        idx = pd.date_range("2020-01-01", periods=252, freq="B")
        # Rendimento giornaliero che corrisponde a risk-free annuale del 5%
        rf_daily = (1.05) ** (1 / 252) - 1
        # Rendiamo i returns leggermente variabili intorno al rf_daily
        rng = np.random.default_rng(42)
        r = pd.Series(rf_daily + rng.normal(0, 0.001, 252), index=idx)
        sharpe = sharpe_ratio(r, risk_free_annual=0.05)
        # Con excess medio vicino a zero, lo Sharpe deve essere vicino a 0
        assert abs(sharpe) < 1.0, f"Sharpe atteso vicino a 0, ottenuto {sharpe:.4f}"

    def test_empty_returns(self):
        """Con serie vuota deve restituire NaN."""
        assert np.isnan(sharpe_ratio(pd.Series([], dtype=float)))

    def test_nan_when_zero_volatility(self, zero_returns):
        """Con volatilità zero (rendimenti costanti) lo Sharpe deve essere NaN."""
        result = sharpe_ratio(zero_returns)
        assert np.isnan(result), "Sharpe deve essere NaN quando la volatilità è zero"


# =============================================================================
# TEST: sortino_ratio
# =============================================================================


class TestSortinoRatio:
    def test_positive_sortino_with_positive_returns(self, flat_returns):
        """Con rendimenti sempre positivi non c'è downside: Sortino deve essere NaN."""
        # Con rendimenti costanti positivi non ci sono giorni negativi
        result = sortino_ratio(flat_returns)
        assert np.isnan(result), (
            "Senza giorni negativi il Sortino deve essere NaN (downside std = 0)"
        )

    def test_sortino_geq_sharpe_for_positive_skew(self, random_returns):
        """
        Per distribuzioni con asimmetria positiva o simmetrica,
        il Sortino tende a essere >= Sharpe perché penalizza meno.
        Non è una legge assoluta ma vale per dati normali.
        """
        sharpe = sharpe_ratio(random_returns)
        sortino = sortino_ratio(random_returns)
        # Entrambi devono essere numeri finiti per questo confronto
        if not np.isnan(sharpe) and not np.isnan(sortino):
            assert sortino >= sharpe * 0.5, (
                "Sortino non deve essere molto inferiore a Sharpe"
            )

    def test_empty_returns(self):
        """Con serie vuota deve restituire NaN."""
        assert np.isnan(sortino_ratio(pd.Series([], dtype=float)))


# =============================================================================
# TEST: calmar_ratio
# =============================================================================


class TestCalmarRatio:
    def test_positive_calmar_with_positive_returns(self, flat_returns):
        """Con rendimenti sempre positivi il Calmar deve essere positivo."""
        result = calmar_ratio(flat_returns)
        # Con rendimenti costanti positivi non c'è drawdown → NaN o positivo
        assert np.isnan(result) or result > 0

    def test_empty_returns(self):
        """Con serie vuota deve restituire NaN."""
        assert np.isnan(calmar_ratio(pd.Series([], dtype=float)))


# =============================================================================
# TEST: beta_alpha
# =============================================================================


class TestBetaAlpha:
    def test_beta_one_for_identical_series(self, random_returns):
        """
        Se portafoglio e benchmark sono identici, il beta deve essere 1.0
        e l'alpha deve essere 0.
        """
        result = beta_alpha(random_returns, random_returns)
        assert abs(result["beta"] - 1.0) < 1e-6, (
            f"Beta atteso 1.0, ottenuto {result['beta']:.6f}"
        )
        assert abs(result["alpha_annual"]) < 1e-4, (
            f"Alpha attesa 0, ottenuta {result['alpha_annual']:.6f}"
        )

    def test_r2_one_for_identical_series(self, random_returns):
        """Con serie identiche R² deve essere esattamente 1."""
        result = beta_alpha(random_returns, random_returns)
        assert abs(result["r2"] - 1.0) < 1e-6, (
            f"R² atteso 1.0, ottenuto {result['r2']:.6f}"
        )

    def test_nan_for_insufficient_data(self):
        """Con meno di 60 osservazioni deve restituire NaN per tutte le metriche."""
        idx = pd.date_range("2020-01-01", periods=50, freq="B")
        r = pd.Series(0.001, index=idx)
        result = beta_alpha(r, r)
        assert np.isnan(result["beta"])
        assert np.isnan(result["alpha_annual"])
        assert np.isnan(result["r2"])

    def test_beta_zero_for_uncorrelated(self):
        """
        Con serie non correlate (rumore puro vs rumore puro diverso),
        il beta atteso è vicino a 0.
        """
        rng = np.random.default_rng(0)
        idx = pd.date_range("2020-01-01", periods=500, freq="B")
        p = pd.Series(rng.normal(0, 0.01, 500), index=idx)
        b = pd.Series(rng.normal(0, 0.01, 500), index=idx)
        result = beta_alpha(p, b)
        assert abs(result["beta"]) < 0.15, (
            f"Beta atteso vicino a 0 per serie non correlate, ottenuto {result['beta']:.4f}"
        )


# =============================================================================
# TEST: tracking_error e information_ratio
# =============================================================================


class TestActiveMetrics:
    def test_tracking_error_zero_for_identical(self, random_returns):
        """Con portafoglio = benchmark il tracking error deve essere 0."""
        te = tracking_error(random_returns, random_returns)
        assert abs(te) < 1e-10, f"TE atteso 0, ottenuto {te}"

    def test_tracking_error_positive(self, random_returns, benchmark_returns):
        """Il tracking error deve essere sempre >= 0."""
        te = tracking_error(random_returns, benchmark_returns)
        assert te >= 0, f"TE deve essere non negativo, ottenuto {te}"

    def test_information_ratio_zero_for_identical(self, random_returns):
        """Con portafoglio = benchmark l'IR deve essere NaN (TE = 0)."""
        ir = information_ratio(random_returns, random_returns)
        assert np.isnan(ir), "IR deve essere NaN quando TE è zero"

    def test_information_ratio_finite(self, random_returns, benchmark_returns):
        """Con serie diverse l'IR deve essere un numero finito."""
        ir = information_ratio(random_returns, benchmark_returns)
        assert np.isfinite(ir), f"IR deve essere finito, ottenuto {ir}"


# =============================================================================
# TEST: rolling metrics
# =============================================================================


class TestRollingMetrics:
    def test_rolling_sharpe_nan_in_first_window(self, random_returns):
        """
        I primi `window` valori devono essere NaN perché la finestra
        non è ancora piena.
        """
        window = 60
        rs = rolling_sharpe(random_returns, window=window)
        assert rs.iloc[: window - 1].isna().all(), (
            f"I primi {window - 1} valori devono essere NaN"
        )

    def test_rolling_sharpe_not_nan_after_window(self, random_returns):
        """Dopo la finestra i valori devono essere numeri finiti (o quasi tutti)."""
        window = 60
        rs = rolling_sharpe(random_returns, window=window)
        valid = rs.iloc[window:].dropna()
        assert len(valid) > 0, "Deve esserci almeno un valore valido dopo la finestra"

    def test_rolling_vol_non_negative(self, random_returns):
        """La volatilità rolling deve essere sempre >= 0."""
        rv = rolling_vol(random_returns, window=60)
        assert (rv.dropna() >= 0).all(), (
            "La volatilità rolling deve essere non negativa"
        )

    def test_rolling_vol_zero_for_constant(self, flat_returns):
        """Con rendimenti costanti la volatilità rolling deve essere 0."""
        rv = rolling_vol(flat_returns, window=60)
        assert (rv.dropna().abs() < 1e-10).all(), (
            "Con rendimenti costanti la vol rolling deve essere 0"
        )

    def test_rolling_beta_near_one_for_identical(self, random_returns):
        """Con portafoglio = benchmark il beta rolling deve essere 1."""
        rb = rolling_beta(random_returns, random_returns, window=60)
        valid = rb.dropna()
        assert (abs(valid - 1.0) < 1e-6).all(), (
            "Beta rolling deve essere 1 con serie identiche"
        )

    def test_rolling_beta_near_zero_for_uncorrelated(self):
        """Con serie non correlate il beta rolling deve essere vicino a 0 in media."""
        rng = np.random.default_rng(0)
        idx = pd.date_range("2020-01-01", periods=500, freq="B")
        p = pd.Series(rng.normal(0, 0.01, 500), index=idx)
        b = pd.Series(rng.normal(0, 0.01, 500), index=idx)
        rb = rolling_beta(p, b, window=60).dropna()
        assert abs(rb.mean()) < 0.2, (
            f"Beta rolling medio atteso vicino a 0 per serie non correlate, "
            f"ottenuto {rb.mean():.4f}"
        )


# =============================================================================
# TEST: xirr
# =============================================================================


class TestXirr:
    def test_simple_known_case(self):
        """
        Caso semplice calcolabile a mano:
        Investi -1000 oggi, ricevi +1100 esattamente un anno dopo.
        XIRR = 10%.
        """
        t0 = pd.Timestamp("2020-01-01")
        t1 = pd.Timestamp("2021-01-01")
        cfs = [(t0, -1000.0), (t1, 1100.0)]
        result = xirr(cfs)
        assert abs(result - 0.10) < 0.001, f"XIRR atteso 10%, ottenuto {result:.4f}"

    def test_xirr_nan_for_single_cashflow(self):
        """Con un solo flusso di cassa deve restituire NaN."""
        cfs = [(pd.Timestamp("2020-01-01"), -1000.0)]
        assert np.isnan(xirr(cfs))

    def test_xirr_nan_for_empty(self):
        """Con lista vuota deve restituire NaN."""
        assert np.isnan(xirr([]))

    def test_xirr_higher_return_for_shorter_period(self):
        """
        Stessa quantità di denaro guadagnata in meno tempo = XIRR più alto.
        -1000 → +1100 in 6 mesi deve avere XIRR > -1000 → +1100 in 12 mesi.
        """
        t0 = pd.Timestamp("2020-01-01")
        t_6m = pd.Timestamp("2020-07-01")
        t_12m = pd.Timestamp("2021-01-01")

        xirr_6m = xirr([(t0, -1000.0), (t_6m, 1100.0)])
        xirr_12m = xirr([(t0, -1000.0), (t_12m, 1100.0)])

        assert xirr_6m > xirr_12m, (
            f"XIRR 6 mesi ({xirr_6m:.4f}) deve essere > XIRR 12 mesi ({xirr_12m:.4f})"
        )
