# Portfolio Analytics

Strumento personale per monitorare e analizzare le performance di un portafoglio azionario,
confrontandole con il benchmark S&P 500 Total Return.

Sviluppato in Python con pandas e numpy. I dati di input vengono dall'estratto conto Fineco,
i prezzi di mercato da Yahoo Finance.

---

## Struttura del progetto

```
portfolio_analytics/
│
├── data/                        ← File di input (non condividere pubblicamente)
│   ├── Lista_Titoli.xlsx        ← Estratto conto movimenti da Fineco
│   ├── isin_ticker.csv          ← Mappa ISIN → ticker Yahoo Finance
│   └── external_cashflows.csv  ← Depositi e prelievi esterni
│
├── cache/                       ← Prezzi scaricati da Yahoo (rigenerabili)
│   ├── prices_close.parquet
│   └── fx_to_eur.parquet
│
├── outputs/                     ← Risultati generati dal programma
│   ├── report_metrics.json      ← Metriche di performance full-period
│   ├── report_daily.csv         ← Serie storica giornaliera
│   ├── report_rolling.csv       ← Metriche rolling su finestra mobile (180gg)
│   ├── reconcile_lastday_by_ticker.csv  ← Posizioni attuali per ticker
│   ├── contrib_daily.csv        ← Contribuzione giornaliera per ticker
│   ├── contrib_total.csv        ← Contribuzione totale per ticker
│   ├── contrib_by_year.csv      ← Contribuzione per anno per ticker
│   └── charts/
│       ├── equity_port_vs_sp500tr.png   ← Curva del capitale
│       ├── drawdown_portfolio.png       ← Drawdown
│       ├── contrib_total_top10.png      ← Top 10 contribuzioni
│       ├── rolling_sharpe.png           ← Sharpe ratio rolling
│       ├── rolling_vol.png              ← Volatilità rolling
│       └── rolling_beta.png             ← Beta rolling
│
└── src/                         ← Codice sorgente
    ├── main.py                  ← Punto di ingresso principale
    ├── config.py                ← Costanti e percorsi
    ├── io_fineco.py             ← Lettura file Fineco
    ├── market_data.py           ← Download prezzi e FX da Yahoo Finance
    ├── portfolio_engine.py      ← Calcolo posizioni, cassa e rendimenti
    ├── attribution.py           ← Attribuzione della performance per titolo
    ├── metrics.py               ← Calcolo metriche (Sharpe, drawdown, rolling, ecc.)
    └── viz.py                   ← Generazione grafici
```

---

## Come si usa

### 1. Preparare i file di input

**`data/isin_ticker.csv`** — mappa ogni titolo dal suo codice ISIN al ticker di Yahoo Finance:
```
isin,ticker
IE0031442068,IUSA.MI
US0378331005,AAPL
```
Per trovare il ticker corretto: vai su [finance.yahoo.com](https://finance.yahoo.com),
cerca il nome del titolo o il suo ISIN, e usa il simbolo mostrato.

**`data/external_cashflows.csv`** — ogni deposito o prelievo sul conto:
```
date,amount_eur,type
2020-09-16,3000,DEPOSIT
2021-03-01,2000,DEPOSIT
2022-01-10,-500,WITHDRAWAL
```
Depositi = numeri positivi. Prelievi = numeri negativi.
La colonna `type` è opzionale ma consigliata per leggibilità.

**Nota sul timing**: l'analisi parte dal **primo trade** nel ledger Fineco, non dal
primo deposito. Se hai depositato denaro prima del primo acquisto, quei fondi vengono
automaticamente portati al primo giorno di trading disponibile.

**`data/Lista_Titoli.xlsx`** — esportato direttamente da Fineco:
Sezione "Dossier Titoli" → "Movimenti" → esporta in Excel.

### 2. Eseguire il programma

```bash
python -m src.main
```

### 3. Aggiornare i dati

```bash
rm cache/prices_close.parquet cache/fx_to_eur.parquet
python -m src.main
```

---

## File di output spiegati

### `report_metrics.json`
Tutte le metriche di performance calcolate sull'intero periodo storico.

### `report_rolling.csv`
Metriche calcolate su finestra mobile di 180 giorni di trading (~9 mesi).
Contiene quattro colonne:
- `rolling_sharpe_180d` — Sharpe ratio negli ultimi 180 giorni
- `rolling_vol_port_180d` — volatilità del portafoglio negli ultimi 180 giorni
- `rolling_vol_bench_180d` — volatilità del benchmark negli ultimi 180 giorni
- `rolling_beta_180d` — beta del portafoglio vs S&P 500 negli ultimi 180 giorni

### `report_daily.csv`
Una riga per ogni giorno di trading con:
- `mv_total_eur` — valore totale del portafoglio (asset + cassa)
- `mv_assets_eur` — solo il valore degli asset (senza cassa)
- `cash_eur` — liquidità disponibile
- `external_flows_eur` — depositi/prelievi di quel giorno
- `port_ret` / `bench_ret` — rendimento giornaliero portafoglio e benchmark
- `port_eq` / `bench_eq` — curva del capitale (indicizzata a 1.0)

### `reconcile_lastday_by_ticker.csv`
Foto del portafoglio all'ultimo giorno disponibile. Da confrontare con Fineco
per verificare che i dati siano corretti.

### `contrib_by_year.csv`
Quanto ha contribuito ogni titolo al rendimento totale, anno per anno.
`is_partial_year = True` indica un anno non completo (es. anno in corso):
il numero mostrato è YTD, non annualizzato.

---

## Metriche spiegate

### Rendimento

| Metrica | Cosa misura |
|---|---|
| `port_ann_return` | CAGR del portafoglio. Quanto cresce in media ogni anno (rendimento composto). |
| `bench_ann_return` | Stesso calcolo per l'S&P 500 Total Return. |
| `xirr_mwr` | Rendimento dal punto di vista dell'investitore, tiene conto del timing dei depositi. |

### Rischio

| Metrica | Cosa misura |
|---|---|
| `port_ann_vol` | Volatilità annualizzata. Quanto oscillano i rendimenti giornalieri. |
| `port_max_drawdown` | Perdita massima dal picco al valle in tutta la storia del portafoglio. |

### Rischio/Rendimento combinati

| Metrica | Cosa misura | Buono se... |
|---|---|---|
| `port_sharpe` | Rendimento in eccesso diviso la volatilità totale. | > 1.0 |
| `port_sortino` | Come Sharpe ma penalizza solo la volatilità negativa. | > 1.0 |
| `port_calmar` | Rendimento annualizzato diviso il max drawdown assoluto. | > 1.0 |

### Metriche attive (portafoglio vs benchmark)

| Metrica | Cosa misura |
|---|---|
| `tracking_error` | Quanto si discostano i rendimenti giornalieri dall'S&P 500. |
| `information_ratio` | Rendimento attivo diviso tracking error. Negativo = sottoperformance vs benchmark. |

### CAPM

| Metrica | Cosa misura |
|---|---|
| `capm_beta` | Sensibilità al mercato. Beta 0.67 = quando il mercato sale del 10%, tu sali ~6.7%. |
| `capm_alpha_annual` | Rendimento generato al di sopra di quello che il beta giustificherebbe. |
| `capm_r2` | Quota dei movimenti spiegata dall'S&P 500. 0.68 = 68% dipende dal mercato. |

### Rolling metrics (finestra mobile 180 giorni)

Le metriche rolling mostrano come il profilo rischio/rendimento è cambiato nel tempo,
invece di collassare tutto in un unico numero per l'intero periodo.

| Metrica | Cosa mostra |
|---|---|
| `rolling_sharpe_180d` | Periodi in cui il portafoglio ha reso bene/male rispetto al rischio preso. |
| `rolling_vol_port_180d` | Regimi di alta/bassa volatilità del portafoglio. |
| `rolling_vol_bench_180d` | Volatilità dell'S&P 500 nello stesso periodo (per confronto). |
| `rolling_beta_180d` | Se il portafoglio sta diventando più o meno sensibile al mercato nel tempo. |

---

## Architettura del codice

Il programma segue un flusso lineare in 14 passi (vedi `main.py`):

```
Input (Fineco + CSV)
    ↓
Download prezzi Yahoo Finance
    ↓
Costruzione calendario di trading
    ↓
Allineamento depositi al calendario
(i depositi pre-primo trade vengono portati al primo giorno disponibile)
    ↓
Conversione valute → EUR
    ↓
Portfolio Engine
  ├── Posizioni giornaliere (quante azioni per ogni giorno)
  ├── Cassa giornaliera (trade + depositi esterni)
  └── Market value + rendimenti TWR
    ↓
Metriche full-period
    ↓
Rolling metrics (finestra 180gg)
    ↓
Attribution per ticker
    ↓
Grafici e file di output
```

---

## Note tecniche

**Forward fill limitato a 5 giorni**: prezzi mancanti vengono propagati per massimo 5 giorni.
Oltre quella soglia il valore diventa NaN per segnalare il problema esplicitamente.

**Assunzione sul timing dei flussi**: i depositi esterni sono assunti arrivare a fine giornata.

**Depositi pre-calendario**: i depositi precedenti al primo trade vengono automaticamente
assegnati al primo giorno di trading disponibile.

**Dividendi**: i dividendi in cash aumentano la cassa. Se Fineco li reinveste automaticamente
appaiono come BUY nel ledger — il sistema li gestisce correttamente in entrambi i casi.

---

## Dipendenze

```bash
pip install pandas numpy scipy yfinance matplotlib openpyxl pyarrow
```