# Beat_the_market — Is there a tradable signal in public BTC hourly data?

A research project that tests, with strict temporal validation, whether machine-learning models can extract a **tradable** edge from public BTC/USDT hourly candles — and, separately, whether a *predictive signal* exists at all before costs and execution rules enter the picture.

**Bottom line:** a weak but real signal exists on the event "+1% is touched before −1% within 24h" (Information Coefficient up to ~0.11, permutation test at the 100th percentile). It is strong in low volatility, inverted in high volatility, and **no tested combination survives retail trading costs across both market regimes**. This is a demonstrated negative result, not a failed attempt: three model families, two horizons, two feature sets and several execution rules converge on the same answer.

> Paper trading only. Nothing in this project was ever connected to real money, and no live strategy was selected.

---

## Research question and methodology

The project follows the pipeline style of the author's earlier ML project (*Beat_the_bookie*), adapted to time series:

- **Objective:** find the *best* model, not a predetermined one. Logistic Regression, LightGBM and LSTM/GRU compete on the same target, same walk-forward validation, same costs. "None of them beats the baselines after costs" is an acceptable, pre-declared outcome.
- **No leakage, ever:** no shuffle, no random split, no standard k-fold. Walk-forward monthly retraining only; scalers fitted on train windows only; features use past data only (trailing windows, strict shifts); feature windows crossing data gaps are discarded; labels that would mature into the next period are purged.
- **Target, not price:** predicting raw price falls into the persistence trap (R²≈0.99, useless). The target is a **triple-barrier label**: `1` if price touches +1% before −1% within 24h, `0` otherwise (final form). If both barriers are touched inside the same 1h candle, the label is neutral (the intra-candle order is unknowable from OHLC).
- **Signal vs. tradability are separate questions.** A model can rank candles better than chance (signal) and still lose money after costs, timeouts and one-trade-at-a-time execution (tradability). Notebook 07 measures the first; the backtests measure the second.
- **Pre-declared criteria:** every experiment states its success criterion *before* running, selection happens only on the validation year, and the final test was opened exactly once (notebook 05). After that it is "burned": later notebooks report it as descriptive only, never for selection.

## Dataset

- **Source:** Binance Data Collection (`data.binance.vision`), monthly 1h kline ZIPs for BTCUSDT. Raw files are never modified.
- **Coverage:** 2021-01-01 → 2026-10-31, **51,106 hourly candles** (expected 51,120). Timestamps are milliseconds through Dec 2024 and microseconds from Jan 2025 — the merge detects the unit by digit count, never by date, and converts everything to UTC.
- **Gaps:** 14 missing hours in 7 events (real Binance outages), plus 2 flat zero-volume candles immediately before gaps (exchange-halt signature), removed as holes → **16 missing hours total**. Gaps are reported, never filled.
- **QA (notebook 01):** 0 duplicates, 0 incoherent OHLC rows, 0 hourly returns beyond ±20%; hourly return std ≈ 0.62% (typical for BTC).
- **Temporal split (fixed for the whole project):** train 2021–2023 · validation 2024 · final test 2025-01-01 → 2026-10-31 (16,056 candles).
- **Features (15, past-only):** log returns 1/3/6/12/24h, rolling volatility 24h/168h, RSI-14, % distance from SMA 24/168, volume relative to its 168h mean, hour-of-day and day-of-week as sin/cos.

## Project structure

```
.
├── 01_dataset_qa.ipynb          # notebooks live in the project root
├── 02_baselines.ipynb
├── 03_features_models.ipynb
├── 04_lstm.ipynb
├── 05_final_test.ipynb
├── 06_long_horizon.ipynb
├── 07_signal_diagnostics.ipynb
├── 08_ensemble_regime.ipynb
├── 09_orderflow.ipynb
├── merge_binance_klines.py      # builds the merged dataset from the monthly ZIPs
├── BTCUSDT_1h.parquet           # merged dataset (canonical, UTC timestamps)
├── BTCUSDT_1h.csv               # same dataset in CSV form
├── datasets/                    # downloaded monthly Binance ZIPs (raw, never modified)
└── processed/                   # created by notebook 09: walkforward_probs_09.parquet
```

There is no `raw/` folder: the original monthly ZIPs live in `datasets/`, and the merged dataset sits in the project root next to the notebooks. The `processed/` folder appears only from notebook 09, which saves its walk-forward probabilities there for reuse.

## Notebooks

| # | Notebook | What it does |
|---|----------|--------------|
| 01 | `01_dataset_qa.ipynb` | Dataset QA: timeline, gaps, return distribution, volume |
| 02 | `02_baselines.ipynb` | Persistence, always-long and buy-and-hold baselines |
| 03 | `03_features_models.ipynb` | Features + Logistic Regression / LightGBM, target evolution v1→v3 |
| 04 | `04_lstm.ipynb` | LSTM on 24h×15 sequences, same protocol as 03 |
| 05 | `05_final_test.ipynb` | Single opening of the 2025–2026 test with the frozen winner |
| 06 | `06_long_horizon.ipynb` | Longer horizons: 72h ±2% and 168h ±3% targets |
| 07 | `07_signal_diagnostics.ipynb` | Signal existence: AUC, IC, deciles, calibration, regimes, permutation test |
| 08 | `08_ensemble_regime.ipynb` | Ensemble LightGBM+LSTM, volatility filter, ranking entry, calibration |
| 09 | `09_orderflow.ipynb` | +6 order-flow features from raw files (taker buy ratio, n_trades, avg trade size) |

## Key results

### Baselines (notebook 02, test period)

- Persistence RMSE **406.94 USDT** — the bar any price forecast must beat.
- Always-long directional accuracy **50.10%** — the directional bar.
- Buy-and-hold on test: **−17.82%**, Sharpe −0.25, max drawdown −53.74% (the test period is bearish; validation 2024 was +120.31%). Independently verified from first/last close.

### Phase 1 — model race (notebooks 03–05)

The target evolved through three versions: asymmetric barriers (imbalanced classes, LightGBM collapsed to the majority class) → symmetric ±1% with class weights (hourly long/flat backtest churned: 534 trades, −56.07%) → **binary target, no class weights, barrier-aligned backtest** (one trade at a time, exit at TP/SL/24h timeout). Only v3 is methodologically sound; the first two are kept as documented dead ends.

Validation 2024, best configurations (gross / maker 0.02% per side / taker 0.10% per side):

- **LightGBM v3 @ threshold 0.60:** 116 trades, precision 55.17%, **+19.09% / +13.69% / −5.58%** ← frozen winner
- Logistic v3 @ 0.50: 333 trades, 50.45%, +5.55% / −7.61% / −45.79%
- LSTM (seq 48h after tuning): 357 trades, 53.50%, +40.87% gross at 0.50, but no configuration reached the 30-trade minimum at 0.60 — probability calibration at high thresholds is broken.

**Final test (notebook 05, opened once):** LightGBM v3 @ 0.60 → 159 trades, precision **45.91%** (vs 55.17% validation), gross **+2.92%**, maker −3.42%, taker −25.13%. A large part of the 2024 edge was bull-market drift flattering long signals.

**Long horizons (notebook 06)** do not rescue it: LightGBM 72h/±2% wins validation (+33.30% gross, +25.49% maker) and collapses on the descriptive test (−0.02% gross). The hypothesis "LSTM lost because 24h is too short" is tested and not confirmed.

### Signal diagnostics (notebook 07) — the turning point

Measuring predictive information *before* trading changes the picture:

- **The signal exists.** Validation 2024: LightGBM IC (target) **0.0533**, top-vs-bottom decile spread **+11.99 pp**; LSTM seq48 IC 0.0392, spread +7.65 pp. Both pass the pre-declared global criterion (IC > 0 beyond the 95th percentile of 200 label permutations, positive spread, AUC > 0.52). On the descriptive test the ICs are even higher (0.086 / 0.109).
- **But it predicts the barrier event, not the return.** IC vs. future 24h log-return is ≈0 or negative; the top decile touches +1% first more often, then frequently retraces.
- **It is regime-conditional:** strong in the low-volatility tercile (IC 0.107–0.136, spread ≈24 pp), **inverted in high volatility** (IC −0.029 / −0.133).
- **Probabilities are miscalibrated at the top:** when LightGBM says ~70%, the event happens ~50% of the time. The Phase-1 threshold rule (0.60) selected exactly the worst-calibrated zone.

### Ensemble, ranking, regime filter (notebook 08)

- **Ensemble** (simple average of LightGBM + LSTM probabilities; their Spearman correlation is only 0.354): fails the pre-declared adoption criterion on signal metrics (IC 0.0671 vs LightGBM 0.0682) — not adopted as the ranking signal, though it improves log-loss/Brier.
- **Ranking entry + volatility filter** genuinely improves the validation backtest: best variant (ensemble, top-20% ranking, vol filter) 359 trades, 55.71%, **+63.30% gross, Sharpe 2.56, maker +41.46%** vs. threshold control +23.19% / Sharpe 1.96. Phase 1 was indeed judging the signal with its least favourable rule.
- **On the descriptive test, everything collapses again:** no variant is maker-positive (best ≈ −0.1%), executed-trade precision 47–50%, below the ~52% maker breakeven for ±1% barriers.
- **Platt calibration** (walk-forward) does not help: Brier/log-loss slightly worsen on validation and test. Ranking already bypasses the calibration problem.

### Order-flow features (notebook 09)

Adding 6 hourly order-flow features (taker_buy_ratio and its 24h/168h means, relative n_trades, avg trade size and its relative version) **dilutes** the signal: LightGBM Set B IC 0.0319 vs Set A 0.0682 on validation; backtest +24.61% gross vs +61.56% for the control with the same rule. Hourly aggregation destroys microstructure information — at 1h granularity these features are mostly noise correlated with volume.

## Conclusion

On public BTCUSDT hourly data, there is a **weak, real, regime-conditional signal** on the ±1%/24h barrier event — and it is **not tradable** after retail costs (taker 0.10%/side, and maker 0.02%/side in the bearish regime) under any tested model, horizon, feature set or execution rule. The binding constraint is the cost structure relative to a ~+0.05–0.15%/trade gross edge, not model capacity.

What would be needed to go further (out of scope here, in rough order of expected value):

1. **A different market/frequency** — e.g. low-frequency cross-sectional momentum on US equities with Alpaca paper trading: documented effect, negligible cost drag, and a truly blind paper test on future data.
2. **Truly new information** — perpetual-futures funding rates / open interest (available on Binance Vision), which measure positioning rather than price history.
3. **Multi-asset portfolios** — a weak per-asset signal diversifies better across 10–20 assets than in a single-asset sequential backtest.
4. **Fine timeframes (1m/5m)** — where order-flow has physical meaning, but where retail taker costs and latency competition are most punishing.

## How to run

Requirements (Python 3.11+): `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `lightgbm`, `tensorflow`, `scipy`.

1. Download the monthly BTCUSDT 1h ZIPs from Binance Data Collection (`data.binance.vision`, spot monthly klines) into `datasets/` — 70 files for 2021-01 → 2026-10.
2. Run `merge_binance_klines.py` to build `BTCUSDT_1h.parquet` (and the CSV copy) in the project root.
3. Run the notebooks in numeric order, 01 → 09. Each notebook is self-contained given the merged dataset; notebook 09 additionally reads the raw ZIPs from `datasets/` and writes `processed/walkforward_probs_09.parquet`.
4. Notebooks 04, 06, 07, 08, 09 retrain an LSTM/GRU for every monthly walk-forward fold (12 folds for validation, 22 for the descriptive test) — expect minutes-to-tens-of-minutes each on CPU.

## Reproducibility notes

- Python stack: pandas, scikit-learn, LightGBM, TensorFlow/Keras (LSTM/GRU), seed 42 where applicable.
- Walk-forward = monthly refits on matured labels only; the December-2023 warm-up fold defines the ranking reference for January 2024.
- Notebook 08 recomputed walk-forward probabilities instead of reusing notebook 07's, so small numeric differences exist between the two (e.g. LightGBM validation IC 0.0682 in 08/09 vs 0.0533 in 07; reconstructed Phase-1 control 110 trades vs historical 116). Notebook 09 saves its probabilities to `processed/walkforward_probs_09.parquet` for exact reuse.
- The final "Conclusioni" markdown cells of notebooks 03 and 04 are placeholders ("da completare"); their results live in the executed output cells, which is what this README cites. Notebooks 05–09 have completed conclusion cells, and the numbers above match them.
- All cost scenarios are reported side by side (zero / maker 0.02% / taker 0.10% per side) because the gross-vs-net distinction is the project's central finding. Maker fills are assumed perfect in backtest — a known optimistic bias, discussed in the notebooks.
