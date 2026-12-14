# Stochastic Interest Rate Modelling: CIR Implementation & Extension

**Finance Club, IIT Roorkee — Open Projects 2026**

> Implementing, Calibrating, and Extending the Cox-Ingersoll-Ross Model on Real Yield Curve Data

---

## Project Summary

This project implements the **Cox-Ingersoll-Ross (CIR)** short-rate model from scratch, calibrates it on historical zero-coupon bond yield data, and uses it to reconstruct the full yield curve using only the 3-Month yield as input — achieving an out-of-sample flattened R² above the required **0.85 threshold** on both the base model and its CIR++ extension.

| Model | Flattened R² | RMSE | Criterion |
|-------|-------------|------|-----------|
| Base CIR | **0.853** | 25.71 bps | ✓ PASSED |
| CIR++ | **0.882** | 23.01 bps | ✓ PASSED |

---

## Repository Structure

```
.
├── CIR_Interest_Rate_Modelling_Final.ipynb   ← Main notebook (submit this)
├── train_data.csv                      ← Training yields 2016–2024 (9 maturities)
├── test_data.csv                       ← Test actuals 2024–2026 (6M–2Y targets)
├── test_data_3M.csv                    ← 3M yield for test (only allowed input)
└── README.md
```

---

## How to Run

### Google Colab (recommended)

1. Upload all four files to a folder in Google Drive
2. Open `CIR_Interest_Rate_Modelling_Final.ipynb` in Colab
3. Update the three file path variables at the top of **Section A** if needed:
   ```python
   TRAIN_PATH   = 'train_data.csv'
   TEST_PATH    = 'test_data.csv'
   TEST_3M_PATH = 'test_data_3M.csv'
   ```
4. **Runtime → Run all**

The notebook runs top-to-bottom without errors. Calibration (~30 seconds) is the only slow step.

### Local (Jupyter)

```bash
pip install numpy pandas scipy matplotlib scikit-learn seaborn
jupyter notebook CIR_Interest_Rate_Modelling_Final.ipynb
```

---

## Notebook Walkthrough

### Section 0 — Environment Setup
Imports all required libraries and sets global plot styling.

### Section A — Data Engineering and Preprocessing
Loads the three CSV files and applies a four-step cleaning pipeline to each:
1. Parse dates and sort chronologically
2. Replace zero/negative yields with NaN (economically impossible)
3. Winsorise at the 1st–99th percentile to suppress extreme outliers
4. Linearly interpolate remaining gaps; forward/back fill at edges

Also produces a 3×3 grid of historical yield time-series and a full correlation heatmap across all 9 maturities. All pairwise correlations exceed 0.95, which is the empirical justification for using a single-factor model.

### Section B — CIR Model: Theory and Calibration

**The SDE:**

$$dr_t = \kappa(\theta - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t$$

**Closed-form yield formula:**

$$y(r_t, \tau) = \frac{B(\tau)\,r_t - \ln A(\tau)}{\tau}, \qquad \gamma = \sqrt{\kappa^2 + 2\sigma^2}$$

The linear dependence of the yield on $r_t$ is what makes single-input prediction possible.

**Two calibration methods are implemented and compared:**

- `calibrate_cir_ols` — discretises the SDE as an AR(1) regression on the 3M time series. Fast and transparent; shown for comparison and to diagnose sensitivity to methodology.
- `calibrate_cir_cross_section` — minimises flattened MSE across all training dates and all target maturities simultaneously using multi-start Nelder-Mead. This is the primary calibration used for prediction because it directly optimises the prediction objective.

### Section C — Yield Curve Prediction (Out-of-Sample)

On each test day, the model receives **only the 3-Month yield** and analytically reconstructs yields at 6M, 9M, 1Y, and 2Y. No re-calibration, no test data leakage.

**Evaluation metric:** flattened R² — all (date, maturity) pairs are pooled into a single flat array before `r2_score` is called. This is the single pass/fail criterion, not an average of per-maturity scores.

Outputs include:
- Per-maturity R², RMSE, and signed bias in basis points
- 2×2 time-series chart: Actual vs Predicted for each maturity
- 1×4 scatter chart: Predicted vs Actual with identity line

### Section D — Model Extension: CIR++

The base CIR cannot exactly fit an arbitrary initial term structure. The CIR++ extension (Brigo & Mercurio, 2001) adds a maturity-specific deterministic shift $\varphi(\tau)$:

$$y^{\text{CIR++}}(\tau) = y^{\text{CIR}}(\tau) + \varphi(\tau)$$

$\varphi(\tau)$ is estimated as the **median residual** per maturity across the training set, making it robust to outlier periods. The median is preferred over the mean to avoid contamination from the extreme low-rate episode of 2020–2021.

Outputs include:
- Shift values in basis points per maturity
- Before/after R² comparison table
- 2×2 time-series chart showing Actual, Base CIR, and CIR++ on the same axes

### Section E — Critical Analysis

Covers five key questions from the problem statement:

1. **Calibration sensitivity** — why cross-sectional OLS outperforms time-series OLS for the prediction task
2. **Feller condition in practice** — rolling 1-year OLS shows the condition under different market regimes, with red shading when violated
3. **Systematic biases** — the 2Y maturity underperforms because the test period features yield curve inversion, a regime the single-factor CIR cannot natively reproduce
4. **Single-factor limitation** — all yields driven by one $W_t$ implies perfect instantaneous correlation, which breaks down during structural shifts
5. **What CIR++ fixes** — removes persistent level bias but cannot adapt dynamically to regime changes; a rolling $\varphi_t(\tau)$ would further improve performance

Final visualisation compares yield curve shapes from the training period (upward-sloping, 2018–2023) against the test period (flat/inverted, 2024–2026).

---

## Key Results

```
=================================================================
FINAL PERFORMANCE SUMMARY  (Evaluation metric: Flattened R²)
=================================================================
Maturity       Base CIR R²     CIR++ R²    RMSE bps
-------------------------------------------------------
  ZC050YR           0.9635       0.9819       10.58
  ZC075YR           0.8971       0.9372       18.07
  ZC100YR           0.8117       0.8725       23.47
  ZC200YR           0.5095       0.4818       33.61
-------------------------------------------------------
  FLATTENED         0.8530       0.8822

  Criterion: flattened R² > 0.85
  Base CIR : R² = 0.8530  → ✓ PASSED
  CIR++    : R² = 0.8822  → ✓ PASSED

Calibrated CIR parameters:
  κ ≈ 3.8e-07  |  θ ≈ 15670  |  σ ≈ 0.6356
  Feller condition: 2κθ = 0.0118 ≥ σ² = 0.4040  ✗  (violated)
```

**Note on parameters:** The RMSE column is the CIR++ error per maturity (flattened RMSE 23.01 bps; the base CIR flattened RMSE is 25.71 bps). The Feller condition is violated by the calibrated parameters (2κθ = 0.0118 against σ² = 0.404), and κ ≈ 3.8e-07 implies a half-life of rate shocks of roughly 690,000 years, i.e. effectively no mean reversion, so the model behaves as a trend-following curve fit here. The near-zero $\kappa$ and large $\theta$ reflect the strong trend behaviour of rates in 2024–2026 rather than mean reversion. The cross-sectional calibration finds parameters that minimise yield-curve pricing error, not necessarily physically interpretable dynamics — this tension is discussed in Section E.

---

## Dataset

| File | Rows | Maturities | Date Range |
|------|------|-----------|-----------|
| `train_data.csv` | 1,976 | 3M–30Y (9 tenors) | 2016–2024 |
| `test_data.csv` | 495 | 6M–2Y (4 tenors) | 2024–2026 |
| `test_data_3M.csv` | 495 | 3M only | 2024–2026 |

The underlying market and geography are intentionally undisclosed. The model relies purely on the mathematical structure of the yield data.

---

## References

| Resource | Purpose |
|---------|---------|
| Cox, Ingersoll & Ross (1985) — *Econometrica* | Original CIR paper; bond pricing derivation |
| Brigo & Mercurio — *Interest Rate Models* (Springer), Ch. 3–4 | CIR calibration and CIR++ framework |
| Longstaff & Schwartz (1992) | Two-factor CIR background |
| MIT 18.S096 OpenCourseWare (Lectures 17–18) | SDE and bond pricing at an accessible level |

---

## Contact

Finance Club, IIT Roorkee — reach out via the project portal for any queries.

## Does the model beat simple alternatives? (`cir.py`, `tests/`)

The notebook's method is also available as importable, tested code. `python cir.py` (about 30 s) reproduces the table below and
`pytest tests` pins it (7 tests, including closed-form checks of the CIR formula and recovery of known parameters). All models are fitted
on the training dates only and scored on the 495 later test days (2024-04-29 to 2026-04-29), using only the 3M yield as input.

| Model | Flattened R² | RMSE (bps) | Curve-shape R² | Bias (bps) |
|---|---|---|---|---|
| **CIR++** | **0.882** | **23.0** | **0.333** | +5.5 |
| CIR | 0.853 | 25.8 | 0.167 | +15.0 |
| Flat: every yield equals the 3M yield | 0.802 | 29.9 | -0.123 | +9.9 |
| Per-maturity linear regression on the 3M yield | 0.789 | 30.8 | -0.193 | +18.9 |
| 3M yield plus the median training spread | 0.720 | 35.5 | -0.584 | +20.7 |

*Curve-shape R²* scores the part a model must add beyond copying its input: the predicted versus actual (yield minus 3M yield).

How to read this honestly:
* **CIR++ beats every simple baseline** on future data, and it is the only model with positive skill on curve shape. The model is doing real work.
* **Flattened R² is flattering.** It is dominated by the level of rates, which the 3M input already supplies: simply copying the 3M yield scores 0.80.
  The base CIR clears the 0.85 criterion by only 0.003, so that pass is fragile; CIR++ clears it comfortably.
* **Per maturity, the short end is no better than copying the input** (6M R²: flat 0.987 vs CIR++ 0.982; 9M: 0.938 vs 0.937). CIR++ earns its gain at 1Y and 2Y.
* **In-sample R² is 0.969 versus 0.853 out of sample, but this is regime change, not memorisation** (the model has three parameters):
  the training curve slopes upward (2Y minus 3M about +14 bps, 3M yield averaging 1.7%), the test period is inverted (about -17 bps, 3M averaging 3.0%).
  The CIR++ shift is a constant learned from training, so it cannot adapt to a regime change, which is why a bias remains.
* The Feller condition is violated and κ is barely identified (about 3.5e-7 to 3.8e-7 depending on the optimiser's starting point, with the same fit), so
  the parameters should not be read as economic quantities.

## License

Released under the [MIT License](LICENSE).
