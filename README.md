# Harmonic-Statistical Synthesis: Non-Destructive Financial Pre-Processing

A quantitative Python pipeline evaluating **Discrete Fourier Transform (DFT)** low-pass filtering and **Realized Laplace Transform (RLT)** volatility estimation as non-destructive alternatives to standard deviation ($\pm 3\sigma$) truncation in heavy-tailed financial time series.

*Based on graduate thesis research completed at Edgewood University (2025).*

---

## Motivation

Standard econometric cleaning pipelines frequently apply $\pm 3\sigma$ truncation to stabilize heavy-tailed asset returns before modeling. Because empirical equity returns are leptokurtic and left-skewed, symmetric truncation systematically deletes genuine macroeconomic shocks (such as the 2020 liquidity crisis)—compressing historical variance and introducing an asymmetric upward bias in estimated drift.

This repository benchmarks legacy $\pm 3\sigma$ truncation (**Pipeline 1**) against a transform-domain alternative (**Pipelines 2 & 3**) that attenuates abrupt discontinuities in the frequency domain and dampens stochastic jumps probabilistically while preserving 100% of the chronological sample.

---

## Methodology & Mathematical Framework

Evaluated on daily adjusted logarithmic returns ($r_t = \ln(P_t / P_{t-1})$) of the S&P 500 ETF (`SPY`) across three non-overlapping windows:
* **In-Sample Training:** Jan 2015 – Dec 2023 ($N = 2,263$ trading days)
* **Primary Out-of-Sample Test:** Jan 2024 – Dec 2024 ($252$ trading days, low-volatility regime)
* **Secondary Stress Test:** Jan 2025 – Jun 2025 (higher-volatility regime)

### Competing Pipelines

1. **Pipeline 1 — Legacy $3\sigma$ Truncation:** Drops all observations outside $\mu \pm 3\sigma$, reducing sample size and altering chronological continuity.
2. **Pipeline 2 — DFT Low-Pass Smoothing ($\tau = 0.10$):** Maps returns into the frequency spectrum via the Fast Fourier Transform (`scipy.fft`), zeros high-frequency components exceeding cutoff fraction $\tau$, and reconstructs a full-length series via the Inverse FFT:
   $$\hat{X}_t = \frac{1}{N} \sum_{k=0}^{N-1} \mathcal{F}(X_k) H(k) e^{i \frac{2\pi}{N} k t}$$
3. **Pipeline 3 — Realized Laplace Transform ($u = 1.0$):** Computes a jump-robust continuous volatility metric by applying negative exponential dampening to squared return increments (Todorov & Tauchen, 2012):
   $$\hat{\mathcal{L}}_t(u) = \frac{1}{N} \sum_{i=1}^{N} e^{-u (\Delta_i X)^2}$$

---

## Key Empirical Results

### 1. Distributional Integrity (2015–2023 Training Phase)

| Metric | Pipeline 1 ($3\sigma$ Trimming) | Harmonic-Statistical Synthesis |
| :--- | :---: | :---: |
| Original Sample Size ($N$) | 2,263 | 2,263 |
| Retained Observations | 2,231 | **2,263** |
| Excised Tail Events | 32 (~1.4%) | **0** |
| Expected Daily Drift ($\mu$) | 0.000646 | 0.000442 |
| Volatility Stabilization | Truncated $\sigma^2$ | RLT $\hat{\mathcal{L}}_t \approx 0.9999$ |

### 2. Out-of-Sample Evaluation & Key Methodological Findings

| Evaluation Window | Pipeline 1 RMSE ($3\sigma$) | Pipeline 2 RMSE (DFT/RLT) | Regime Context |
| :--- | :---: | :---: | :--- |
| **2024 Primary Test** | `0.00793266` | `0.00794247` | Low-volatility bullish drift (DM test: statistically equivalent) |
| **H1 2025 Stress Test** | `0.01606340` | `0.01606246` | Elevated volatility; error differential reverses |

Three analytical takeaways emerged from the backtest and 20-cell parameter grid search ($\tau \in [0.05, 0.25]$, $u \in [0.5, 2.0]$):

* **Asymmetric Drift Bias from Truncation:** Because SPY's extreme outliers skew negative (down to `-0.125` vs. `+0.09` upside), symmetric $\pm 3\sigma$ trimming removed disproportionately more negative mass—inflating estimated daily drift by **~46%** (`0.000646` vs. `0.000442`). This upward bias is harmless in sustained bull regimes (2024) but becomes a regime-dependent liability during downturns (H1 2025).
* **Zero-Frequency Mean Invariance:** Because any low-pass filter retains the zero-frequency component ($H_0 = 1$), the reconstructed series mean is analytically identical to the raw sample mean regardless of $\tau$. Consequently, constant-drift point-forecast RMSE is invariant across $\tau$ and lacks power to test frequency-domain attenuation or jump-robust variance estimation.
* **Smooth Variance Response:** Across all 20 $(\tau, u)$ parameter pairs, the RLT metric responded monotonically (`0.999995` to `0.999889`) with no numerical instability.

---

## Diagnostic Visuals

Running `harmonic_synthesis.py` generates four diagnostic plots in `figures/`:
* `fig1_empirical_vs_gaussian.png` — Empirical SPY leptokurtosis vs. Gaussian density
* `fig2_excised_tail_events.png` — Chronological return series highlighting the 32 excised $3\sigma$ shocks
* `fig3_frequency_spectrum.png` — DFT amplitude spectrum and $\tau = 0.10$ attenuation boundary
* `fig4_parameter_sensitivity.png` — 20-cell $(\tau, u)$ RLT variance sensitivity heatmap

![Excised Tail Events](figures/fig2_excised_tail_events.png)
![Parameter Sensitivity Matrix](figures/fig4_parameter_sensitivity.png)

---

## Quickstart

```bash
# 1. Clone the repository
git clone [https://github.com/Sashavanv89/harmonic-statistical-synthesis.git](https://github.com/Sashavanv89/harmonic-statistical-synthesis.git)
cd harmonic-statistical-synthesis

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies and run the pipeline
pip install -r requirements.txt
python harmonic_synthesis.py
```

---

## Roadmap (Next-Phase Density Evaluation)

Because point-forecast RMSE cannot directly evaluate variance preservation, planned extensions incorporate proper density-forecast testing:
- [ ] **Probability Integral Transform (PIT)** uniformity checks to visualize tail under-representation
- [ ] **95% / 99% VaR Backtesting** with Kupiec unconditional and Christoffersen conditional coverage tests
- [ ] **Diebold-Mariano Tests** evaluated under Continuous Ranked Probability Score (CRPS) and Log-Score loss functions
- [ ] **Windowing Functions** (Hanning/Hamming) to mitigate DFT edge-effect spectral leakage

---

## Author

**Alexander Van Voorhis**