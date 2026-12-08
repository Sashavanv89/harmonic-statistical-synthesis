"""
Harmonic-Statistical Synthesis: Frequency-Domain Pre-Processing & Jump-Robust Volatility

Compares traditional 3-sigma standard deviation trimming against a non-destructive
Discrete Fourier Transform (DFT) low-pass filter and Realized Laplace Transform (RLT)
volatility estimator using daily S&P 500 (SPY) logarithmic returns.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.fft import fft, ifft
from scipy.stats import norm


def acquire_data(ticker: str, start_date: str, end_date: str) -> tuple[pd.Series, pd.Series]:
    """Downloads adjusted closing prices and computes daily logarithmic returns."""
    print(f"Downloading {ticker} data from {start_date} to {end_date}...")
    data = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
    )

    if isinstance(data.columns, pd.MultiIndex):
        price_col = "Adj Close" if "Adj Close" in data.columns.levels[0] else "Close"
        prices = data[price_col][ticker]
    else:
        price_col = "Adj Close" if "Adj Close" in data.columns else "Close"
        prices = data[price_col]

    prices = prices.squeeze().dropna()
    returns = np.log(prices / prices.shift(1)).dropna()
    return prices, returns


def apply_sigma_trimming(returns: pd.Series, sigma_threshold: float = 3.0) -> pd.Series:
    """Pipeline 1: Excises observations outside mean +/- (sigma_threshold * std)."""
    mean_ret = np.mean(returns)
    std_ret = np.std(returns)
    lower_bound = mean_ret - (sigma_threshold * std_ret)
    upper_bound = mean_ret + (sigma_threshold * std_ret)

    trimmed_returns = returns[(returns >= lower_bound) & (returns <= upper_bound)]

    print(f"\n--- Pipeline 1: Sigma Trimming ({sigma_threshold}-Sigma) ---")
    print(f"Original Observations: {len(returns)}")
    print(f"Trimmed Observations:  {len(trimmed_returns)}")
    print(f"Data Points Lost:      {len(returns) - len(trimmed_returns)}")
    return trimmed_returns


def apply_fourier_filter(
    returns: pd.Series,
    cutoff_fraction: float = 0.10,
    verbose: bool = True,
) -> pd.Series:
    """Pipeline 2: Attenuates high-frequency components via DFT low-pass filtering."""
    n = len(returns)
    transformed_data = fft(returns.values)
    cutoff_index = max(1, int(n * cutoff_fraction))

    filtered_transformed_data = np.copy(transformed_data)
    filtered_transformed_data[cutoff_index:-cutoff_index] = 0

    smoothed_returns = np.real(ifft(filtered_transformed_data))
    smoothed_series = pd.Series(smoothed_returns, index=returns.index)

    if verbose:
        print("\n--- Pipeline 2: Frequency-Domain Smoothing (DFT) ---")
        print(f"Filter Cutoff Fraction (tau):     {cutoff_fraction}")
        print(f"Smoothed Observations Maintained: {len(smoothed_series)}")

    return smoothed_series


def calculate_realized_laplace_variance(
    returns: pd.Series,
    tuning_param_u: float = 1.0,
    verbose: bool = True,
) -> float:
    """Pipeline 3: Jump-robust continuous volatility estimator via Realized Laplace Transform."""
    n = len(returns)
    laplace_elements = np.exp(-tuning_param_u * (returns.values ** 2))
    rlt_variance = float((1 / n) * np.sum(laplace_elements))

    if verbose:
        print("\n--- Pipeline 3: Jump-Robust Volatility (RLT) ---")
        print(f"Tuning Parameter (u):         {tuning_param_u}")
        print(f"Estimated RLT Metric (L_t):   {rlt_variance:.6f}")

    return rlt_variance


def calculate_rmse(actual: pd.Series, predicted_baseline: float) -> float:
    """Calculates Root Mean Square Error against a constant expected-drift baseline."""
    predictions = np.full_like(actual.values, predicted_baseline, dtype=float)
    mse = np.mean((actual.values - predictions) ** 2)
    return float(np.sqrt(mse))


def generate_figures(
    train_returns: pd.Series,
    trimmed_train: pd.Series,
    robustness_df: pd.DataFrame,
    cutoff_fraction: float = 0.10,
    out_dir: str = "figures",
) -> None:
    """Generates and saves the four core diagnostic and sensitivity plots."""
    fig_path = Path(out_dir)
    fig_path.mkdir(exist_ok=True)
    sns.set_style("whitegrid")

    # Figure 1: Empirical Return Distribution vs. Gaussian Assumption
    plt.figure(figsize=(10, 5.5))
    mu, std = train_returns.mean(), train_returns.std()
    x_vals = np.linspace(train_returns.min(), train_returns.max(), 400)
    plt.hist(
        train_returns,
        bins=80,
        density=True,
        alpha=0.6,
        color="royalblue",
        edgecolor="navy",
        label="Empirical SPY Returns",
    )
    plt.plot(x_vals, norm.pdf(x_vals, mu, std), color="black", linewidth=2, label="Normal Distribution (Gaussian)")
    plt.title("Empirical Return Distribution vs. Gaussian Assumption (SPY 2015–2023)")
    plt.xlabel("Logarithmic Returns")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path / "fig1_empirical_vs_gaussian.png", dpi=150)
    plt.close()

    # Figure 2: Time Series Highlighting 3-Sigma Excised Tail Events
    outliers = train_returns.loc[~train_returns.index.isin(trimmed_train.index)]
    plt.figure(figsize=(11, 5.5))
    plt.plot(train_returns.index, train_returns.values, color="gray", alpha=0.75, linewidth=0.9, label="Retained Data")
    plt.scatter(outliers.index, outliers.values, color="red", zorder=5, s=28, label="3-Sigma Outliers (Excised)")
    plt.title("Time Series of Logarithmic Returns Highlighting Excised Tail Events")
    plt.xlabel("Chronological Trading Days")
    plt.ylabel("Logarithmic Return Magnitude")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path / "fig2_excised_tail_events.png", dpi=150)
    plt.close()

    # Figure 3: Frequency Domain Spectrum & Low-Pass Filter Cutoff
    n = len(train_returns)
    spectrum = np.abs(fft(train_returns.values))[: n // 2]
    cutoff_idx = max(1, int(n * cutoff_fraction))
    plt.figure(figsize=(10, 5.5))
    plt.plot(spectrum, color="purple", linewidth=0.9)
    plt.axvline(cutoff_idx, color="red", linestyle="--", linewidth=2, label=f"Low-Pass Cutoff (tau = {cutoff_fraction})")
    plt.axvspan(cutoff_idx, len(spectrum), color="red", alpha=0.12, label="Attenuated High-Frequency Region")
    plt.title("Frequency Domain Spectrum and Low-Pass Filter Attenuation Boundary")
    plt.xlabel("Frequency Index")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path / "fig3_frequency_spectrum.png", dpi=150)
    plt.close()

    # Figure 4: Parameter Sensitivity Matrix (RLT Variance Response)
    pivot_tbl = robustness_df.pivot(index="u", columns="Tau", values="RLT_Variance").sort_index(ascending=False)
    plt.figure(figsize=(9.5, 5.5))
    sns.heatmap(pivot_tbl, annot=True, fmt=".6f", cmap="YlGnBu", cbar_kws={"label": "Realized Laplace Variance (L_t)"})
    plt.title("Parameter Sensitivity Matrix (RLT Variance Response)")
    plt.xlabel("Discrete Fourier Cutoff Fraction (tau)")
    plt.ylabel("Exponential Dampening Scalar (u)")
    plt.tight_layout()
    plt.savefig(fig_path / "fig4_parameter_sensitivity.png", dpi=150)
    plt.close()

    print(f"\nSaved 4 diagnostic plots to ./{out_dir}/")


def main() -> None:
    # Study parameters
    ticker = "SPY"
    train_start, train_end = "2015-01-01", "2023-12-31"
    test_start, test_end = "2024-01-01", "2024-12-31"
    stress_start, stress_end = "2025-01-01", "2025-06-30"

    # Acquire data
    _, train_returns = acquire_data(ticker, train_start, train_end)
    _, test_returns = acquire_data(ticker, test_start, test_end)
    _, stress_returns = acquire_data(ticker, stress_start, stress_end)

    # Execute training pipelines
    trimmed_train = apply_sigma_trimming(train_returns, sigma_threshold=3.0)
    smoothed_train = apply_fourier_filter(train_returns, cutoff_fraction=0.10)
    calculate_realized_laplace_variance(train_returns, tuning_param_u=1.0)

    # 2024 Out-of-Sample Evaluation (calm regime)
    drift_p1 = float(np.mean(trimmed_train))
    drift_p2 = float(np.mean(smoothed_train))
    rmse_p1 = calculate_rmse(test_returns, drift_p1)
    rmse_p2 = calculate_rmse(test_returns, drift_p2)

    print("\n--- Out-of-Sample Predictive Accuracy (2024) ---")
    print(f"Pipeline 1 (3-Sigma Trimming) Expected Drift: {drift_p1:.6f}")
    print(f"Pipeline 2 (Fourier Smoothing) Expected Drift: {drift_p2:.6f}")
    print(f"Pipeline 1 RMSE: {rmse_p1:.8f}")
    print(f"Pipeline 2 RMSE: {rmse_p2:.8f}")

    # H1 2025 Stress-Test Evaluation (higher-volatility regime)
    rmse_stress_p1 = calculate_rmse(stress_returns, drift_p1)
    rmse_stress_p2 = calculate_rmse(stress_returns, drift_p2)

    print("\n--- Out-of-Sample Stress Testing (H1 2025) ---")
    print(f"Pipeline 1 Stress RMSE: {rmse_stress_p1:.8f}")
    print(f"Pipeline 2 Stress RMSE: {rmse_stress_p2:.8f}")

    # Parameter Sensitivity Grid Search (20 combinations)
    print("\n--- Parameter Sensitivity Grid Search ---")
    tau_values = [0.05, 0.10, 0.15, 0.20, 0.25]
    u_values = [0.5, 1.0, 1.5, 2.0]

    robustness_results = []
    for tau in tau_values:
        smoothed_grid = apply_fourier_filter(train_returns, cutoff_fraction=tau, verbose=False)
        expected_drift_grid = float(np.mean(smoothed_grid))
        current_rmse = calculate_rmse(test_returns, expected_drift_grid)
        for u in u_values:
            current_rlt_var = calculate_realized_laplace_variance(
                smoothed_grid,
                tuning_param_u=u,
                verbose=False,
            )
            robustness_results.append(
                {
                    "Tau": tau,
                    "u": u,
                    "RLT_Variance": current_rlt_var,
                    "RMSE": current_rmse,
                }
            )

    robustness_df = pd.DataFrame(robustness_results)
    print("\nRLT Variance Sensitivity Matrix (rows = u, cols = tau):")
    print(robustness_df.pivot(index="u", columns="Tau", values="RLT_Variance").round(6))

    generate_figures(train_returns, trimmed_train, robustness_df, cutoff_fraction=0.10)


if __name__ == "__main__":
    main()