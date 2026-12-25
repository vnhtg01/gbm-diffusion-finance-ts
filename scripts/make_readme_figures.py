"""Regenerate the README figures (assets/). No trained model is needed.

  - noise_schedules.png      : sigma_t for the three schedules
  - stylized_facts_real.png  : the three stylized facts on real S&P 500 data
                               (20 tickers of configs/cpu_small.yaml)

Run:  python scripts/make_readme_figures.py

Prices are downloaded into a temporary directory, so the data/raw cache used
for training is never touched.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_dataset, filter_by_history
from src.plotting import plot_leverage, plot_return_density, plot_vol_clustering
from src.stylized_facts import summarize

ASSETS = ROOT / "assets"
TICKERS = ("IBM KO PG XOM GE MCD MMM JNJ MRK PFE "
           "CAT DIS WMT BA CVX HON T F HD DD").split()


def schedules() -> None:
    # Same formulas as src/sde.py, in numpy so that torch is not required.
    s_min, s_max = 0.01, 1.0
    t = np.linspace(0, 1, 500)
    curves = {
        "linear": np.sqrt(s_min**2 + t * (s_max**2 - s_min**2)),
        "exponential": s_min * (s_max / s_min) ** t,
        "cosine": s_min + (s_max - s_min) * (1 - np.cos(np.pi * t)) / 2,
    }
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, sigma in curves.items():
        ax.plot(t, sigma, label=name)
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\sigma_t$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "noise_schedules.png", dpi=150)


def stylized_facts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        import yfinance as yf
        yf.set_tz_cache_location(tmp)
        # Same settings as src.data.download_prices, but single-threaded:
        # parallel downloads can fail with "database is locked".
        prices = yf.download(TICKERS, start="1980-01-01", auto_adjust=True,
                             progress=False, threads=False)["Close"]
    prices = prices.dropna(how="all")
    prices = filter_by_history(prices, 30)
    if prices.shape[1] != len(TICKERS):
        raise SystemExit(f"only {prices.shape[1]}/{len(TICKERS)} tickers downloaded, retry")
    windows = build_dataset(prices, L=2048, stride=400)
    s = summarize(windows)
    print(f"tickers={prices.shape[1]} windows={windows.shape} "
          f"last_date={prices.index[-1].date()} alpha={s['alpha']:.2f}")

    # src/stylized_facts.py subtracts the lag-0 term E[r^3] from L(k). The plot
    # shows the correlation without that offset: E[r_t r_{t+k}^2] / E[r^2]^2.
    r = windows - windows.mean(axis=1, keepdims=True)
    offset = np.mean((r**3).mean(axis=1) / (r**2).mean(axis=1) ** 2)
    leverage = s["leverage"][1:] + offset

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    plot_return_density({"S&P 500 (real)": windows}, ax=axes[0])
    plot_vol_clustering({"S&P 500 (real)": s["vol_clustering"]}, ax=axes[1])
    plot_leverage({"S&P 500 (real)": leverage}, ax=axes[2])
    line = axes[2].lines[0]
    line.set_xdata(line.get_xdata() + 1)   # lags start at 1
    axes[2].relim()
    axes[2].autoscale_view()
    axes[2].set_ylabel(r"$E[r_t\, r_{t+k}^2]\, /\, E[r_t^2]^2$")
    axes[1].set_xlim(0.9, 300)             # beyond this the ACF is ~0 or negative
    axes[1].set_ylim(1e-3, 0.4)
    for ax, title in zip(axes, ("Heavy tails", "Volatility clustering",
                                "Leverage effect")):
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(ASSETS / "stylized_facts_real.png", dpi=150)


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    schedules()
    stylized_facts()
