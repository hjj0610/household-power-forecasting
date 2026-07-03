from __future__ import annotations

import os
from pathlib import Path

for cache_dir in [Path("tmp") / "matplotlib", Path("tmp") / "cache"]:
    cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str((Path("tmp") / "matplotlib").resolve()))
os.environ.setdefault("XDG_CACHE_HOME", str((Path("tmp") / "cache").resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

COLORS = {
    "LSTM": "#3A7CA5",
    "Transformer": "#E07A5F",
    "CAFE-Fusion": "#7B2CBF",
}


def plot_metrics() -> None:
    summary = pd.read_csv(RESULTS / "metrics_summary.csv")
    models = ["LSTM", "Transformer", "CAFE-Fusion"]
    horizons = [90, 365]
    width = 0.23
    x = np.arange(len(horizons))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=220)
    for axis, mean_col, std_col, ylabel in [
        (axes[0], "mse_mean", "mse_std", "MSE"),
        (axes[1], "mae_mean", "mae_std", "MAE"),
    ]:
        for idx, model in enumerate(models):
            block = summary[summary["model"] == model].set_index("horizon").reindex(horizons)
            axis.bar(
                x + (idx - 1) * width,
                block[mean_col],
                width=width,
                yerr=block[std_col],
                capsize=3,
                color=COLORS[model],
                label=model,
            )
        axis.set_xticks(x)
        axis.set_xticklabels(["90", "365"])
        axis.set_xlabel("Forecast horizon (days)")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "metrics_comparison.png", bbox_inches="tight")
    plt.close(fig)


def read_prediction(model: str, horizon: int) -> pd.DataFrame:
    return pd.read_csv(RESULTS / "predictions" / f"{model}_h{horizon}.csv", parse_dates=["date"])


def plot_forecast(horizon: int) -> None:
    files = {
        "LSTM": "lstm",
        "Transformer": "transformer",
        "CAFE-Fusion": "cafe_fusion",
    }
    frames = {label: read_prediction(stem, horizon) for label, stem in files.items()}
    truth = frames["LSTM"]
    fig, axis = plt.subplots(figsize=(11.5, 4.4), dpi=220)
    axis.plot(truth["date"], truth["ground_truth"], color="black", linewidth=1.25, label="Ground Truth")
    for label in ["LSTM", "Transformer", "CAFE-Fusion"]:
        frame = frames[label]
        axis.plot(frame["date"], frame["prediction"], color=COLORS[label], linewidth=1.05, label=label)
    axis.set_xlabel("Date")
    axis.set_ylabel("Daily global active power")
    axis.set_title(f"{horizon}-day forecast on the first test window")
    axis.grid(alpha=0.22)
    axis.legend(frameon=True, fontsize=8, ncol=2)
    if horizon == 365:
        axis.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    else:
        axis.xaxis.set_major_locator(mdates.DayLocator(interval=14))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=0)
    fig.tight_layout()
    fig.savefig(FIGURES / f"forecast_h{horizon}.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plot_metrics()
    plot_forecast(90)
    plot_forecast(365)


if __name__ == "__main__":
    main()
