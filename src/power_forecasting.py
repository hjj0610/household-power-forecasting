from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

for cache_dir in [Path("tmp") / "matplotlib", Path("tmp") / "cache"]:
    cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str((Path("tmp") / "matplotlib").resolve()))
os.environ.setdefault("XDG_CACHE_HOME", str((Path("tmp") / "cache").resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


TARGET = "Global_active_power"
SUM_COLUMNS = [
    "Global_active_power",
    "Global_reactive_power",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
MEAN_COLUMNS = ["Voltage", "Global_intensity"]
RAW_COLUMNS = ["Date", "Time", *SUM_COLUMNS[:2], *MEAN_COLUMNS, *SUM_COLUMNS[2:]]
MODEL_DISPLAY = {
    "lstm": "LSTM",
    "transformer": "Transformer",
}


@dataclass
class WindowData:
    horizon: int
    input_len: int
    feature_cols: list[str]
    target_idx: int
    starts: np.ndarray
    development_end: int
    test_start: int
    val_start: int
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    y_test_raw: np.ndarray
    target_mean: float
    target_std: float
    first_test_dates: pd.DatetimeIndex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Household power forecasting experiments.")
    parser.add_argument("--data", type=Path, default=Path("household_power_consumption.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--input-len", type=int, default=90)
    parser.add_argument("--horizons", type=int, nargs="+", default=[90, 365])
    parser.add_argument("--models", nargs="+", default=["lstm", "transformer"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument(
        "--refit-trainval",
        action="store_true",
        help="Select the epoch on validation data, then retrain from scratch on train+validation.",
    )
    parser.add_argument("--no-early-stopping", action="store_true", help="Train for all epochs while still restoring the best validation checkpoint.")
    parser.add_argument("--quick", action="store_true", help="Smoke test with one seed and few epochs.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(requested)


def ensure_dirs(output_dir: Path) -> None:
    for name in ["figures", "tables", "predictions", "models"]:
        (output_dir / name).mkdir(parents=True, exist_ok=True)


def load_daily_data(path: Path, output_dir: Path, min_daily_records: int = 1000) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path, sep=";", na_values=["?", "nan", "NaN"], low_memory=False)
    missing_by_column = df.isna().sum().to_dict()
    missing_rows = int(df.isna().any(axis=1).sum())

    dt = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    for col in RAW_COLUMNS[2:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["datetime"] = dt
    df = df.dropna(subset=["datetime"]).set_index("datetime").sort_index()

    counts = df[TARGET].resample("D").count()
    daily_sum = df[SUM_COLUMNS].resample("D").sum(min_count=1)
    daily_mean = df[MEAN_COLUMNS].resample("D").mean()
    daily = pd.concat([daily_sum, daily_mean], axis=1)

    dropped_start = []
    dropped_end = []
    while len(daily) and counts.iloc[0] < min_daily_records:
        dropped_start.append(str(daily.index[0].date()))
        daily = daily.iloc[1:]
        counts = counts.iloc[1:]
    while len(daily) and counts.iloc[-1] < min_daily_records:
        dropped_end.append(str(daily.index[-1].date()))
        daily = daily.iloc[:-1]
        counts = counts.iloc[:-1]

    low_record_days = counts[counts < min_daily_records]
    if len(low_record_days):
        daily.loc[low_record_days.index, :] = np.nan

    missing_before_interpolation = daily.isna().sum().to_dict()
    days_with_missing_before = int(daily.isna().any(axis=1).sum())
    daily = daily.interpolate(method="time", limit_direction="both")
    daily = daily.fillna(daily.median(numeric_only=True))

    daily["Sub_metering_remainder"] = (
        daily["Global_active_power"] * 1000.0 / 60.0
        - daily["Sub_metering_1"]
        - daily["Sub_metering_2"]
        - daily["Sub_metering_3"]
    )
    daily["dayofweek_sin"] = np.sin(2 * np.pi * daily.index.dayofweek / 7)
    daily["dayofweek_cos"] = np.cos(2 * np.pi * daily.index.dayofweek / 7)
    daily["dayofyear_sin"] = np.sin(2 * np.pi * daily.index.dayofyear / 365.25)
    daily["dayofyear_cos"] = np.cos(2 * np.pi * daily.index.dayofyear / 365.25)
    daily["month_sin"] = np.sin(2 * np.pi * daily.index.month / 12)
    daily["month_cos"] = np.cos(2 * np.pi * daily.index.month / 12)
    daily["is_weekend"] = (daily.index.dayofweek >= 5).astype(float)

    daily = daily.astype(np.float32)
    output_path = output_dir / "tables" / "daily_power.csv"
    daily.to_csv(output_path, index_label="date")

    summary = {
        "raw_rows": int(len(df)),
        "raw_columns": list(df.columns.drop("datetime", errors="ignore")),
        "raw_missing_rows": missing_rows,
        "raw_missing_by_column": {k: int(v) for k, v in missing_by_column.items()},
        "raw_start": str(df.index.min()),
        "raw_end": str(df.index.max()),
        "daily_rows": int(len(daily)),
        "daily_start": str(daily.index.min().date()),
        "daily_end": str(daily.index.max().date()),
        "dropped_boundary_days_start": dropped_start,
        "dropped_boundary_days_end": dropped_end,
        "min_daily_records": min_daily_records,
        "low_record_days_interpolated": {str(idx.date()): int(value) for idx, value in low_record_days.items()},
        "days_with_missing_before_interpolation": days_with_missing_before,
        "missing_before_interpolation": {k: int(v) for k, v in missing_before_interpolation.items()},
        "target_mean": float(daily[TARGET].mean()),
        "target_std": float(daily[TARGET].std()),
        "target_min": float(daily[TARGET].min()),
        "target_max": float(daily[TARGET].max()),
        "daily_csv": str(output_path),
        "weather_note": "No external weather file was provided in the working directory; experiments use electric variables plus calendar features.",
    }
    return daily, summary


def make_windows(daily: pd.DataFrame, feature_cols: list[str], input_len: int, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = daily[feature_cols].to_numpy(dtype=np.float32)
    target = daily[TARGET].to_numpy(dtype=np.float32)
    total = len(daily) - input_len - horizon + 1
    if total <= 0:
        raise ValueError(f"Not enough daily rows for input={input_len}, horizon={horizon}.")
    x = np.empty((total, input_len, len(feature_cols)), dtype=np.float32)
    y = np.empty((total, horizon), dtype=np.float32)
    starts = np.arange(total)
    for i, start in enumerate(starts):
        x[i] = features[start : start + input_len]
        y[i] = target[start + input_len : start + input_len + horizon]
    return x, y, starts


def prepare_window_data(
    daily: pd.DataFrame,
    feature_cols: list[str],
    horizon: int,
    input_len: int,
    train_ratio: float,
    val_ratio: float,
) -> WindowData:
    x_raw, y_raw, starts = make_windows(daily, feature_cols, input_len, horizon)
    target_idx = feature_cols.index(TARGET)
    n_total = len(x_raw)
    test_start = int(n_total * train_ratio)
    test_start = max(test_start, horizon + 3)
    test_start = min(test_start, n_total - 1)
    development_end = test_start - horizon + 1
    if development_end <= 2:
        raise ValueError("Not enough purged development windows for this forecast horizon.")
    val_count = max(1, int(development_end * val_ratio))
    val_start = max(1, development_end - val_count)

    scaler = StandardScaler()
    scaler.fit(x_raw[:val_start].reshape(-1, len(feature_cols)))
    target_mean = float(y_raw[:val_start].reshape(-1).mean())
    target_std = float(y_raw[:val_start].reshape(-1).std())
    if target_std < 1e-6:
        target_std = 1.0

    def scale_x(block: np.ndarray) -> np.ndarray:
        shaped = block.reshape(-1, len(feature_cols))
        scaled = scaler.transform(shaped).reshape(block.shape).astype(np.float32)
        scaled[..., target_idx] = ((block[..., target_idx] - target_mean) / target_std).astype(np.float32)
        return scaled

    def scale_y(block: np.ndarray) -> np.ndarray:
        return ((block - target_mean) / target_std).astype(np.float32)

    first_test_start = starts[test_start]
    first_test_dates = daily.index[first_test_start + input_len : first_test_start + input_len + horizon]

    return WindowData(
        horizon=horizon,
        input_len=input_len,
        feature_cols=feature_cols,
        target_idx=target_idx,
        starts=starts,
        development_end=development_end,
        test_start=test_start,
        val_start=val_start,
        x_train=scale_x(x_raw[:val_start]),
        y_train=scale_y(y_raw[:val_start]),
        x_val=scale_x(x_raw[val_start:development_end]),
        y_val=scale_y(y_raw[val_start:development_end]),
        x_test=scale_x(x_raw[test_start:]),
        y_test=scale_y(y_raw[test_start:]),
        y_test_raw=y_raw[test_start:],
        target_mean=target_mean,
        target_std=target_std,
        first_test_dates=first_test_dates,
    )


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class LSTMForecaster(nn.Module):
    def __init__(self, input_dim: int, horizon: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(x)
        return self.head(hidden[-1])


class TransformerForecaster(nn.Module):
    def __init__(self, input_dim: int, horizon: int, d_model: int = 64, nhead: int = 4, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(self.pos(self.proj(x)))
        pooled = torch.cat([z[:, -1], z.mean(dim=1)], dim=-1)
        return self.head(pooled)


def build_model(model_name: str, input_dim: int, horizon: int, target_idx: int) -> nn.Module:
    if model_name == "lstm":
        return LSTMForecaster(input_dim, horizon)
    if model_name == "transformer":
        return TransformerForecaster(input_dim, horizon)
    raise ValueError(f"Unknown model: {model_name}")


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def train_model(
    model: nn.Module,
    data: WindowData,
    seed: int,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    early_stopping: bool = True,
) -> tuple[nn.Module, dict]:
    model = model.to(device)
    train_loader = make_loader(data.x_train, data.y_train, batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(data.x_val, data.y_val, batch_size, shuffle=False, seed=seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 1
    wait = 0
    history = {"train_loss": [], "val_loss": []}

    for _ in range(epochs):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                val_losses.append(float(loss_fn(model(xb), yb).detach().cpu()))
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = len(history["train_loss"])
            wait = 0
        else:
            wait += 1
            if early_stopping and wait >= patience:
                break

    model.load_state_dict(best_state)
    history["best_val_loss"] = best_loss
    history["best_epoch"] = best_epoch
    history["epochs_trained"] = len(history["train_loss"])
    return model, history


def fit_fixed_epochs(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
) -> nn.Module:
    model = model.to(device)
    loader = make_loader(x, y, batch_size, shuffle=True, seed=seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
    return model


def predict(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for (xb,) in loader:
            preds.append(model(xb.to(device)).detach().cpu().numpy())
    return np.concatenate(preds, axis=0)


def inverse_target(y_scaled: np.ndarray, mean: float, std: float) -> np.ndarray:
    return y_scaled * std + mean


def compute_metrics(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    diff = pred - truth
    mse = float(np.mean(diff**2))
    mae = float(np.mean(np.abs(diff)))
    return mse, mae


def plot_daily_series(daily: pd.DataFrame, output_dir: Path) -> Path:
    path = output_dir / "figures" / "daily_power_series.png"
    plt.figure(figsize=(12, 4.5), dpi=160)
    plt.plot(daily.index, daily[TARGET], color="#305cde", linewidth=0.8)
    plt.title("Daily Global Active Power")
    plt.xlabel("Date")
    plt.ylabel("Daily sum of active power")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


def plot_forecast_comparison(horizon: int, dates: pd.DatetimeIndex, payload: dict, output_dir: Path) -> Path:
    path = output_dir / "figures" / f"forecast_comparison_h{horizon}.png"
    plt.figure(figsize=(12, 4.8), dpi=180)
    first = next(iter(payload.values()))
    plt.plot(dates, first["truth"], label="Ground Truth", color="black", linewidth=1.4)
    colors = {"lstm": "#3a7ca5", "transformer": "#e07a5f"}
    for model_name, item in payload.items():
        label = f"{MODEL_DISPLAY[model_name]} (seed={item['seed']})"
        plt.plot(dates, item["pred"], label=label, linewidth=1.0, alpha=0.95, color=colors.get(model_name))
    plt.title(f"{horizon}-day Forecast on the First Test Window")
    plt.xlabel("Date")
    plt.ylabel("Daily sum of active power")
    plt.grid(True, alpha=0.25)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


def plot_metric_bars(summary: pd.DataFrame, output_dir: Path) -> Path:
    path = output_dir / "figures" / "metric_summary.png"
    preferred_order = ["lstm", "transformer"]
    models = [m for m in preferred_order if m in summary["model"].unique()]
    models += [m for m in summary["model"].unique() if m not in models]
    horizons = sorted(summary["horizon"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=180)
    width = 0.22
    x = np.arange(len(horizons))
    for ax, metric, ylabel in [(axes[0], "mse_mean", "MSE"), (axes[1], "mae_mean", "MAE")]:
        for offset, model_name in enumerate(models):
            sub = summary[summary["model"] == model_name].set_index("horizon").reindex(horizons)
            err_col = metric.replace("_mean", "_std")
            ax.bar(
                x + (offset - (len(models) - 1) / 2) * width,
                sub[metric],
                width=width,
                yerr=sub[err_col],
                capsize=3,
                label=MODEL_DISPLAY[model_name],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([str(h) for h in horizons])
        ax.set_xlabel("Forecast horizon (days)")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def save_best_prediction_csv(model_name: str, horizon: int, dates: pd.DatetimeIndex, truth: np.ndarray, pred: np.ndarray, output_dir: Path) -> Path:
    path = output_dir / "predictions" / f"{model_name}_h{horizon}_best_window.csv"
    pd.DataFrame({"date": dates, "ground_truth": truth, "prediction": pred}).to_csv(path, index=False)
    return path


def summarize_metrics(metrics: list[dict], output_dir: Path) -> pd.DataFrame:
    detail = pd.DataFrame(metrics)
    detail_path = output_dir / "tables" / "metrics_detail.csv"
    detail.to_csv(detail_path, index=False)
    summary = (
        detail.groupby(["horizon", "model"], as_index=False)
        .agg(
            mse_mean=("mse", "mean"),
            mse_std=("mse", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            epochs_mean=("epochs_trained", "mean"),
        )
        .sort_values(["horizon", "mse_mean"])
    )
    summary_path = output_dir / "tables" / "metrics_summary.csv"
    summary.to_csv(summary_path, index=False)
    return summary


def main() -> None:
    args = parse_args()
    if args.quick:
        args.seeds = args.seeds[:1]
        args.epochs = min(args.epochs, 3)
        args.horizons = args.horizons[:1]

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    ensure_dirs(args.output_dir)
    device = choose_device(args.device)
    daily, data_summary = load_daily_data(args.data, args.output_dir)
    data_summary["input_len"] = args.input_len
    data_summary["horizons"] = args.horizons
    data_summary["seeds"] = args.seeds
    data_summary["device"] = str(device)
    data_summary["models"] = args.models
    data_summary["epochs"] = args.epochs
    data_summary["patience"] = args.patience
    data_summary["train_ratio"] = args.train_ratio
    data_summary["val_ratio"] = args.val_ratio

    feature_cols = [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
        "Sub_metering_remainder",
        "dayofweek_sin",
        "dayofweek_cos",
        "dayofyear_sin",
        "dayofyear_cos",
        "month_sin",
        "month_cos",
        "is_weekend",
    ]
    data_summary["feature_cols"] = feature_cols
    plot_daily_series(daily, args.output_dir)

    all_metrics = []
    best_payload_by_horizon: dict[int, dict] = {}
    window_summaries = {}
    start_time = time.time()

    for horizon in args.horizons:
        data = prepare_window_data(daily, feature_cols, horizon, args.input_len, args.train_ratio, args.val_ratio)
        window_summaries[str(horizon)] = {
            "total_samples": int(len(data.starts)),
            "train_samples": int(len(data.x_train)),
            "val_samples": int(len(data.x_val)),
            "purged_samples": int(data.test_start - data.development_end),
            "test_samples": int(len(data.x_test)),
            "first_test_forecast_start": str(data.first_test_dates[0].date()),
            "first_test_forecast_end": str(data.first_test_dates[-1].date()),
        }
        best_payload_by_horizon[horizon] = {}

        for model_name in args.models:
            best_item = None
            for seed in args.seeds:
                set_seed(seed)
                model = build_model(model_name, len(feature_cols), horizon, data.target_idx)
                model, history = train_model(
                    model=model,
                    data=data,
                    seed=seed,
                    device=device,
                    epochs=args.epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    early_stopping=not args.no_early_stopping,
                )
                selected_epoch = int(history["best_epoch"])
                if args.refit_trainval:
                    set_seed(seed)
                    model = build_model(model_name, len(feature_cols), horizon, data.target_idx)
                    model = fit_fixed_epochs(
                        model=model,
                        x=np.concatenate([data.x_train, data.x_val], axis=0),
                        y=np.concatenate([data.y_train, data.y_val], axis=0),
                        seed=seed,
                        device=device,
                        epochs=selected_epoch,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                    )
                pred_scaled = predict(model, data.x_test, device, args.batch_size)
                pred = inverse_target(pred_scaled, data.target_mean, data.target_std)
                mse, mae = compute_metrics(pred, data.y_test_raw)
                row = {
                    "horizon": horizon,
                    "model": model_name,
                    "model_display": MODEL_DISPLAY[model_name],
                    "seed": seed,
                    "mse": mse,
                    "mae": mae,
                    "best_val_loss": float(history["best_val_loss"]),
                    "epochs_trained": int(history["epochs_trained"]),
                    "selected_epoch": selected_epoch,
                    "refit_trainval": bool(args.refit_trainval),
                }
                all_metrics.append(row)
                print(
                    f"h={horizon:3d} model={model_name:11s} seed={seed} "
                    f"MSE={mse:.3f} MAE={mae:.3f} selected_epoch={selected_epoch} "
                    f"refit={args.refit_trainval}",
                    flush=True,
                )

                item = {
                    "seed": seed,
                    "mse": mse,
                    "mae": mae,
                    "pred": pred[0],
                    "truth": data.y_test_raw[0],
                }
                if best_item is None or mse < best_item["mse"]:
                    best_item = item

            assert best_item is not None
            save_best_prediction_csv(
                model_name=model_name,
                horizon=horizon,
                dates=data.first_test_dates,
                truth=best_item["truth"],
                pred=best_item["pred"],
                output_dir=args.output_dir,
            )
            best_payload_by_horizon[horizon][model_name] = best_item

        plot_forecast_comparison(horizon, data.first_test_dates, best_payload_by_horizon[horizon], args.output_dir)

    summary = summarize_metrics(all_metrics, args.output_dir)
    plot_metric_bars(summary, args.output_dir)
    data_summary["window_summaries"] = window_summaries
    data_summary["runtime_seconds"] = round(time.time() - start_time, 2)
    with (args.output_dir / "tables" / "data_summary.json").open("w", encoding="utf-8") as f:
        json.dump(data_summary, f, ensure_ascii=False, indent=2)

    print("\nMetric summary:")
    print(summary.to_string(index=False))
    print(f"\nOutputs written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
