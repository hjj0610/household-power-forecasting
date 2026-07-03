from __future__ import annotations

import numpy as np
import pandas as pd


TARGET = "Global_active_power"


def feature_columns() -> list[str]:
    return [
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


def make_windows(
    daily: pd.DataFrame,
    input_len: int,
    horizon: int,
    cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = daily[cols].to_numpy(np.float32)
    target = daily[TARGET].to_numpy(np.float32)
    total = len(daily) - input_len - horizon + 1
    x = np.empty((total, input_len, len(cols)), dtype=np.float32)
    y = np.empty((total, horizon), dtype=np.float32)
    starts = np.arange(total)
    for i, start in enumerate(starts):
        x[i] = values[start : start + input_len]
        y[i] = target[start + input_len : start + input_len + horizon]
    return x, y, starts


def summarize_history(x: np.ndarray) -> np.ndarray:
    pieces = []
    target = x[:, :, 0]
    for span in [7, 14, 30, 90]:
        block = x[:, -span:, :]
        pieces.extend([block.mean(axis=1), block.std(axis=1), block.min(axis=1), block.max(axis=1)])
    pieces.append(x[:, -1, :])
    pieces.append(x[:, -7:, :].mean(axis=1) - x[:, -30:, :].mean(axis=1))
    pieces.append(x[:, -30:, :].mean(axis=1) - x.mean(axis=1))

    t = np.arange(x.shape[1], dtype=np.float32)
    t = (t - t.mean()) / t.std()
    centered = target - target.mean(axis=1, keepdims=True)
    slope = (centered * t[None, :]).sum(axis=1, keepdims=True) / float((t * t).sum())
    pieces.append(slope)
    pieces.append(target[:, -1:] - target[:, -7:].mean(axis=1, keepdims=True))
    pieces.append(target[:, -7:].mean(axis=1, keepdims=True) - target[:, -30:].mean(axis=1, keepdims=True))
    return np.concatenate(pieces, axis=1).astype(np.float32)


def future_calendar_features(date_index: pd.DatetimeIndex, horizon: int) -> np.ndarray:
    dayofweek = date_index.dayofweek.to_numpy(np.float32)
    dayofyear = date_index.dayofyear.to_numpy(np.float32)
    month = date_index.month.to_numpy(np.float32)
    step = np.arange(1, horizon + 1, dtype=np.float32)
    return np.column_stack(
        [
            np.sin(2 * np.pi * dayofweek / 7),
            np.cos(2 * np.pi * dayofweek / 7),
            np.sin(2 * np.pi * dayofyear / 365.25),
            np.cos(2 * np.pi * dayofyear / 365.25),
            np.sin(2 * np.pi * month / 12),
            np.cos(2 * np.pi * month / 12),
            (dayofweek >= 5).astype(np.float32),
            step / horizon,
            np.log1p(step),
            np.sin(2 * np.pi * step / 7),
            np.cos(2 * np.pi * step / 7),
            np.sin(2 * np.pi * step / 30),
            np.cos(2 * np.pi * step / 30),
            np.sin(2 * np.pi * step / 90),
            np.cos(2 * np.pi * step / 90),
        ]
    ).astype(np.float32)


def make_scalar_dataset(
    x_windows: np.ndarray,
    y_windows: np.ndarray,
    starts: np.ndarray,
    daily_index: pd.DatetimeIndex,
    input_len: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    history = summarize_history(x_windows)
    rows = []
    for i, start in enumerate(starts):
        forecast_dates = daily_index[start + input_len : start + input_len + horizon]
        future = future_calendar_features(forecast_dates, horizon)
        rows.append(np.hstack([np.repeat(history[i : i + 1], horizon, axis=0), future]))
    return np.vstack(rows).astype(np.float32), y_windows.reshape(-1).astype(np.float32)
