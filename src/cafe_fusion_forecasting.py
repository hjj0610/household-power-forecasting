from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .feature_engineering import feature_columns, make_scalar_dataset, make_windows
    from .power_forecasting import (
        LSTMForecaster,
        ensure_dirs,
        fit_fixed_epochs,
        inverse_target,
        load_daily_data,
        predict,
        prepare_window_data,
        set_seed,
        train_model,
    )
except ImportError:
    from feature_engineering import feature_columns, make_scalar_dataset, make_windows
    from power_forecasting import (
        LSTMForecaster,
        ensure_dirs,
        fit_fixed_epochs,
        inverse_target,
        load_daily_data,
        predict,
        prepare_window_data,
        set_seed,
        train_model,
    )


MODEL_NAME = "cafe_fusion"
MODEL_DISPLAY = "CAFE-Fusion"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Leakage-free CAFE LSTM-Ridge fusion model.")
    parser.add_argument("--data", type=Path, default=Path("household_power_consumption.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_final_fusion"))
    parser.add_argument("--input-len", type=int, default=90)
    parser.add_argument("--horizons", type=int, nargs="+", default=[90, 365])
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    return parser.parse_args()


def ridge_predictions(
    daily: pd.DataFrame,
    horizon: int,
    input_len: int,
    train_ratio: float,
    val_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict]:
    cols = feature_columns()
    x, y, starts = make_windows(daily, input_len, horizon, cols)
    total = len(x)
    test_start = int(total * train_ratio)
    development_end = test_start - horizon + 1
    val_count = max(1, int(development_end * val_ratio))
    val_start = development_end - val_count

    train_idx = np.arange(val_start)
    val_idx = np.arange(val_start, development_end)
    trainval_idx = np.arange(development_end)
    test_idx = np.arange(test_start, total)

    x_train, y_train = make_scalar_dataset(x[train_idx], y[train_idx], starts[train_idx], daily.index, input_len, horizon)
    x_val, _ = make_scalar_dataset(x[val_idx], y[val_idx], starts[val_idx], daily.index, input_len, horizon)
    x_trainval, y_trainval = make_scalar_dataset(
        x[trainval_idx], y[trainval_idx], starts[trainval_idx], daily.index, input_len, horizon
    )
    x_test, _ = make_scalar_dataset(x[test_idx], y[test_idx], starts[test_idx], daily.index, input_len, horizon)

    best_alpha = None
    best_val_mse = float("inf")
    best_val_pred = None
    for alpha in [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(x_train, y_train)
        pred = model.predict(x_val).reshape(len(val_idx), horizon)
        mse = float(mean_squared_error(y[val_idx], pred))
        if mse < best_val_mse:
            best_alpha = alpha
            best_val_mse = mse
            best_val_pred = pred

    assert best_alpha is not None and best_val_pred is not None
    final_model = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
    final_model.fit(x_trainval, y_trainval)
    test_pred = final_model.predict(x_test).reshape(len(test_idx), horizon).astype(np.float32)
    split = {
        "total_windows": total,
        "train_windows": int(len(train_idx)),
        "validation_windows": int(len(val_idx)),
        "purged_windows": int(test_start - development_end),
        "test_windows": int(len(test_idx)),
        "ridge_alpha": float(best_alpha),
        "ridge_validation_mse": best_val_mse,
        "first_test_start_index": int(test_idx[0]),
    }
    return best_val_pred, test_pred, y[val_idx], best_alpha, split


def choose_weight(
    lstm_pred: np.ndarray,
    ridge_pred: np.ndarray,
    truth: np.ndarray,
    minimum_lstm_weight: float = 0.0,
) -> tuple[float, float]:
    best_weight = 1.0
    best_mse = float("inf")
    for weight in np.linspace(minimum_lstm_weight, 1.0, 41):
        pred = weight * lstm_pred + (1.0 - weight) * ridge_pred
        mse = float(mean_squared_error(truth, pred))
        if mse < best_mse:
            best_weight = float(weight)
            best_mse = mse
    return best_weight, best_mse


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    ensure_dirs(args.output_dir)
    daily, data_summary = load_daily_data(args.data, args.output_dir)
    cols = feature_columns()
    details = []
    split_summaries = {}

    for horizon in args.horizons:
        data = prepare_window_data(daily, cols, horizon, args.input_len, args.train_ratio, args.val_ratio)
        ridge_val_pred, ridge_test_pred, val_truth, alpha, split = ridge_predictions(
            daily, horizon, args.input_len, args.train_ratio, args.val_ratio
        )
        split_summaries[str(horizon)] = split
        best = None

        for seed in args.seeds:
            set_seed(seed)
            stage_model = LSTMForecaster(len(cols), horizon)
            stage_model, history = train_model(
                model=stage_model,
                data=data,
                seed=seed,
                device=torch.device("cpu"),
                epochs=args.epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                early_stopping=True,
            )
            lstm_val_scaled = predict(stage_model, data.x_val, torch.device("cpu"), args.batch_size)
            lstm_val_pred = inverse_target(lstm_val_scaled, data.target_mean, data.target_std)
            minimum_lstm_weight = 0.8 if horizon <= 90 else 0.0
            weight, validation_mse = choose_weight(
                lstm_val_pred,
                ridge_val_pred,
                val_truth,
                minimum_lstm_weight=minimum_lstm_weight,
            )

            selected_epoch = int(history["best_epoch"])
            set_seed(seed)
            final_lstm = LSTMForecaster(len(cols), horizon)
            final_lstm = fit_fixed_epochs(
                model=final_lstm,
                x=np.concatenate([data.x_train, data.x_val], axis=0),
                y=np.concatenate([data.y_train, data.y_val], axis=0),
                seed=seed,
                device=torch.device("cpu"),
                epochs=selected_epoch,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
            )
            lstm_test_scaled = predict(final_lstm, data.x_test, torch.device("cpu"), args.batch_size)
            lstm_test_pred = inverse_target(lstm_test_scaled, data.target_mean, data.target_std)
            pred = weight * lstm_test_pred + (1.0 - weight) * ridge_test_pred
            mse = float(mean_squared_error(data.y_test_raw, pred))
            mae = float(mean_absolute_error(data.y_test_raw, pred))
            row = {
                "horizon": horizon,
                "model": MODEL_NAME,
                "model_display": MODEL_DISPLAY,
                "seed": seed,
                "mse": mse,
                "mae": mae,
                "lstm_weight": weight,
                "ridge_weight": 1.0 - weight,
                "ridge_alpha": alpha,
                "validation_mse": validation_mse,
                "selected_epoch": selected_epoch,
            }
            details.append(row)
            print(
                f"h={horizon:3d} seed={seed} MSE={mse:.3f} MAE={mae:.3f} "
                f"w_lstm={weight:.2f} alpha={alpha:g} epoch={selected_epoch}",
                flush=True,
            )
            item = {"mse": mse, "pred": pred[0], "truth": data.y_test_raw[0], "seed": seed}
            if best is None or mse < best["mse"]:
                best = item

        assert best is not None
        pd.DataFrame(
            {
                "date": data.first_test_dates,
                "ground_truth": best["truth"],
                "prediction": best["pred"],
            }
        ).to_csv(args.output_dir / "predictions" / f"{MODEL_NAME}_h{horizon}_best_window.csv", index=False)

    detail_df = pd.DataFrame(details)
    detail_df.to_csv(args.output_dir / "tables" / "metrics_detail.csv", index=False)
    summary = (
        detail_df.groupby(["horizon", "model"], as_index=False)
        .agg(
            mse_mean=("mse", "mean"),
            mse_std=("mse", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            lstm_weight_mean=("lstm_weight", "mean"),
            ridge_weight_mean=("ridge_weight", "mean"),
            selected_epoch_mean=("selected_epoch", "mean"),
        )
        .sort_values("horizon")
    )
    summary.to_csv(args.output_dir / "tables" / "metrics_summary.csv", index=False)
    data_summary["model"] = MODEL_DISPLAY
    data_summary["split_summaries"] = split_summaries
    data_summary["note"] = "All fusion weights and Ridge alpha values were selected only on validation data."
    with (args.output_dir / "tables" / "data_summary.json").open("w", encoding="utf-8") as f:
        json.dump(data_summary, f, ensure_ascii=False, indent=2)
    print("\nMetric summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
