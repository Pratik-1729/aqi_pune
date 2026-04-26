from __future__ import annotations

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


DEFAULT_FEATURE_NAMES = [
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "carbon_monoxide",
    "ozone",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "surface_pressure",
    "AQI_prev_day",
]


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1))))
    mae = float(mean_absolute_error(y_true.reshape(-1), y_pred.reshape(-1)))
    return {"rmse": rmse, "mae": mae}


def generate_feature_names(time_steps: int, grid_size: int, base_feature_names: list[str]) -> list[str]:
    names = []
    for t_index in range(time_steps):
        for grid_index in range(grid_size):
            for feature_name in base_feature_names:
                names.append(f"{feature_name}_t{t_index}_g{grid_index}")
    return names


def load_base_feature_names(input_dir: Path) -> list[str]:
    feature_names_path = input_dir / "feature_names.csv"
    if feature_names_path.exists():
        return pd.read_csv(feature_names_path)["feature"].tolist()
    return DEFAULT_FEATURE_NAMES


def chronological_split(
    x_data: np.ndarray,
    y_data: np.ndarray,
    test_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    split_index = int(len(x_data) * (1 - test_fraction))
    if split_index <= 0 or split_index >= len(x_data):
        raise ValueError("Not enough sequences for a chronological split.")

    return (
        x_data[:split_index],
        x_data[split_index:],
        y_data[:split_index],
        y_data[split_index:],
        split_index,
    )


def previous_day_baseline(y_data: np.ndarray, test_start_index: int) -> tuple[np.ndarray, dict[str, float]]:
    baseline_pred = y_data[test_start_index - 1:len(y_data) - 1]
    baseline_true = y_data[test_start_index:]
    return baseline_pred, evaluate(baseline_true, baseline_pred)


def train_ml_models(input_dir: str = "data/processed/", output_dir: str = "outputs/"):
    input_dir_path = Path(input_dir)
    output_dir_path = Path(output_dir)
    model_dir_path = Path("models")

    output_dir_path.mkdir(parents=True, exist_ok=True)
    model_dir_path.mkdir(parents=True, exist_ok=True)

    print("Loading feature tensors...")
    x_data = np.load(input_dir_path / "X.npy")
    y_data = np.load(input_dir_path / "Y.npy")

    x_flat = x_data.reshape(x_data.shape[0], -1)
    x_train, x_test, y_train, y_test, test_start_index = chronological_split(x_flat, y_data, test_fraction=0.2)

    print("Flattened feature shape:", x_flat.shape)
    print("Train sequences:", len(x_train), "Test sequences:", len(x_test))

    print("\nTraining Linear Regression...")
    lr_model = LinearRegression()
    lr_model.fit(x_train, y_train)
    lr_pred = lr_model.predict(x_test)
    lr_metrics = evaluate(y_test, lr_pred)
    print(f"LR RMSE: {lr_metrics['rmse']:.4f}")
    print(f"LR MAE: {lr_metrics['mae']:.4f}")

    print("\nTraining Random Forest...")
    rf_model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(x_train, y_train)
    rf_pred = rf_model.predict(x_test)
    rf_metrics = evaluate(y_test, rf_pred)
    print(f"RF RMSE: {rf_metrics['rmse']:.4f}")
    print(f"RF MAE: {rf_metrics['mae']:.4f}")

    baseline_pred, baseline_metrics = previous_day_baseline(y_data, test_start_index)
    print("\nPrevious-day baseline...")
    print(f"Baseline RMSE: {baseline_metrics['rmse']:.4f}")
    print(f"Baseline MAE: {baseline_metrics['mae']:.4f}")

    joblib.dump(rf_model, model_dir_path / "rf.pkl")
    joblib.dump(lr_model, model_dir_path / "lr.pkl")

    np.save(output_dir_path / "y_test_ml.npy", y_test)
    np.save(output_dir_path / "y_pred_rf.npy", rf_pred)
    np.save(output_dir_path / "y_pred_lr.npy", lr_pred)
    np.save(output_dir_path / "y_pred_baseline.npy", baseline_pred)
    pd.DataFrame(
        [
            {"model": "Random Forest", "rmse": rf_metrics["rmse"], "mae": rf_metrics["mae"]},
            {"model": "Linear Regression", "rmse": lr_metrics["rmse"], "mae": lr_metrics["mae"]},
            {"model": "Previous-day baseline", "rmse": baseline_metrics["rmse"], "mae": baseline_metrics["mae"]},
        ]
    ).sort_values("rmse").to_csv(output_dir_path / "ml_model_comparison.csv", index=False)

    base_feature_names = load_base_feature_names(input_dir_path)
    feature_names = generate_feature_names(
        time_steps=x_data.shape[1],
        grid_size=x_data.shape[2],
        base_feature_names=base_feature_names,
    )
    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": rf_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(output_dir_path / "feature_importance.csv", index=False)

    metrics_payload = {
        "split_strategy": "chronological_80_20",
        "best_model": min(
            {
                "linear_regression": lr_metrics,
                "random_forest": rf_metrics,
            }.items(),
            key=lambda item: item[1]["rmse"],
        )[0],
        "baseline_previous_day": baseline_metrics,
        "linear_regression": lr_metrics,
        "random_forest": rf_metrics,
    }
    (output_dir_path / "ml_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )

    sequence_dates_path = input_dir_path / "sequence_target_dates.csv"
    if sequence_dates_path.exists():
        sequence_dates = pd.read_csv(sequence_dates_path, parse_dates=["target_date"])
        test_dates = sequence_dates.iloc[len(x_train):].reset_index(drop=True)
        test_dates.to_csv(output_dir_path / "ml_test_dates.csv", index=False)

    print("Saved ML models, predictions, and metrics")
    return rf_model, lr_model
