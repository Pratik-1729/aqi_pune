from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


BASE_FEATURES = [
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "carbon_monoxide",
    "ozone",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "surface_pressure",
]

AQI_HISTORY_FEATURES = [
    "AQI_current",
    "AQI_lag_1",
    "AQI_lag_2",
    "AQI_lag_7",
    "AQI_roll3",
    "AQI_roll7",
]

CALENDAR_FEATURES = [
    "dayofweek_sin",
    "dayofweek_cos",
    "month_sin",
    "month_cos",
]

FEATURES = BASE_FEATURES + AQI_HISTORY_FEATURES + CALENDAR_FEATURES

TARGET = "AQI_cpcb"
TIME_STEPS = 14
GRID_SIZE = 25


def create_features(input_path: str, output_dir: str = "data/processed/") -> tuple[np.ndarray, np.ndarray]:
    print("Loading processed data...")
    df = pd.read_csv(input_path)
    df["date"] = pd.to_datetime(df["date"])

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    if "grid_id" not in df.columns:
        raise ValueError("grid_id missing. Run preprocessing first.")

    unique_grids = df["grid_id"].nunique()
    if unique_grids != GRID_SIZE:
        raise ValueError(f"Expected {GRID_SIZE} grids, got {unique_grids}")

    df = df.sort_values(["date", "grid_id"]).reset_index(drop=True)
    print("Creating AQI history and calendar features...")

    df["AQI_current"] = df[TARGET]
    grouped_aqi = df.groupby("grid_id")[TARGET]
    df["AQI_lag_1"] = grouped_aqi.shift(1)
    df["AQI_lag_2"] = grouped_aqi.shift(2)
    df["AQI_lag_7"] = grouped_aqi.shift(7)
    df["AQI_roll3"] = (
        grouped_aqi.transform(lambda series: series.rolling(window=3, min_periods=3).mean())
    )
    df["AQI_roll7"] = (
        grouped_aqi.transform(lambda series: series.rolling(window=7, min_periods=7).mean())
    )

    day_of_week = df["date"].dt.dayofweek
    month = df["date"].dt.month
    df["dayofweek_sin"] = np.sin(2 * np.pi * day_of_week / 7.0)
    df["dayofweek_cos"] = np.cos(2 * np.pi * day_of_week / 7.0)
    df["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12.0)

    x_days = []
    y_days = []
    valid_dates = []

    print("Building daily spatial matrices...")
    for date_value, group in df.groupby("date"):
        day_frame = group.sort_values("grid_id")
        if len(day_frame) != GRID_SIZE or day_frame[FEATURES].isna().any().any():
            continue

        x_days.append(day_frame[FEATURES].to_numpy(dtype=float))
        y_days.append(day_frame[TARGET].to_numpy(dtype=float))
        valid_dates.append(pd.Timestamp(date_value))

    x_array = np.asarray(x_days, dtype=float)
    y_array = np.asarray(y_days, dtype=float)

    print("Daily matrix shapes:", x_array.shape, y_array.shape)
    print("Creating rolling sequences...")

    x_final = []
    y_final = []
    target_dates = []

    for index in range(len(x_array) - TIME_STEPS):
        x_final.append(x_array[index:index + TIME_STEPS])
        y_final.append(y_array[index + TIME_STEPS])
        target_dates.append(valid_dates[index + TIME_STEPS])

    x_final = np.asarray(x_final, dtype=float)
    y_final = np.asarray(y_final, dtype=float)

    np.save(output_dir_path / "X.npy", x_final)
    np.save(output_dir_path / "Y.npy", y_final)
    pd.DataFrame({"feature": FEATURES}).to_csv(output_dir_path / "feature_names.csv", index=False)
    pd.DataFrame({"target_date": target_dates}).to_csv(
        output_dir_path / "sequence_target_dates.csv",
        index=False,
    )

    print("Final sequence shapes:", x_final.shape, y_final.shape)
    print("Saved tensors and sequence dates")

    return x_final, y_final
