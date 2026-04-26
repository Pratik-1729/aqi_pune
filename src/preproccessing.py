from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


FEATURE_COLUMNS = [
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

PM25_BP = [
    (0, 30, 0, 50),
    (31, 60, 51, 100),
    (61, 90, 101, 200),
    (91, 120, 201, 300),
    (121, 250, 301, 400),
    (251, 500, 401, 500),
]

PM10_BP = [
    (0, 50, 0, 50),
    (51, 100, 51, 100),
    (101, 250, 101, 200),
    (251, 350, 201, 300),
    (351, 430, 301, 400),
    (431, 600, 401, 500),
]

NO2_BP = [
    (0, 40, 0, 50),
    (41, 80, 51, 100),
    (81, 180, 101, 200),
    (181, 280, 201, 300),
    (281, 400, 301, 400),
    (401, 600, 401, 500),
]


def calculate_sub_index(cp: float, breakpoints: list[tuple[int, int, int, int]]) -> float:
    for c_low, c_high, i_low, i_high in breakpoints:
        if c_low <= cp <= c_high:
            return ((i_high - i_low) / (c_high - c_low)) * (cp - c_low) + i_low
    return np.nan


def compute_aqi(row: pd.Series) -> float:
    sub_indices = []

    if not np.isnan(row["pm2_5"]):
        sub_indices.append(calculate_sub_index(row["pm2_5"], PM25_BP))

    if not np.isnan(row["pm10"]):
        sub_indices.append(calculate_sub_index(row["pm10"], PM10_BP))

    if not np.isnan(row["nitrogen_dioxide"]):
        sub_indices.append(calculate_sub_index(row["nitrogen_dioxide"], NO2_BP))

    return float(np.nanmax(sub_indices)) if sub_indices else np.nan


def aqi_category(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Satisfactory"
    if aqi <= 200:
        return "Moderate"
    if aqi <= 300:
        return "Poor"
    if aqi <= 400:
        return "Very Poor"
    return "Severe"


def save_preprocessing_metadata(
    daily_df: pd.DataFrame,
    scaler: MinMaxScaler,
    output_dir: Path,
) -> None:
    grid_metadata = (
        daily_df[["grid_id", "lat", "lon"]]
        .drop_duplicates()
        .sort_values("grid_id")
        .reset_index(drop=True)
    )
    grid_metadata.to_csv(output_dir / "grid_metadata.csv", index=False)

    scaler_stats = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS + ["AQI_prev_day"],
            "data_min": list(scaler.data_min_) + [daily_df["AQI_cpcb"].min()],
            "data_max": list(scaler.data_max_) + [daily_df["AQI_cpcb"].max()],
            "data_range": list(scaler.data_range_) + [daily_df["AQI_cpcb"].max() - daily_df["AQI_cpcb"].min()],
        }
    )
    scaler_stats.to_csv(output_dir / "scaler_metadata.csv", index=False)


def preprocess_data(input_path: str, output_path: str) -> pd.DataFrame:
    print("Loading raw data...")
    df = pd.read_csv(input_path)

    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values(["lat", "lon", "time"]).reset_index(drop=True)

    # Fill missing values independently for each grid location.
    df[FEATURE_COLUMNS] = (
        df.groupby(["lat", "lon"])[FEATURE_COLUMNS]
        .transform(lambda part: part.ffill().bfill())
    )
    df = df.drop_duplicates(subset=["time", "lat", "lon"])

    df["date"] = df["time"].dt.floor("D")
    daily_df = (
        df.groupby(["date", "lat", "lon"], as_index=False)[FEATURE_COLUMNS]
        .mean()
        .sort_values(["date", "lat", "lon"])
        .reset_index(drop=True)
    )

    print("Computing CPCB AQI...")
    daily_df["AQI_cpcb"] = daily_df.apply(compute_aqi, axis=1)
    daily_df = daily_df.dropna(subset=["AQI_cpcb"]).reset_index(drop=True)
    daily_df["AQI_category"] = daily_df["AQI_cpcb"].apply(aqi_category)

    grid_points = (
        daily_df[["lat", "lon"]]
        .drop_duplicates()
        .sort_values(["lat", "lon"])
        .reset_index(drop=True)
    )
    grid_points["grid_id"] = range(len(grid_points))
    daily_df = daily_df.merge(grid_points, on=["lat", "lon"], how="left")

    print("Scaling features...")
    scaler = MinMaxScaler()
    daily_df[FEATURE_COLUMNS] = scaler.fit_transform(daily_df[FEATURE_COLUMNS])

    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    daily_df.to_csv(output_path_obj, index=False)
    save_preprocessing_metadata(daily_df, scaler, output_path_obj.parent)

    print("Preprocessing complete")
    print("Shape:", daily_df.shape)
    print("Total grids:", daily_df["grid_id"].nunique())

    return daily_df
