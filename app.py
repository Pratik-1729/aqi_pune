from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
import warnings

import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
import tensorflow as tf
from sklearn.exceptions import InconsistentVersionWarning


APP_DIR = Path(__file__).resolve().parent
PROCESSED_DATA_PATH = APP_DIR / "data" / "processed" / "pune_clean.csv"
RAW_DATA_PATH = APP_DIR / "data" / "raw" / "pune.csv"
X_PATH = APP_DIR / "data" / "processed" / "X.npy"
Y_PATH = APP_DIR / "data" / "processed" / "Y.npy"
SEQUENCE_DATES_PATH = APP_DIR / "data" / "processed" / "sequence_target_dates.csv"
SCALER_METADATA_PATH = APP_DIR / "data" / "processed" / "scaler_metadata.csv"
FEATURE_NAMES_PATH = APP_DIR / "data" / "processed" / "feature_names.csv"
MODEL_PATH = APP_DIR / "models" / "best_model.keras"
MODEL_TYPE_PATH = APP_DIR / "models" / "model_type.txt"
SERVING_MODEL_PATH = APP_DIR / "models" / "serving_model.json"
DL_INFERENCE_META_PATH = APP_DIR / "models" / "dl_inference_meta.json"
FEATURE_IMPORTANCE_PATH = APP_DIR / "outputs" / "feature_importance.csv"
DL_METRICS_PATH = APP_DIR / "outputs" / "dl_metrics.json"
ML_METRICS_PATH = APP_DIR / "outputs" / "ml_metrics.json"

PUNE_CENTER = {"lat": 18.5204, "lon": 73.8567}
LOCAL_TIMEZONE = "Asia/Kolkata"
FORECAST_DAYS = 5

BASE_FEATURE_COLUMNS = [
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

POLLUTANT_COLUMNS = BASE_FEATURE_COLUMNS[:5]
WEATHER_COLUMNS = BASE_FEATURE_COLUMNS[5:9]

AQI_BANDS = [
    (0, 50, "Good"),
    (51, 100, "Satisfactory"),
    (101, 200, "Moderate"),
    (201, 300, "Poor"),
    (301, 400, "Very Poor"),
    (401, float("inf"), "Severe"),
]


st.set_page_config(
    page_title="Pune AQI Intelligence System",
    page_icon="🌍",
    layout="wide",
)
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        st.error(f"{label} not found: `{path}`")
        st.stop()


def classify_aqi(value: float) -> str:
    for lower, upper, label in AQI_BANDS:
        if lower <= value <= upper:
            return label
    return "Unknown"


def format_date(value: pd.Timestamp) -> str:
    return pd.Timestamp(value).strftime("%d %b %Y")


def format_metric_value(value: Optional[float], decimals: int = 1) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.{decimals}f}"


def safe_model_name() -> str:
    if SERVING_MODEL_PATH.exists():
        return json.loads(SERVING_MODEL_PATH.read_text(encoding="utf-8")).get("name", "Serving model")
    if MODEL_TYPE_PATH.exists():
        return MODEL_TYPE_PATH.read_text(encoding="utf-8").strip()
    return "Deep Learning Model"


def request_json(url: str, params: dict, timeout: int = 20) -> dict:
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    return response.json()


def patch_sklearn_model_compat(model_obj):
    estimators = getattr(model_obj, "estimators_", None)
    if estimators is None:
        return model_obj

    # Compatibility shim for models serialized with sklearn versions
    # that did not include monotonic_cst on tree estimators.
    for estimator in estimators:
        if not hasattr(estimator, "monotonic_cst"):
            setattr(estimator, "monotonic_cst", None)
    return model_obj


def hourly_payload_to_frame(payload: dict, columns: list[str]) -> pd.DataFrame:
    hourly = payload.get("hourly", {})
    frame = pd.DataFrame({"time": pd.to_datetime(hourly.get("time", []))})
    for column in columns:
        frame[column] = hourly.get(column, [])
    return frame


def current_payload_to_dict(payload: dict, columns: list[str]) -> dict[str, Optional[float]]:
    current = payload.get("current", {})
    return {column: current.get(column) for column in columns}


@st.cache_resource(show_spinner="Loading trained model...")
def load_model():
    if SERVING_MODEL_PATH.exists():
        serving_info = json.loads(SERVING_MODEL_PATH.read_text(encoding="utf-8"))
        model_path = Path(serving_info["path"])
        if not model_path.is_absolute():
            model_path = APP_DIR / model_path
        framework = serving_info["framework"]
        if framework == "keras":
            return {
                "framework": "keras",
                "name": serving_info["name"],
                "model": tf.keras.models.load_model(model_path, compile=False),
            }
        if framework == "sklearn":
            loaded_model = joblib.load(model_path)
            loaded_model = patch_sklearn_model_compat(loaded_model)
            return {
                "framework": "sklearn",
                "name": serving_info["name"],
                "model": loaded_model,
            }

    require_file(MODEL_PATH, "Model file")
    return {
        "framework": "keras",
        "name": safe_model_name(),
        "model": tf.keras.models.load_model(MODEL_PATH, compile=False),
    }


@st.cache_data(show_spinner="Loading processed dataset...")
def load_processed_dataset() -> pd.DataFrame:
    require_file(PROCESSED_DATA_PATH, "Processed dataset")
    df = pd.read_csv(PROCESSED_DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["date", "grid_id"]).reset_index(drop=True)


@st.cache_data(show_spinner="Loading model feature tensors...")
def load_feature_arrays() -> tuple[np.ndarray, np.ndarray]:
    require_file(X_PATH, "Feature array")
    require_file(Y_PATH, "Target array")
    return np.load(X_PATH), np.load(Y_PATH)


@st.cache_data(show_spinner=False)
def load_model_feature_names() -> list[str]:
    require_file(FEATURE_NAMES_PATH, "Feature names metadata")
    return pd.read_csv(FEATURE_NAMES_PATH)["feature"].tolist()


@st.cache_data(show_spinner=False)
def load_training_metrics() -> tuple[Optional[dict], Optional[dict]]:
    dl_metrics = None
    ml_metrics = None
    if DL_METRICS_PATH.exists():
        dl_metrics = json.loads(DL_METRICS_PATH.read_text(encoding="utf-8"))
    if ML_METRICS_PATH.exists():
        ml_metrics = json.loads(ML_METRICS_PATH.read_text(encoding="utf-8"))
    return dl_metrics, ml_metrics


@st.cache_data(show_spinner=False)
def load_dl_inference_meta() -> Optional[dict]:
    if not DL_INFERENCE_META_PATH.exists():
        return None
    return json.loads(DL_INFERENCE_META_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_feature_importance() -> Optional[pd.DataFrame]:
    if not FEATURE_IMPORTANCE_PATH.exists():
        return None
    return pd.read_csv(FEATURE_IMPORTANCE_PATH)


@st.cache_data(show_spinner=False)
def load_sequence_target_dates() -> Optional[list[pd.Timestamp]]:
    if not SEQUENCE_DATES_PATH.exists():
        return None
    sequence_dates = pd.read_csv(SEQUENCE_DATES_PATH, parse_dates=["target_date"])
    return sequence_dates["target_date"].tolist()


@st.cache_data(show_spinner="Computing training feature ranges...")
def compute_feature_ranges() -> pd.DataFrame:
    require_file(SCALER_METADATA_PATH, "Scaler metadata")
    scaler_metadata = pd.read_csv(SCALER_METADATA_PATH)
    return scaler_metadata.rename(
        columns={"data_min": "min", "data_max": "max", "data_range": "range"}
    ).set_index("feature")


def scale_feature_frame(frame: pd.DataFrame, feature_ranges: pd.DataFrame) -> pd.DataFrame:
    scaled = frame.copy()

    for column in BASE_FEATURE_COLUMNS:
        min_value = float(feature_ranges.loc[column, "min"])
        value_range = float(feature_ranges.loc[column, "range"])
        if value_range == 0:
            scaled[column] = 0.0
        else:
            scaled[column] = (scaled[column] - min_value) / value_range
            scaled[column] = scaled[column].clip(lower=0.0, upper=1.0)

    return scaled


def prepare_model_input(model, sample: np.ndarray) -> np.ndarray:
    input_shape = model.input_shape

    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    if len(input_shape) == 4:
        return sample.reshape(1, sample.shape[0], sample.shape[1], sample.shape[2])

    if len(input_shape) == 5:
        time_steps, grid_size, feature_count = sample.shape
        grid_dim = int(np.sqrt(grid_size))
        if grid_dim * grid_dim != grid_size:
            raise ValueError(f"Grid size {grid_size} is not a perfect square.")
        return sample.reshape(1, time_steps, grid_dim, grid_dim, feature_count)

    raise ValueError(f"Unsupported model input shape: {input_shape}")


def scale_aqi_values(values: np.ndarray, feature_ranges: pd.DataFrame) -> np.ndarray:
    aqi_feature_name = "AQI_prev_day" if "AQI_prev_day" in feature_ranges.index else "AQI_cpcb"
    min_value = float(feature_ranges.loc[aqi_feature_name, "min"])
    value_range = float(feature_ranges.loc[aqi_feature_name, "range"])
    if value_range == 0:
        return np.zeros_like(values, dtype=float)
    return np.clip((values - min_value) / value_range, 0.0, 1.0)


def predict_aqi(model_bundle, sequence: np.ndarray, dl_inference_meta: Optional[dict] = None) -> np.ndarray:
    if model_bundle["framework"] == "keras":
        model_input = np.asarray(sequence, dtype=float)
        if dl_inference_meta is not None:
            feature_mean = np.asarray(dl_inference_meta["feature_mean"], dtype=float).reshape(1, 1, 1, -1)
            feature_std = np.asarray(dl_inference_meta["feature_std"], dtype=float).reshape(1, 1, 1, -1)
            model_input = (model_input - feature_mean) / feature_std

        prediction = model_bundle["model"].predict(
            prepare_model_input(model_bundle["model"], model_input),
            verbose=0,
        )[0]

        if dl_inference_meta is None or dl_inference_meta.get("mode") != "residual_aqi":
            return np.asarray(prediction, dtype=float)

        target_mean = float(dl_inference_meta["target_mean"])
        target_std = float(dl_inference_meta["target_std"])
        aqi_feature_index = int(dl_inference_meta["aqi_feature_index"])
        baseline = np.asarray(sequence[-1, :, aqi_feature_index], dtype=float)
        residual_pred = (np.asarray(prediction, dtype=float) * target_std) + target_mean
        return baseline + residual_pred

    flat_sequence = sequence.reshape(1, -1)
    prediction = model_bundle["model"].predict(flat_sequence)[0]
    return np.asarray(prediction, dtype=float)


def make_result_frame(grid_df: pd.DataFrame, values: np.ndarray, column_name: str) -> pd.DataFrame:
    result = grid_df.copy()
    result[column_name] = np.asarray(values, dtype=float)
    result["AQI Category"] = result[column_name].apply(classify_aqi)
    return result


def build_map(data: pd.DataFrame, value_col: str, tooltip_label: str) -> pdk.Deck:
    map_df = data.copy()
    map_df["aqi_clip"] = map_df[value_col].clip(lower=0, upper=400)
    map_df["fill_r"] = (map_df["aqi_clip"] * 1.8).clip(lower=0, upper=255).round().astype(int)
    map_df["fill_g"] = (220 - map_df["aqi_clip"] * 0.6).clip(lower=40, upper=220).round().astype(int)
    map_df["fill_b"] = 90
    map_df["fill_a"] = 180

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[lon, lat]",
        get_radius=3200,
        get_fill_color="[fill_r, fill_g, fill_b, fill_a]",
        pickable=True,
    )

    view_state = pdk.ViewState(
        latitude=float(map_df["lat"].mean()),
        longitude=float(map_df["lon"].mean()),
        zoom=10,
        pitch=0,
    )

    return pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip={
            "html": (
                f"<b>Grid:</b> {{grid_id}}<br/>"
                f"<b>{tooltip_label}:</b> {{{value_col}}}<br/>"
                "<b>Category:</b> {AQI Category}<br/>"
                "<b>Lat:</b> {lat}<br/>"
                "<b>Lon:</b> {lon}"
            ),
            "style": {"backgroundColor": "#111827", "color": "white"},
        },
        map_style="light",
    )


@st.cache_data(ttl=1800, show_spinner="Fetching current weather and air-quality...")
def fetch_live_conditions() -> tuple[dict[str, Optional[float]], pd.DataFrame]:
    weather_payload = request_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": PUNE_CENTER["lat"],
            "longitude": PUNE_CENTER["lon"],
            "current": ",".join(
                [
                    "temperature_2m",
                    "relative_humidity_2m",
                    "wind_speed_10m",
                    "surface_pressure",
                ]
            ),
            "daily": ",".join(
                [
                    "temperature_2m_max",
                    "temperature_2m_min",
                    "precipitation_sum",
                    "wind_speed_10m_max",
                ]
            ),
            "timezone": LOCAL_TIMEZONE,
            "forecast_days": FORECAST_DAYS,
        },
    )

    air_payload = request_json(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        {
            "latitude": PUNE_CENTER["lat"],
            "longitude": PUNE_CENTER["lon"],
            "current": ",".join(["pm2_5", "pm10", "nitrogen_dioxide", "ozone", "us_aqi"]),
            "timezone": LOCAL_TIMEZONE,
            "forecast_days": FORECAST_DAYS,
        },
    )

    current_summary = {
        **current_payload_to_dict(
            weather_payload,
            ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "surface_pressure"],
        ),
        **current_payload_to_dict(
            air_payload,
            ["pm2_5", "pm10", "nitrogen_dioxide", "ozone", "us_aqi"],
        ),
    }

    daily = pd.DataFrame(weather_payload.get("daily", {}))
    if not daily.empty and "time" in daily.columns:
        daily["time"] = pd.to_datetime(daily["time"])

    return current_summary, daily


@st.cache_data(ttl=3600, show_spinner="Fetching future weather and pollution forecasts...")
def fetch_future_grid_features(grid_df: pd.DataFrame) -> pd.DataFrame:
    future_frames = []

    for row in grid_df.itertuples(index=False):
        weather_payload = request_json(
            "https://api.open-meteo.com/v1/forecast",
            {
                "latitude": row.lat,
                "longitude": row.lon,
                "hourly": ",".join(WEATHER_COLUMNS),
                "timezone": LOCAL_TIMEZONE,
                "forecast_days": FORECAST_DAYS,
            },
        )

        air_payload = request_json(
            "https://air-quality-api.open-meteo.com/v1/air-quality",
            {
                "latitude": row.lat,
                "longitude": row.lon,
                "hourly": ",".join(POLLUTANT_COLUMNS),
                "timezone": LOCAL_TIMEZONE,
                "forecast_days": FORECAST_DAYS,
            },
        )

        weather_frame = hourly_payload_to_frame(weather_payload, WEATHER_COLUMNS)
        air_frame = hourly_payload_to_frame(air_payload, POLLUTANT_COLUMNS)
        merged = weather_frame.merge(air_frame, on="time", how="inner")

        if merged.empty:
            continue

        merged["date"] = merged["time"].dt.floor("D")
        daily_frame = (
            merged.groupby("date", as_index=False)[BASE_FEATURE_COLUMNS]
            .mean()
            .sort_values("date")
        )
        daily_frame["grid_id"] = row.grid_id
        daily_frame["lat"] = row.lat
        daily_frame["lon"] = row.lon
        future_frames.append(daily_frame)

    if not future_frames:
        raise ValueError("No future forecast data could be fetched from the APIs.")

    result = pd.concat(future_frames, ignore_index=True)
    result["date"] = pd.to_datetime(result["date"])
    return result.sort_values(["date", "grid_id"]).reset_index(drop=True)


def build_model_feature_frame(
    base_day_frame: pd.DataFrame,
    feature_names: list[str],
    feature_ranges: pd.DataFrame,
    aqi_history: dict[int, list[float]],
    target_date: pd.Timestamp,
) -> pd.DataFrame:
    frame = base_day_frame.copy()
    frame = scale_feature_frame(frame, feature_ranges)

    for feature in feature_names:
        if feature in BASE_FEATURE_COLUMNS:
            continue
        frame[feature] = 0.0

    day_of_week = pd.Timestamp(target_date).dayofweek
    month = pd.Timestamp(target_date).month
    if "dayofweek_sin" in frame.columns:
        frame["dayofweek_sin"] = np.sin(2 * np.pi * day_of_week / 7.0)
    if "dayofweek_cos" in frame.columns:
        frame["dayofweek_cos"] = np.cos(2 * np.pi * day_of_week / 7.0)
    if "month_sin" in frame.columns:
        frame["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12.0)
    if "month_cos" in frame.columns:
        frame["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12.0)

    for row in frame.itertuples():
        history = aqi_history[int(row.grid_id)]
        latest = history[-1]
        lag2 = history[-2] if len(history) >= 2 else latest
        lag7 = history[-7] if len(history) >= 7 else history[0]
        roll3 = float(np.mean(history[-3:])) if len(history) >= 3 else float(np.mean(history))
        roll7 = float(np.mean(history[-7:])) if len(history) >= 7 else float(np.mean(history))

        frame.loc[frame["grid_id"] == int(row.grid_id), "AQI_current"] = latest
        if "AQI_lag_1" in frame.columns:
            frame.loc[frame["grid_id"] == int(row.grid_id), "AQI_lag_1"] = latest
        if "AQI_lag_2" in frame.columns:
            frame.loc[frame["grid_id"] == int(row.grid_id), "AQI_lag_2"] = lag2
        if "AQI_lag_7" in frame.columns:
            frame.loc[frame["grid_id"] == int(row.grid_id), "AQI_lag_7"] = lag7
        if "AQI_roll3" in frame.columns:
            frame.loc[frame["grid_id"] == int(row.grid_id), "AQI_roll3"] = roll3
        if "AQI_roll7" in frame.columns:
            frame.loc[frame["grid_id"] == int(row.grid_id), "AQI_roll7"] = roll7

    return frame


def generate_future_predictions(
    model_bundle,
    history_seed: np.ndarray,
    history_window: int,
    grid_df: pd.DataFrame,
    feature_ranges: pd.DataFrame,
    feature_names: list[str],
    dl_inference_meta: Optional[dict],
    latest_actual_aqi: np.ndarray,
) -> tuple[list[dict], pd.DataFrame]:
    future_raw = fetch_future_grid_features(grid_df)

    history_sequence = [history_seed[index] for index in range(len(history_seed))]
    aqi_history = {
        int(grid_id): [float(value)]
        for grid_id, value in zip(grid_df["grid_id"], np.asarray(latest_actual_aqi, dtype=float))
    }
    forecast_records = []

    for future_date in sorted(future_raw["date"].unique()):
        day_base_frame = future_raw[future_raw["date"] == future_date].sort_values("grid_id")

        if len(day_base_frame) != len(grid_df):
            continue

        day_frame = build_model_feature_frame(
            base_day_frame=day_base_frame,
            feature_names=feature_names,
            feature_ranges=feature_ranges,
            aqi_history=aqi_history,
            target_date=pd.Timestamp(future_date),
        )
        day_features = day_frame[feature_names].to_numpy(dtype=float)
        model_input = np.asarray(history_sequence[-history_window:], dtype=float)
        day_prediction = predict_aqi(model_bundle, model_input, dl_inference_meta)

        forecast_records.append(
            {
                "date": pd.Timestamp(future_date),
                "prediction": day_prediction,
                "feature_frame": day_frame[["grid_id", "lat", "lon", *feature_names]].copy(),
            }
        )
        history_sequence.append(day_features)
        for grid_id, pred in zip(grid_df["grid_id"], day_prediction):
            aqi_history[int(grid_id)].append(float(pred))

    if not forecast_records:
        raise ValueError("Forecast API did not return a complete future grid.")

    summary_rows = []
    for record in forecast_records:
        values = record["prediction"]
        summary_rows.append(
            {
                "date": record["date"],
                "average_aqi": float(values.mean()),
                "max_aqi": float(values.max()),
                "min_aqi": float(values.min()),
                "top_hotspot_grid": int(grid_df.iloc[int(np.argmax(values))]["grid_id"]),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return forecast_records, summary_df


model = load_model()
processed_df = load_processed_dataset()
x_all, y_all = load_feature_arrays()
feature_names = load_model_feature_names()
dl_metrics, ml_metrics = load_training_metrics()
dl_inference_meta = load_dl_inference_meta()
feature_importance = load_feature_importance()
sequence_target_dates = load_sequence_target_dates()
model_name = safe_model_name()

grid_df = (
    processed_df[["grid_id", "lat", "lon"]]
    .drop_duplicates()
    .sort_values("grid_id")
    .reset_index(drop=True)
)

historical_dates = sorted(processed_df["date"].drop_duplicates().tolist())
feature_ranges = compute_feature_ranges()

history_window = int(x_all.shape[1]) if x_all.ndim >= 2 else 1
historical_eval_dates = historical_dates[history_window:]

if len(historical_eval_dates) != len(x_all):
    historical_eval_dates = historical_dates[-len(x_all):]

if sequence_target_dates and len(sequence_target_dates) == len(x_all):
    historical_eval_dates = sequence_target_dates

if len(grid_df) != y_all.shape[1]:
    st.error(
        "Grid metadata does not match target shape. "
        f"Expected {len(grid_df)} grids, but targets contain {y_all.shape[1]} values."
    )
    st.stop()


st.title("Pune AQI Intelligence System")
st.caption(
    "Historical validation, future AQI forecasting, and live weather monitoring for Pune."
)

sidebar = st.sidebar
sidebar.header("Controls")
if sidebar.button("Refresh live and future data"):
    fetch_live_conditions.clear()
    fetch_future_grid_features.clear()
    st.session_state.pop("future_forecast_cache_ready", None)
    st.rerun()

selected_historical_date = sidebar.selectbox(
    "Historical evaluation date",
    historical_eval_dates,
    format_func=format_date,
)
historical_idx = historical_eval_dates.index(selected_historical_date)

sidebar.caption(
    f"Historical data coverage: {format_date(historical_dates[0])} to {format_date(historical_dates[-1])}"
)

historical_prediction = predict_aqi(model, x_all[historical_idx], dl_inference_meta)
historical_actual = np.asarray(y_all[historical_idx], dtype=float)
historical_error = np.abs(historical_actual - historical_prediction)

predicted_frame = make_result_frame(grid_df, historical_prediction, "Predicted AQI")
actual_frame = make_result_frame(grid_df, historical_actual, "Actual AQI")
error_frame = make_result_frame(grid_df, historical_error, "Absolute Error")

summary_cols = st.columns(3)
summary_cols[0].metric("Avg predicted AQI", f"{historical_prediction.mean():.1f}")
summary_cols[1].metric("Max predicted AQI", f"{historical_prediction.max():.1f}")
summary_cols[2].metric("Evaluation date", format_date(selected_historical_date))

tabs = st.tabs(
    [
        "Historical AQI",
        "Future AQI Forecast",
        "Live Weather",
        "Grid Analysis",
        "Model Insights",
    ]
)

with tabs[0]:
    left_col, right_col = st.columns([1, 1.7], gap="large")

    with left_col:
        st.subheader("Historical prediction summary")
        st.write(
            "This view checks the trained model against known AQI values from the dataset."
        )
        st.caption(
            "Use this tab to compare actual AQI, predicted AQI, and the spatial error pattern for the selected historical date."
        )

        top_rows = (
            predicted_frame[["grid_id", "Predicted AQI", "AQI Category", "lat", "lon"]]
            .sort_values("Predicted AQI", ascending=False)
            .head(10)
        )
        st.dataframe(top_rows, width="stretch", hide_index=True)

    with right_col:
        map_a, map_b, map_c = st.columns(3)
        with map_a:
            st.subheader("Actual AQI")
            st.pydeck_chart(build_map(actual_frame, "Actual AQI", "Actual AQI"), width="stretch")
        with map_b:
            st.subheader("Predicted AQI")
            st.pydeck_chart(build_map(predicted_frame, "Predicted AQI", "Predicted AQI"), width="stretch")
        with map_c:
            st.subheader("Absolute error")
            st.pydeck_chart(build_map(error_frame, "Absolute Error", "Absolute Error"), width="stretch")

with tabs[1]:
    st.subheader("Future-date AQI forecast")
    st.write(
        "This forecast combines the latest Open-Meteo weather and air-quality forecasts with your trained deep learning model."
    )
    st.write(
        "Open-Meteo air-quality forecasts currently provide up to 5 future days, so the app forecasts the next available dates only."
    )

    load_future = st.button("Generate latest future AQI forecast", type="primary")

    if load_future or st.session_state.get("future_forecast_cache_ready"):
        st.session_state["future_forecast_cache_ready"] = True

        try:
            forecast_records, future_summary = generate_future_predictions(
                model_bundle=model,
                history_seed=np.asarray(x_all[-1], dtype=float),
                history_window=history_window,
                grid_df=grid_df,
                feature_ranges=feature_ranges,
                feature_names=feature_names,
                dl_inference_meta=dl_inference_meta,
                latest_actual_aqi=processed_df.sort_values(["date", "grid_id"]).groupby("grid_id").tail(1).sort_values("grid_id")["AQI_cpcb"].to_numpy(dtype=float),
            )
        except Exception as exc:
            st.error(f"Future forecast could not be generated: {exc}")
        else:
            future_dates = [record["date"] for record in forecast_records]
            selected_future_date = st.selectbox(
                "Future forecast date",
                future_dates,
                format_func=format_date,
                key="future_date_selector",
            )
            selected_record = next(
                record for record in forecast_records if record["date"] == selected_future_date
            )
            future_frame = make_result_frame(
                grid_df,
                selected_record["prediction"],
                "Forecast AQI",
            )

            future_metrics = st.columns(4)
            future_metrics[0].metric("Forecast date", format_date(selected_future_date))
            future_metrics[1].metric("Average AQI", f"{np.mean(selected_record['prediction']):.1f}")
            future_metrics[2].metric("Peak AQI", f"{np.max(selected_record['prediction']):.1f}")
            future_metrics[3].metric(
                "Top hotspot grid",
                int(future_frame.sort_values("Forecast AQI", ascending=False).iloc[0]["grid_id"]),
            )

            future_left, future_right = st.columns([1, 1.6], gap="large")
            with future_left:
                future_export = (
                    future_frame[["grid_id", "Forecast AQI", "AQI Category", "lat", "lon"]]
                    .sort_values("Forecast AQI", ascending=False)
                )
                st.dataframe(
                    future_export.head(10),
                    width="stretch",
                    hide_index=True,
                )
                st.download_button(
                    "Download forecast CSV",
                    data=future_export.to_csv(index=False).encode("utf-8"),
                    file_name=f"pune_aqi_forecast_{pd.Timestamp(selected_future_date).strftime('%Y-%m-%d')}.csv",
                    mime="text/csv",
                )
                st.subheader("Forecast summary by date")
                summary_display = future_summary.copy()
                summary_display["date"] = summary_display["date"].dt.strftime("%d %b %Y")
                st.dataframe(summary_display, width="stretch", hide_index=True)

            with future_right:
                st.pydeck_chart(
                    build_map(future_frame, "Forecast AQI", "Forecast AQI"),
                    width="stretch",
                )
    else:
        st.info("Click the button above to fetch the latest future weather and pollution forecasts.")

with tabs[2]:
    st.subheader("Live weather and air-quality near Pune center")

    try:
        current_conditions, daily_weather = fetch_live_conditions()
    except Exception as exc:
        st.error(f"Live conditions could not be fetched: {exc}")
    else:
        live_metrics = st.columns(5)
        live_metrics[0].metric("Temperature", f"{format_metric_value(current_conditions.get('temperature_2m'), 1)} C")
        live_metrics[1].metric("Humidity", f"{format_metric_value(current_conditions.get('relative_humidity_2m'), 0)} %")
        live_metrics[2].metric("Wind speed", f"{format_metric_value(current_conditions.get('wind_speed_10m'), 1)} km/h")
        live_metrics[3].metric("PM2.5", f"{format_metric_value(current_conditions.get('pm2_5'), 1)} ug/m3")
        
        st.caption("Live values are fetched from Open-Meteo and may update independently of the model forecasts.")

        weather_left, weather_right = st.columns([1.2, 1], gap="large")
        with weather_left:
            if daily_weather.empty:
                st.info("No daily weather forecast returned.")
            else:
                display_weather = daily_weather.rename(
                    columns={
                        "time": "date",
                        "temperature_2m_max": "Max Temp (C)",
                        "temperature_2m_min": "Min Temp (C)",
                        "precipitation_sum": "Rain (mm)",
                        "wind_speed_10m_max": "Max Wind (km/h)",
                    }
                )
                display_weather["date"] = display_weather["date"].dt.strftime("%d %b %Y")
                st.dataframe(display_weather, width="stretch", hide_index=True)

        with weather_right:
            if not daily_weather.empty:
                chart_df = daily_weather[["time", "temperature_2m_max", "temperature_2m_min"]].rename(
                    columns={"time": "date"}
                )
                st.line_chart(chart_df, x="date", y=["temperature_2m_max", "temperature_2m_min"], width="stretch")

with tabs[3]:
    trend_col, details_col = st.columns([1.8, 1], gap="large")
    selected_grid = trend_col.selectbox("Choose grid", grid_df["grid_id"].tolist())
    grid_history = processed_df[processed_df["grid_id"] == selected_grid].sort_values("date")

    with trend_col:
        st.subheader(f"Historical AQI trend for grid {selected_grid}")
        chart_df = grid_history[["date", "AQI_cpcb"]].rename(columns={"AQI_cpcb": "AQI"})
        st.line_chart(chart_df, x="date", y="AQI", width="stretch")

    with details_col:
        st.subheader("Grid details")
        location = grid_history[["lat", "lon"]].iloc[0]
        latest_actual = float(grid_history["AQI_cpcb"].iloc[-1])
        st.write(f"Latitude: **{location['lat']:.4f}**")
        st.write(f"Longitude: **{location['lon']:.4f}**")
        st.write(f"Latest recorded AQI: **{latest_actual:.1f}**")
        st.write(f"Category: **{classify_aqi(latest_actual)}**")
        st.write(f"History window used by model: **{history_window} days**")

with tabs[4]:
    insight_left, insight_right = st.columns([1.2, 1], gap="large")

    with insight_left:
        st.subheader("Top hotspots on selected historical date")
        st.dataframe(
            predicted_frame[["grid_id", "Predicted AQI", "AQI Category", "lat", "lon"]]
            .sort_values("Predicted AQI", ascending=False)
            .head(5),
            width="stretch",
            hide_index=True,
        )

        st.subheader("Historical prediction distribution")
        st.bar_chart(pd.DataFrame({"Predicted AQI": historical_prediction}), width="stretch")

    with insight_right:
        st.subheader("Feature importance")
        if feature_importance is None:
            st.info("Feature importance file not found in `outputs/feature_importance.csv`.")
        else:
            st.dataframe(feature_importance.head(10), width="stretch", hide_index=True)
