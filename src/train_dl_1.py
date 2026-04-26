from __future__ import annotations

from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Add,
    Bidirectional,
    Concatenate,
    LSTM,
    BatchNormalization,
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling1D,
    Input,
    LayerNormalization,
    MultiHeadAttention,
    TimeDistributed,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


SEED = 42
AQI_CURRENT_FEATURE = "AQI_current"


def set_global_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def chronological_train_val_test_split(
    x_data: np.ndarray,
    y_data: np.ndarray,
    test_fraction: float = 0.2,
    val_fraction_of_train: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    test_start = int(len(x_data) * (1 - test_fraction))
    if test_start <= 0 or test_start >= len(x_data):
        raise ValueError("Not enough data for train/test split.")

    x_train_full = x_data[:test_start]
    y_train_full = y_data[:test_start]
    x_test = x_data[test_start:]
    y_test = y_data[test_start:]

    val_start = int(len(x_train_full) * (1 - val_fraction_of_train))
    if val_start <= 0 or val_start >= len(x_train_full):
        raise ValueError("Not enough training data for validation split.")

    x_train = x_train_full[:val_start]
    y_train = y_train_full[:val_start]
    x_val = x_train_full[val_start:]
    y_val = y_train_full[val_start:]

    return x_train, x_val, x_test, y_train, y_val, y_test


def load_data(input_dir: str):
    x_data = np.load(Path(input_dir) / "X.npy")
    y_data = np.load(Path(input_dir) / "Y.npy")

    splits = chronological_train_val_test_split(x_data, y_data)
    print("Original shape:", x_data.shape)
    print("Train/Val/Test:", len(splits[0]), len(splits[1]), len(splits[2]))
    return (x_data, y_data, *splits)


def load_feature_names(input_dir: str) -> list[str]:
    feature_names_path = Path(input_dir) / "feature_names.csv"
    if not feature_names_path.exists():
        raise FileNotFoundError(
            f"Feature metadata not found at {feature_names_path}. Re-run feature engineering."
        )

    feature_names = pd.read_csv(feature_names_path)["feature"].tolist()
    if AQI_CURRENT_FEATURE not in feature_names:
        raise ValueError(f"Required feature '{AQI_CURRENT_FEATURE}' not found in feature metadata.")
    return feature_names


def build_advanced_cnn_lstm(
    time_steps: int,
    grid_size: int,
    feature_count: int,
    conv_filters_small: int,
    conv_filters_large: int,
    lstm_units_1: int,
    lstm_units_2: int,
    dense_units: int,
    dropout_rate: float,
    attention_heads: int,
    attention_key_dim: int,
    learning_rate: float,
) -> Model:
    input_layer = Input(shape=(time_steps, grid_size, feature_count))

    cnn_small = TimeDistributed(
        Conv1D(conv_filters_small, 3, activation="relu", padding="same")
    )(input_layer)
    cnn_large = TimeDistributed(
        Conv1D(conv_filters_large, 5, activation="relu", padding="same")
    )(input_layer)
    x_value = Concatenate(axis=-1)([cnn_small, cnn_large])
    x_value = TimeDistributed(BatchNormalization())(x_value)
    x_value = TimeDistributed(Flatten())(x_value)

    x_value = Bidirectional(
        LSTM(lstm_units_1, activation="tanh", recurrent_dropout=0.1, return_sequences=True)
    )(x_value)
    x_value = Dropout(dropout_rate)(x_value)
    x_value = LSTM(
        lstm_units_2,
        activation="tanh",
        recurrent_dropout=0.1,
        return_sequences=True,
    )(x_value)
    x_value = Dropout(dropout_rate)(x_value)

    attention_output = MultiHeadAttention(
        num_heads=attention_heads,
        key_dim=attention_key_dim,
        dropout=dropout_rate,
    )(x_value, x_value)
    x_value = Add()([x_value, attention_output])
    x_value = LayerNormalization()(x_value)
    x_value = GlobalAveragePooling1D()(x_value)

    x_value = Dense(dense_units, activation="relu")(x_value)
    output_layer = Dense(grid_size, activation="linear")(x_value)

    model = Model(input_layer, output_layer)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate, clipnorm=1.0),
        loss="huber",
        metrics=["mae"],
    )
    return model


def normalize_targets(
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    target_mean = float(np.mean(y_train))
    target_std = float(np.std(y_train))
    if target_std < 1e-6:
        target_std = 1.0

    y_train_norm = (y_train - target_mean) / target_std
    y_val_norm = (y_val - target_mean) / target_std
    y_test_norm = (y_test - target_mean) / target_std
    return y_train_norm, y_val_norm, y_test_norm, target_mean, target_std


def normalize_inputs(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    feature_mean = np.mean(x_train, axis=(0, 1, 2), keepdims=True)
    feature_std = np.std(x_train, axis=(0, 1, 2), keepdims=True)
    feature_std = np.where(feature_std < 1e-6, 1.0, feature_std)

    x_train_norm = (x_train - feature_mean) / feature_std
    x_val_norm = (x_val - feature_mean) / feature_std
    x_test_norm = (x_test - feature_mean) / feature_std
    return x_train_norm, x_val_norm, x_test_norm, feature_mean, feature_std


def build_residual_targets(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    aqi_feature_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    baseline_train = x_train[:, -1, :, aqi_feature_index]
    baseline_val = x_val[:, -1, :, aqi_feature_index]
    baseline_test = x_test[:, -1, :, aqi_feature_index]

    y_train_residual = y_train - baseline_train
    y_val_residual = y_val - baseline_val
    y_test_residual = y_test - baseline_test
    return (
        y_train_residual,
        y_val_residual,
        y_test_residual,
        baseline_train,
        baseline_val,
        baseline_test,
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1))))
    mae = float(mean_absolute_error(y_true.reshape(-1), y_pred.reshape(-1)))
    return rmse, mae


def previous_day_baseline(y_data: np.ndarray, test_count: int) -> tuple[np.ndarray, float, float]:
    baseline_pred = y_data[len(y_data) - test_count - 1:len(y_data) - 1]
    baseline_true = y_data[len(y_data) - test_count:]
    rmse, mae = evaluate_predictions(baseline_true, baseline_pred)
    return baseline_pred, rmse, mae


def train_and_evaluate(
    model: Model,
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    baseline_test: np.ndarray,
    target_mean: float,
    target_std: float,
    name: str,
    epochs: int,
    batch_size: int,
    early_stop_patience: int,
    lr_patience: int,
):
    print(f"\nTraining {name}...")

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=early_stop_patience,
        restore_best_weights=True,
    )
    lr_scheduler = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=lr_patience,
        min_lr=1e-5,
    )

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, lr_scheduler],
        verbose=1,
        shuffle=False,
    )

    y_pred_norm = model.predict(x_test, verbose=0)
    y_pred_residual = (y_pred_norm * target_std) + target_mean
    y_test_residual = (y_test * target_std) + target_mean
    y_pred = baseline_test + y_pred_residual
    y_test_actual = baseline_test + y_test_residual
    rmse, mae = evaluate_predictions(y_test_actual, y_pred)

    print(f"{name} RMSE: {rmse:.4f}")
    print(f"{name} MAE: {mae:.4f}")

    return {
        "model": model,
        "name": name,
        "rmse": rmse,
        "mae": mae,
        "predictions": y_pred,
        "y_test_actual": y_test_actual,
        "history": history.history,
    }


def run_dl_pipeline(input_dir: str = "data/processed/"):
    set_global_seed()

    input_dir_path = Path(input_dir)
    model_dir_path = Path("models")
    output_dir_path = Path("outputs")
    model_dir_path.mkdir(parents=True, exist_ok=True)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    feature_names = load_feature_names(input_dir)
    aqi_feature_index = feature_names.index(AQI_CURRENT_FEATURE)

    x_data, y_data, x_train, x_val, x_test, y_train, y_val, y_test = load_data(input_dir)
    (
        y_train_residual,
        y_val_residual,
        y_test_residual,
        _baseline_train,
        _baseline_val,
        baseline_test,
    ) = build_residual_targets(
        x_train,
        x_val,
        x_test,
        y_train,
        y_val,
        y_test,
        aqi_feature_index,
    )
    (
        x_train_norm,
        x_val_norm,
        x_test_norm,
        feature_mean,
        feature_std,
    ) = normalize_inputs(x_train, x_val, x_test)
    y_train_norm, y_val_norm, y_test_norm, target_mean, target_std = normalize_targets(
        y_train_residual,
        y_val_residual,
        y_test_residual,
    )
    time_steps = x_data.shape[1]
    grid_size = x_data.shape[2]
    feature_count = x_data.shape[3]
    model_configs = [
        {
            "name": "CNN-LSTM-ADV-T1",
            "conv_filters_small": 32,
            "conv_filters_large": 32,
            "lstm_units_1": 96,
            "lstm_units_2": 64,
            "dense_units": 96,
            "dropout_rate": 0.30,
            "attention_heads": 2,
            "attention_key_dim": 32,
            "learning_rate": 0.0010,
            "epochs": 80,
            "batch_size": 8,
            "early_stop_patience": 8,
            "lr_patience": 3,
        },
        {
            "name": "CNN-LSTM-ADV-T2",
            "conv_filters_small": 48,
            "conv_filters_large": 48,
            "lstm_units_1": 128,
            "lstm_units_2": 96,
            "dense_units": 128,
            "dropout_rate": 0.35,
            "attention_heads": 4,
            "attention_key_dim": 24,
            "learning_rate": 0.0007,
            "epochs": 100,
            "batch_size": 8,
            "early_stop_patience": 10,
            "lr_patience": 4,
        },
        {
            "name": "CNN-LSTM-ADV-T3",
            "conv_filters_small": 64,
            "conv_filters_large": 64,
            "lstm_units_1": 160,
            "lstm_units_2": 128,
            "dense_units": 160,
            "dropout_rate": 0.40,
            "attention_heads": 4,
            "attention_key_dim": 32,
            "learning_rate": 0.0005,
            "epochs": 120,
            "batch_size": 16,
            "early_stop_patience": 12,
            "lr_patience": 5,
        },
    ]

    results = []
    for config in model_configs:
        tf.keras.backend.clear_session()
        set_global_seed()
        tuned_model = build_advanced_cnn_lstm(
            time_steps=time_steps,
            grid_size=grid_size,
            feature_count=feature_count,
            conv_filters_small=config["conv_filters_small"],
            conv_filters_large=config["conv_filters_large"],
            lstm_units_1=config["lstm_units_1"],
            lstm_units_2=config["lstm_units_2"],
            dense_units=config["dense_units"],
            dropout_rate=config["dropout_rate"],
            attention_heads=config["attention_heads"],
            attention_key_dim=config["attention_key_dim"],
            learning_rate=config["learning_rate"],
        )
        results.append(
            train_and_evaluate(
                tuned_model,
                x_train_norm,
                x_val_norm,
                x_test_norm,
                y_train_norm,
                y_val_norm,
                y_test_norm,
                baseline_test,
                target_mean,
                target_std,
                config["name"],
                epochs=config["epochs"],
                batch_size=config["batch_size"],
                early_stop_patience=config["early_stop_patience"],
                lr_patience=config["lr_patience"],
            )
        )

    comparison_df = pd.DataFrame(
        [
            {"model": item["name"], "rmse": item["rmse"], "mae": item["mae"]}
            for item in results
        ]
    ).sort_values("rmse")
    baseline_pred = baseline_test
    baseline_rmse, baseline_mae = evaluate_predictions(y_test, baseline_pred)
    comparison_df = pd.concat(
        [
            comparison_df,
            pd.DataFrame(
                [{"model": "Previous-day baseline", "rmse": baseline_rmse, "mae": baseline_mae}]
            ),
        ],
        ignore_index=True,
    ).sort_values("rmse")
    comparison_df.to_csv(output_dir_path / "dl_model_comparison.csv", index=False)

    best_result = min(results, key=lambda item: item["rmse"])
    best_model = best_result["model"]
    best_model_name = best_result["name"]

    print("\nBest model selected:", best_model_name)
    print(f"RMSE: {best_result['rmse']:.4f}, MAE: {best_result['mae']:.4f}")

    best_model.save(model_dir_path / "best_model.keras")
    (model_dir_path / "model_type.txt").write_text(best_model_name, encoding="utf-8")

    np.save(output_dir_path / "y_test.npy", best_result["y_test_actual"])
    np.save(output_dir_path / "y_pred_best.npy", best_result["predictions"])
    np.save(output_dir_path / "y_pred_baseline_dl.npy", baseline_pred)

    metrics_payload = {
        "split_strategy": "chronological_train_val_test",
        "seed": SEED,
        "dl_training_target": "next_day_aqi_residual_over_last_observed_aqi",
        "best_model": best_model_name,
        "baseline_previous_day": {"rmse": baseline_rmse, "mae": baseline_mae},
        "models": [
            {
                "name": item["name"],
                "rmse": item["rmse"],
                "mae": item["mae"],
                "best_val_loss": float(min(item["history"]["val_loss"])),
            }
            for item in results
        ],
    }
    (output_dir_path / "dl_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )
    inference_payload = {
        "mode": "residual_aqi",
        "aqi_feature_index": aqi_feature_index,
        "target_mean": target_mean,
        "target_std": target_std,
        "feature_mean": feature_mean.reshape(-1).tolist(),
        "feature_std": feature_std.reshape(-1).tolist(),
        "time_steps": int(time_steps),
        "grid_size": int(grid_size),
        "feature_count": int(feature_count),
    }
    (model_dir_path / "dl_inference_meta.json").write_text(
        json.dumps(inference_payload, indent=2),
        encoding="utf-8",
    )

    sequence_dates_path = input_dir_path / "sequence_target_dates.csv"
    if sequence_dates_path.exists():
        sequence_dates = pd.read_csv(sequence_dates_path, parse_dates=["target_date"])
        test_dates = sequence_dates.iloc[len(x_train) + len(x_val):].reset_index(drop=True)
        test_dates.to_csv(output_dir_path / "dl_test_dates.csv", index=False)

    print("Saved best model, predictions, and training metrics")
    return best_model
