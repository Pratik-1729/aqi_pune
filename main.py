from __future__ import annotations

import json
from pathlib import Path

from src.data_collection import fetch_pune_data
from src.feature_engineering import create_features
from src.preproccessing import preprocess_data
from src.train_dl_1 import run_dl_pipeline
from src.train_ml import train_ml_models


RUN_DATA_COLLECTION = False
RUN_PREPROCESSING = True
RUN_FEATURE_ENGINEERING = True
RUN_ML = True
RUN_DL = True

RAW_PATH = "data/raw/pune.csv"
PROCESSED_PATH = "data/processed/pune_clean.csv"


def select_serving_model(model_dir: Path, output_dir: Path) -> None:
    candidates = []

    ml_metrics_path = output_dir / "ml_metrics.json"
    if ml_metrics_path.exists():
        ml_metrics = json.loads(ml_metrics_path.read_text(encoding="utf-8"))
        for model_name, path_name in [
            ("random_forest", "rf.pkl"),
            ("linear_regression", "lr.pkl"),
        ]:
            candidates.append(
                {
                    "framework": "sklearn",
                    "name": model_name,
                    "rmse": ml_metrics[model_name]["rmse"],
                    "path": str(model_dir / path_name),
                }
            )

    dl_metrics_path = output_dir / "dl_metrics.json"
    if dl_metrics_path.exists():
        dl_metrics = json.loads(dl_metrics_path.read_text(encoding="utf-8"))
        best_dl_name = dl_metrics["best_model"]
        best_dl_rmse = next(
            item["rmse"] for item in dl_metrics["models"] if item["name"] == best_dl_name
        )
        candidates.append(
            {
                "framework": "keras",
                "name": best_dl_name,
                "rmse": best_dl_rmse,
                "path": str(model_dir / "best_model.keras"),
            }
        )

    if not candidates:
        print("No trained models found to select for serving.")
        return

    best_candidate = min(candidates, key=lambda item: item["rmse"])
    serving_path = model_dir / "serving_model.json"
    serving_path.write_text(json.dumps(best_candidate, indent=2), encoding="utf-8")
    print(
        "Serving model selected:",
        best_candidate["name"],
        f"({best_candidate['framework']}, RMSE={best_candidate['rmse']:.4f})",
    )


def run_pipeline():
    if RUN_DATA_COLLECTION:
        print("\nSTEP 1: DATA COLLECTION")
        fetch_pune_data(output_path=RAW_PATH)
    else:
        print("\nSkipping data collection")
        if not Path(RAW_PATH).exists():
            raise FileNotFoundError(f"Raw data not found at {RAW_PATH}")

    if RUN_PREPROCESSING:
        print("\nSTEP 2: PREPROCESSING")
        df = preprocess_data(RAW_PATH, PROCESSED_PATH)
    else:
        print("\nSkipping preprocessing")
        if not Path(PROCESSED_PATH).exists():
            raise FileNotFoundError(f"Processed data not found at {PROCESSED_PATH}")
        df = None

    if RUN_FEATURE_ENGINEERING:
        print("\nSTEP 3: FEATURE ENGINEERING")
        x_data, y_data = create_features(PROCESSED_PATH)
    else:
        print("\nSkipping feature engineering")
        x_data, y_data = None, None

    if RUN_ML:
        print("\nSTEP 4: ML MODEL TRAINING")
        train_ml_models()
    else:
        print("\nSkipping ML training")

    if RUN_DL:
        print("\nSTEP 5: DL MODEL TRAINING")
        run_dl_pipeline()
    else:
        print("\nSkipping DL training")

    select_serving_model(Path("models"), Path("outputs"))
    return df, x_data, y_data


if __name__ == "__main__":
    run_pipeline()
