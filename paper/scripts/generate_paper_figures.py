"""
Generate publication-quality figures for the IEEE paper from project artifacts.

Run from repo root:
    python paper/scripts/generate_paper_figures.py

Outputs (300 DPI PNG) to paper/figures/:
    fig_pred_vs_actual.png   — scatter: predicted vs actual (all test points)
    fig_feature_importance.png — aggregated RF feature importance by base feature
    fig_error_distribution.png — histogram of absolute errors
    fig_aqi_heatmap.png      — spatial AQI heatmap (5x5 grid, one representative test day)

Requires: numpy, pandas, matplotlib (and optionally seaborn for KDE line).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Install matplotlib: pip install matplotlib") from exc

# Repo root = parent of paper/
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "paper" / "figures"
DATA_PROC = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"


def _load_pred_actual() -> tuple[np.ndarray, np.ndarray, str]:
    """Prefer DL test tensors; fall back to RF ML outputs."""
    y_true_dl = OUTPUTS / "y_test.npy"
    y_pred_dl = OUTPUTS / "y_pred_best.npy"
    if y_true_dl.exists() and y_pred_dl.exists():
        return (
            np.load(y_true_dl).astype(float).ravel(),
            np.load(y_pred_dl).astype(float).ravel(),
            "best DL model (chronological test)",
        )
    y_true_ml = OUTPUTS / "y_test_ml.npy"
    y_pred_rf = OUTPUTS / "y_pred_rf.npy"
    if y_true_ml.exists() and y_pred_rf.exists():
        return (
            np.load(y_true_ml).astype(float).ravel(),
            np.load(y_pred_rf).astype(float).ravel(),
            "Random Forest (chronological test)",
        )
    raise FileNotFoundError(
        "No prediction arrays found. Run main.py (or DL + ML training) so that "
        "outputs/y_test.npy + y_pred_best.npy exist, or outputs/y_test_ml.npy + y_pred_rf.npy."
    )


def fig_pred_vs_actual(y_true: np.ndarray, y_pred: np.ndarray, subtitle: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 5), dpi=150)
    lim = max(float(np.nanmax(y_true)), float(np.nanmax(y_pred)), 1.0)
    ax.scatter(y_true, y_pred, alpha=0.35, s=8, c="#2563eb", edgecolors="none")
    ax.plot([0, lim], [0, lim], "k--", lw=1.2, label="Perfect prediction")
    ax.set_xlabel("Actual AQI")
    ax.set_ylabel("Predicted AQI")
    ax.set_title("Prediction vs. actual")
    ax.set_xlim(0, lim * 1.02)
    ax.set_ylim(0, lim * 1.02)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", fontsize=8)
    ax.text(
        0.03,
        0.97,
        subtitle,
        transform=ax.transAxes,
        fontsize=7,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_pred_vs_actual.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_feature_importance() -> None:
    path = OUTPUTS / "feature_importance.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run train_ml_models() first.")

    df = pd.read_csv(path)
    # Names like pm2_5_t13_g13 -> base pm2_5
    pattern = re.compile(r"^(.*)_t\d+_g\d+$")

    def base_name(name: str) -> str:
        m = pattern.match(str(name))
        return m.group(1) if m else str(name)

    df["base"] = df["feature"].map(base_name)
    agg = df.groupby("base", as_index=False)["importance"].sum().sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
    colors = plt.cm.Blues(np.linspace(0.35, 0.9, len(agg)))
    ax.barh(agg["base"], agg["importance"], color=colors)
    ax.set_xlabel("Aggregated importance (sum over time × grid)")
    ax.set_title("Feature importance (Random Forest)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_error_distribution(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    err = np.abs(y_true - y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=150)
    ax.hist(err, bins=40, color="#7c3aed", edgecolor="white", alpha=0.85)
    ax.axvline(float(np.median(err)), color="k", ls="--", lw=1.2, label=f"Median = {np.median(err):.2f}")
    ax.axvline(float(np.mean(err)), color="#f59e0b", ls="-", lw=1.2, label=f"Mean = {np.mean(err):.2f}")
    ax.set_xlabel("Absolute error |predicted − actual|")
    ax.set_ylabel("Count")
    ax.set_title("Error distribution (test set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_error_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_aqi_heatmap(y_pred_matrix: np.ndarray, title: str) -> None:
    """y_pred_matrix shape (25,) in grid_id order -> 5x5."""
    if y_pred_matrix.size != 25:
        raise ValueError("Expected 25 grid values for heatmap.")
    grid = y_pred_matrix.reshape(5, 5)
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    im = ax.imshow(grid, cmap="RdYlGn_r", aspect="equal", vmin=0, vmax=max(300.0, float(grid.max())))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("AQI")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xlabel("Grid column (west → east)")
    ax.set_ylabel("Grid row (south → north)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_aqi_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    y_true, y_pred, subtitle = _load_pred_actual()
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]

    print("Writing figures to", OUT_DIR)
    fig_pred_vs_actual(y_true, y_pred, subtitle)
    fig_error_distribution(y_true, y_pred)
    fig_feature_importance()

    # Heatmap: median predicted AQI per grid over test set (if 2D), else last chunk
    y_pred_path = OUTPUTS / "y_pred_best.npy"
    if y_pred_path.exists():
        y_mat = np.load(y_pred_path)
        if y_mat.ndim == 2 and y_mat.shape[1] == 25:
            spatial = np.median(y_mat, axis=0)
            fig_aqi_heatmap(
                spatial,
                "Spatial AQI (median predicted, chronological test)",
            )
        else:
            flat = y_mat.reshape(-1)
            if flat.size >= 25:
                fig_aqi_heatmap(
                    flat[:25],
                    "Spatial AQI (first 25 values, predicted)",
                )
    else:
        y_rf = np.load(OUTPUTS / "y_pred_rf.npy")
        if y_rf.ndim == 2 and y_rf.shape[1] == 25:
            spatial = np.median(y_rf, axis=0)
            fig_aqi_heatmap(
                spatial,
                "Spatial AQI (median predicted RF, chronological test)",
            )

    print("Done:")
    for name in (
        "fig_pred_vs_actual.png",
        "fig_feature_importance.png",
        "fig_error_distribution.png",
        "fig_aqi_heatmap.png",
    ):
        p = OUT_DIR / name
        print(" ", p, "exists" if p.exists() else "MISSING")


if __name__ == "__main__":
    main()
