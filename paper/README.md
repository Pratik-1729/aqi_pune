# IEEE Paper Files

This folder contains a complete IEEE-style LaTeX manuscript for the AQI project.

## Files
- `main.tex` - root paper file
- `references.bib` - bibliography
- `sections/` - section-wise content
- `figures/` - place images here

## Generate analysis figures (mandatory plots for the paper)

From the **repository root** (not inside `paper/`):

```bash
pip install matplotlib
python paper/scripts/generate_paper_figures.py
```

This writes high-resolution PNGs to `paper/figures/`:

| File | Content |
|------|---------|
| `fig_pred_vs_actual.png` | Scatter: predicted vs actual AQI |
| `fig_feature_importance.png` | Bar chart: RF importance by base feature |
| `fig_error_distribution.png` | Histogram: absolute errors |
| `fig_aqi_heatmap.png` | 5×5 spatial AQI heatmap |

The script prefers `outputs/y_test.npy` + `outputs/y_pred_best.npy` (DL). If missing, it uses `y_test_ml.npy` + `y_pred_rf.npy`.

## Add your web-app screenshots (optional)

Place in `paper/figures/` before compile:

- `app_actual_vs_predicted.png`
- `app_feature_importance.png`

LaTeX snippets for the four-panel figure are also in `figures_snippets.tex`.

## Compile (PDF)
From `paper/`:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

or with latexmk:

```bash
latexmk -pdf main.tex
```
