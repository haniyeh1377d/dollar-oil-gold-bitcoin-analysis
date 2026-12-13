# Dollar Index, Oil, Gold and Bitcoin: Scaled vs Unscaled Analysis

Exploratory analysis of four assets, run twice: once **without scaling** and once **with scaling** (Min-Max and Z-score).

## Datasets (Kaggle)
| Asset | File to use | Frequency | Range |
|---|---|---|---|
| US Dollar Index (DXY) | `US Dollar Index Historical Data.csv` | Daily | 2001 to 2022 |
| Crude oil | `crude-oil-price.csv` | Monthly | 1983 to 2026 |
| Gold | `monthly_csv.csv` (the `annual_csv.csv` in the same ZIP is **not** used) | Monthly | 1950 to Jul 2020 |
| Bitcoin | `data.csv` (~3.77 million rows, ~350 MB) | 1-minute | 2015 to 2023 |

Raw data is not included because of its size. Put the four files in a `data/` folder next to the notebook.

## What the analysis does
1. **Cleaning:** parse dates, sort, check missing values and duplicates, resample Bitcoin from 1-minute to daily (forward-fill 31 empty days), convert everything to monthly.
2. **Alignment:** keep the common window, Oct 2015 to Jul 2020 (58 months).
3. **Unscaled analysis:** descriptive stats, price charts (separate axes and log scale), distributions, correlation of prices and of returns, pair plot, 12-month rolling correlation, volatility, lead-lag check, PCA.
4. **Scaled analysis:** Min-Max and Z-score charts, boxplots, correlation, PCA (with loadings and a time-coloured scatter).
5. **Extended window** without gold (2015 to 2022).
6. **Comparison** of both approaches and conclusions.

## How to run

**Option A (recommended): Jupyter Notebook**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook
```
Open `analysis_notebook.ipynb`, then *Kernel > Restart & Run All*. Markdown, code, tables and charts are in one file, and the notebook is already executed once so outputs are visible before running. The first run takes a few minutes because the 1-minute Bitcoin file is converted to daily and cached as `btc_daily.csv`. If you replace `data.csv`, delete `btc_daily.csv` so the cache is rebuilt.

**Option B: Python script**
```bash
python analysis.py
```
Edit the CONFIG paths at the top of the file if your data is elsewhere.

## Output
- **Notebook:** tables and charts appear directly below each cell. Nothing is saved to disk except `btc_daily.csv`.
- **Script:** files are written to `out/`:
  - `u1` to `u7`: unscaled charts
  - `s1` to `s5`: scaled charts
  - `x1_ext.png`: extended window without gold
  - `merged_monthly.csv`, `unscaled_stats.csv`, `risk.csv`, `pca_loadings.csv`, `log.txt`
- **Ready-made copies** of these charts and tables are in `charts/`, and a written summary is in `report_en.html`.

## Key findings
- Gold-Bitcoin price correlation is 0.58, but on monthly returns it is -0.11 (largely spurious).
- Dollar and gold returns are negatively correlated (-0.43).
- Bitcoin monthly volatility (22.5%) is about 17x the dollar's (1.4%).
- Scaling does not change Pearson correlation but completely changes PCA (unscaled PC1 = 99.9% variance, dominated by Bitcoin and gold).

## Limitations
Small sample (58 months), monthly resolution, window capped by the gold data (Jul 2020), correlation is not causation.
