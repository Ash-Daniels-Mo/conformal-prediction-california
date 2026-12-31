# Conformal prediction for California house values

## 1. Question
Do 90% prediction intervals really cover 90% of cases, overall and within subgroups?

## 2. Key finding
Overall coverage is on target for every method (0.901 mean over 20 splits, spread ±0.007), but plain split conformal is **not** 90% inside subgroups: on the top income quintile it covers ~85% (mean over 20 splits) and on the bottom quintile ~93%, because it uses one width everywhere. CQR (adaptive width) and Mondrian-by-income both bring the top quintile to ~0.89-0.90. No method is close to 90% on capped rows (~0.70). See [the notebook](notebooks/analysis.ipynb).

## 3. Data
`sklearn.datasets.fetch_california_housing`: 20,640 block groups, 8 features, target in $100k. 965 rows (4.7%) sit at the 5.00001 cap. Split 60/20/20 (12,384 / 4,128 / 4,128).

## 4. Method
Gradient boosting (`HistGradientBoostingRegressor`) and Ridge baselines; split conformal (|y-ŷ| scores), CQR (0.05/0.95 boosted quantiles), and Mondrian versions of both with a separate quantile per income quintile. q = k-th smallest score, k = ⌈(n+1)(1-α)⌉, α = 0.1. Income quintile and latitude-band edges are computed on the training set only.

## 5. Results
Baselines (test): Ridge RMSE 0.745 / MAE 0.534; gradient boosting RMSE 0.466 / MAE 0.313.

Coverage over 20 random splits (mean ± sd across splits; test n = 4,128 each). Finite-sample bound for n_cal = 4,128: 0.9 ≤ E[coverage] ≤ 0.9002.

| Method | Coverage | Mean width ($100k) | Income Q1 coverage |
|---|---|---|---|
| Split conformal | 0.901 ± 0.007 | 1.42 ± 0.04 | 0.932 ± 0.010 |
| CQR | 0.901 ± 0.007 | 1.50 ± 0.02 | 0.910 ± 0.014 |
| Mondrian split (income) | 0.902 ± 0.006 | 1.40 ± 0.03 | 0.903 ± 0.016 |
| Mondrian CQR (income) | 0.901 ± 0.007 | 1.50 ± 0.02 | 0.902 ± 0.011 |

Top income quintile coverage (20 splits): split conformal 0.851 ± 0.015, CQR 0.900 ± 0.012, Mondrian split 0.896 ± 0.017, Mondrian CQR 0.895 ± 0.017. The single-split subgroup table, the main plot, width-vs-income plot and the Beta(k, n+1-k) overlay are in the notebook.

### Stretch: hold out a whole geographic block
Test set = one cell of a 3 x 3 latitude/longitude grid; train and calibration = random 75/25 of everything else (7 cells with at least 300 rows). Coverage collapses: mean 0.77 for split conformal and 0.72 for CQR over the held-out blocks (target 0.90), worst block 0.57 and 0.54, best 0.89 and 0.88. A random split hides this because neighbouring block groups leak across it. Per-block table and plot are in the notebook (section 8). One seed, no repeats; cells are unequal in size.

## 6. Limitations
- Random splits: neighbouring block groups are correlated, so coverage for a new region would likely be lower (see the geographic hold-out below).
- The target is capped at 5.0, so intervals near the top describe the recorded value, not the market value; capped rows get ~70% coverage.
- Subgroup numbers from one split carry ±1-2 points of sampling noise; use the 20-split results.
- Mondrian fixes only the groups it conditions on (income), not latitude or capped rows.

## 7. How to run
```
python -m venv .venv && .venv/Scripts/activate   # or source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```
Data downloads on first run to `data/`.

## 8. Reproducibility
Seed 42 (repeat splits use seeds 42-61). Exact package versions in `requirements.txt` (Python 3.13).
