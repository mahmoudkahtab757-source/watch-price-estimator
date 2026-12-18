# Luxury Watch Price Prediction

Predicting the asking price of pre-owned luxury watches from their specifications (brand, model, reference, age, size, condition, materials, listing text), with an honest estimate of how far off the prediction can be.

- ~260k cleaned listings, 28 brands
- Models: Ridge (baseline), Random Forest, LightGBM (tuned with Optuna)
- Evaluation on a split that keeps the same reference number out of both train and test
- Price ranges calibrated on held-out errors, widening when the user gives less information

## Data

Kaggle "Luxury Watch Listings" (Chrono24 listings), `Watches.csv`: <!-- add link --> 

The file is not included in this repo. Download it and place it next to the notebook.

Columns used: `brand`, `model`, `ref`, `yop` (year of production), `size`, `mvmt` (movement), `casem` (case material), `bracem` (bracelet material), `sex`, `cond` (condition), `name` (listing title), `price`.

These are **asking prices from listings**, not completed sales.

## Pipeline

1. **Cleaning**: dropped duplicates and rows without a price, parsed price / year / size to numbers, kept prices between $100 and $2,000,000 (the most expensive listings were reviewed manually before the cap), set implausible sizes (<20 mm or >60 mm) and ages to missing.
2. **Target**: `log1p(price)`; all metrics below are computed on the original dollar scale after `expm1`.
3. **Features**:
   - age (`2026 - yop`), missing-value flags for age / size / reference
   - rare categories (fewer than 20 to 30 listings) grouped into `Other`
   - one-hot for low-cardinality columns, native categorical handling in LightGBM for `model` and `ref`
   - `ref` cleaned (brand names typed into the reference field set to `Unknown`, brand prefixed to each reference)
   - listing-text features: keyword flags (gold, diamond, limited edition, full set, new/unworn, vintage, titanium, ceramic), description length, missing-title flag
4. **Split**: 80/20, grouped so that **every listing with the same reference number is on one side only** (listings without a reference are grouped by brand + model). A check confirms 0.0% of test references appear in train.
5. **Models**: Ridge (alpha tuned with grouped CV), Random Forest, LightGBM default and LightGBM tuned (30 Optuna trials, 3-fold grouped CV, early stopping).

## Results

Two evaluation settings are reported because they answer different questions.

- **Grouped split**: the test references were never seen in training. Hardest case, closest to "a watch the model has no listing history for".
- **Random split**: the same reference can appear on both sides. Closer to "a watch that is already on the market", but optimistic because identical watches are listed several times.

### Grouped split (~52k test listings)

| Model | R² (log) | R² (price) | MAE ($) | RMSE ($) | MAPE |
|---|---|---|---|---|---|
| Ridge (tuned) | 0.817 | 0.383 | 7,987 | 34,839 | 45.6% |
| Random Forest | 0.861 | 0.543 | 7,229 | 29,976 | 41.7% |
| LightGBM default | 0.875 | 0.582 | 6,797 | 28,683 | 38.9% |
| **LightGBM tuned** | **0.881** | 0.510 | 7,312 | 31,048 | **37.5%** |

### Random split

| Model | R² (log) | R² (price) | MAE ($) | RMSE ($) | MAPE |
|---|---|---|---|---|---|
| Ridge (tuned) | 0.827 | 0.362 | 8,131 | 38,097 | 44.3% |
| Random Forest | 0.914 | 0.698 | 4,907 | 26,199 | 27.2% |
| LightGBM default | 0.911 | 0.638 | 5,226 | 28,690 | 28.4% |
| **LightGBM tuned** | **0.916** | 0.654 | 5,142 | 28,042 | 27.4% |

How to read this:

- Boosted trees beat the linear baseline clearly in both settings.
- Between LightGBM and Random Forest the differences are small (about 0.002 R² in the random split) and come from a single split and a single seed, so they should not be read as a real ranking.
- **LightGBM tuned is the model shipped with the app.** It leads on R² (log) and MAPE in the grouped split. Dollar-scale metrics (MAE, RMSE, R² price) favor the default LightGBM in the grouped split and Random Forest in the random split. Optuna optimized MAE on the log scale, which trades a little dollar accuracy on expensive watches for better relative accuracy.
- Dollar metrics are **not comparable between the two splits**, since each split has a different test set.

## What drives the price (SHAP)

SHAP values come from LightGBM's built-in TreeSHAP (`pred_contrib=True`) on a 5,000-row test sample. They are in log-price units, so an effect of `x` multiplies the price by `exp(x)`.

![Feature importance](feature_importance.png)

- **Model and brand account for about 64% of the total importance.** The two overlap (a model determines its brand), so only their sum is meaningful.
- Size, condition and age follow, at about 6 to 7% each.
- Condition ranges from about ×0.8 (Good) to ×1.15 (New / Unworn). The "Poor" level has only 5 test samples, so its effect is not reliable.
- Age: roughly ×1.10 for 3 to 4 year old watches down to ×0.91 for 26 to 45 year old ones.
- Size: from about ×0.78 below 32 mm to ×1.16 above 44 mm. Size is correlated with sex and with sporty models, so this is the model's association, not a causal effect of case size.
- Listing-text keywords add about 5% of total importance and improved R² (log) by roughly +0.005. Cleaning the `ref` field changed results by less than 0.003.

## Where the model is wrong

![Predicted vs actual](pred_vs_actual.png)

- **Dollar error is concentrated in expensive watches**: listings above $50k are about 8% of the test set but about 60% of the total absolute error.
- **Relative error is similar across price tiers** (median absolute percentage error around 20 to 26%, higher for the cheapest tier at about 33%).
- **Calibration by predicted price is reasonable**: median actual / predicted is about 0.86 (predictions under $2k), 0.95, 0.98 and 1.04 (predictions above $50k). Predictions tend to be slightly too high on cheap watches.
- **The largest misses are rare, very expensive pieces** (Patek Philippe grand complications, Richard Mille, some vintage Rolex and Patek): the model predicts a few hundred thousand dollars for listings above $1M. Some of these listings may themselves be mispriced.
- **Less information means more error.** Median error is roughly 21% when model and reference are both known, about 33% when one is missing, and about 54% when both are missing.

## Price ranges

The app returns a range, not only a point estimate. Ranges are derived from the log-errors on the held-out test set (10th and 90th percentiles), separately for three levels of input completeness. Multiply the prediction by:

| Inputs given | Lower | Upper | Upper ÷ Lower |
|---|---|---|---|
| Model and reference | ×0.62 | ×1.50 | 2.4 |
| Model or reference | ×0.50 | ×2.02 | 4.1 |
| Neither | ×0.31 | ×1.97 | 6.3 |

Coverage was checked with 5-fold grouped cross-validation and came out at about 80% for each level, matching the target.

These ranges were measured on references the model had not seen, which is the hard case. For a watch whose reference is already well represented in the training data, the real error is probably smaller, so the range is likely conservative. This was not measured separately.

## Limitations

- **Asking prices, not sale prices.** Sellers set listing prices freely and negotiate them.
- **No listing date.** Prices are not adjusted for time or market moves. Age is computed against a fixed reference year (2026), and the app must use the same year.
- **Missing information that matters in this market**: box and papers, service history, exact condition, dial and strap variants. This is a large part of the remaining error.
- **One split, one seed.** No confidence intervals on the metrics. Differences of about 0.01 R² between the top models are within what I would expect from noise.
- **The grouped split removes shared reference numbers, not shared model families.** A watch from a model family with other references in training is still "partly known".
- **Intervals were calibrated on the test set** (with cross-validation to check coverage). A separate calibration set would be cleaner.
- **Not financial advice.** Do not use the output to price real transactions without checking market data.

## Repository

```
.
├── watch_price_end_to_end.ipynb  # full pipeline: cleaning, EDA, features, models, error analysis, SHAP
├── app.py                        # Streamlit app
├── build_catalog.py              # builds catalog.json (models per brand) for the app dropdowns
├── catalog.json                  # generated by build_catalog.py
├── watch_model_bundle.joblib     # trained LightGBM + preprocessing metadata for the app
├── interval_q.json               # quantiles used for the price ranges
├── best_params.json              # tuned LightGBM hyperparameters
├── requirements.txt
├── feature_importance.png
└── pred_vs_actual.png
```

## Run it

```bash
pip install pandas numpy scikit-learn lightgbm optuna matplotlib seaborn scipy joblib
```

Put `Watches.csv` next to `watch_price_end_to_end.ipynb` and run the notebook top to bottom. The Optuna cell (30 trials) takes roughly 12 to 15 minutes on a laptop.

`requirements.txt` covers only what the app needs. The notebook additionally needs optuna, matplotlib, seaborn and scipy (listed above). scikit-learn 1.3 or newer is required for `TargetEncoder`. Developed with Python 3.14.

## App

Streamlit app: pick a brand, then optionally a model, reference number, production year, case size, condition, materials and a short listing description. It returns a point estimate and an 80% price range, and the range widens when fewer details are given. The app also warns when the model has little or no history for the chosen model or reference.

```bash
python build_catalog.py        # once, needs watches_clean.csv from the notebook
python -m streamlit run app.py
```

`catalog.json` is committed, so cloning the repo is enough to run the app. Rebuilding it with `build_catalog.py` needs `watches_clean.csv` (saved by the notebook) and the model bundle. If `catalog.json` is missing, the app falls back to a single model list for all brands.

Leaving the description empty is treated as a listing without a title, which is common in the training data and can shift the estimate slightly.
