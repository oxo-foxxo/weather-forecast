# Model card

## Intended use

The three models issue an experimental forecast for the next complete Moscow calendar day. They
support model evaluation and local operational testing. They must not be used for safety-critical
decisions or represented as an official meteorological forecast.

## Targets and horizon

| Registered model | Target | Horizon |
|---|---|---|
| `moscow-weather-temperature` | daily minimum, mean and maximum °C | issue D at 18:30 Moscow for D+1 |
| `moscow-weather-wind-gust` | daily maximum gust m/s | issue D at 18:30 Moscow for D+1 |
| `moscow-weather-condition` | six-class condition probability | issue D at 18:30 Moscow for D+1 |

The issue cutoff is timezone-aware. No observation later than the cutoff may affect the feature
snapshot.

## Source data and reference actuals

Hourly Open-Meteo historical data supplies features and targets. “Reference actual” means the
persisted historical value used for verification; it may be reanalysis or model-derived and is not
guaranteed to be a direct station measurement. Raw responses and normalized Parquet partitions are
versioned and immutable.

The full history profile begins on `2018-01-01` and ends at the latest complete Moscow local day.
The actual range used by a run is recorded in bootstrap, MLflow and evaluation metadata.

## Evaluation

Expanding-window folds cover only the pre-holdout interval. The final 365 complete days form the
default untouched holdout. Operational replay retrains weekly and predicts each day using only
earlier targets. Fast replay uses the latest 30 holdout days; full replay uses all holdout days.

Temperature reports per-output MAE, RMSE, median absolute error and bias plus the weighted
`0.25/0.50/0.25` score. Wind reports MAE, RMSE, bias and upper-quantile MAE. Condition reports
accuracy, balanced accuracy, macro precision/recall/F1, log loss, per-class metrics and confusion
matrix. Benchmark skill is reported only over the common available range with sample size.

## Selection and serving artifact

Linear, histogram gradient boosting and CatBoost families are eligible in the base profile.
Optuna tunes candidates inside temporal folds. The selected family and parameters are frozen, then
refit on all eligible data. Consequently, the selection estimator and registered serving artifact
are intentionally different runs linked by MLflow metadata.

The card is completed per run with selected family, training/evaluation ranges, dataset
fingerprints, git revision, feature contract and package environment. Champion assignment requires
baseline, data quality, season, probability, signature and deterministic inference gates.

## Scheduled lifecycle

- `weather_daily_forecast` creates one idempotent, complete D+1 forecast.
- `weather_daily_verification` builds reference actuals and evaluates issued predictions.
- `weather_weekly_training` registers a challenger, runs paired comparison and promotes or retains.

Automatic rollback needs repeated degradation and a loadable `previous_champion`. Known limitations
include source-data semantics, one configured location, uncalibrated prediction intervals and rare
weather-class scarcity.
