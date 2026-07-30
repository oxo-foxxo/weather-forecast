# Point-in-time feature contract

Feature contract version `1` produces one vector for an issue cutoff and the next Moscow calendar
day. Targets are separate objects and never appear as feature columns.

## Inputs and cutoff

Only normalized observations with `observed_at <= cutoff_time` are eligible. The latest eligible
hour is the feature timestamp. A snapshot fails when history is stale, duplicated, non-hourly,
contains mixed source versions or does not cover every configured lag and rolling window.

Adding rows after a historical cutoff does not change the historical vector or its fingerprint.

## Feature groups

- valid-date day of week, month, day of year and season;
- sine/cosine day-of-year encoding;
- deterministic daylight duration for Moscow latitude;
- latest values and 1, 3, 6, 12, 24, 48, 72, 168, 336 and 672-hour lags;
- mean, median, standard deviation, minimum, maximum, slope and latest-minus-mean over 6, 12, 24,
  72, 168, 336 and 720 hours;
- precipitation and snowfall sums, non-zero counts and hours since the most recent non-zero value;
- sine/cosine latest wind direction;
- previous weather class, class proportions, transitions and current-class duration;
- rain, snow and fog hours plus day/night ratios.

Demo and test profiles use reduced windows while retaining the same contracts.

## Snapshot identity

The SHA-256 fingerprint contains the feature contract, cutoff, feature timestamp, valid date and
sorted feature values. Snapshots are stored as immutable Zstandard-compressed Parquet:

```text
weather-features/
  feature_contract=v1/
  cutoff_date=<local issue date>/
  dataset_fingerprint=<sha256>/
  dataset.parquet
```
