# Weather data contract

## Source and terminology

Open-Meteo historical values are treated as **reference actuals**. They may be reanalysis or
operational model-derived values rather than direct station observations.

The default `best_match` historical source can combine datasets with different methodology and
spatial resolution. The configured source version, raw response, provider units and dataset
fingerprint are retained for every chunk. For a methodology-stable experiment, configure a specific
Open-Meteo model and accept its publication delay and variable coverage.

## Hourly variables

Contract version `1` requires:

- `temperature_2m`, `apparent_temperature`, `dew_point_2m` in °C;
- `relative_humidity_2m`, `cloud_cover` in percent;
- `precipitation`, `rain` in mm;
- `snowfall` from provider cm converted to geometric mm;
- `pressure_msl`, `surface_pressure` in hPa;
- `wind_speed_10m`, `wind_gusts_10m` in m/s;
- `wind_direction_10m` in degrees;
- `visibility` in metres when supplied by the provider; Open-Meteo Archive currently returns it
  as unavailable, so it is persisted as null, reported by a warning-level quality check and
  excluded from model features;
- `shortwave_radiation` in W/m²;
- `weather_code` from the supported WMO mapping;
- `is_day` as `0` or `1`.

Requests force `timezone=GMT`, `temperature_unit=celsius`, `wind_speed_unit=ms` and
`precipitation_unit=mm`. Provider timestamps without an explicit offset are interpreted as UTC only
because the response must also declare GMT/UTC and `utc_offset_seconds=0`.

## Critical validation

A chunk is rejected and its raw response remains quarantinable when:

- JSON or schema is malformed;
- a required field or value is missing;
- units do not match the request contract;
- timestamps are duplicated, unordered, non-hourly or incomplete;
- an unsupported WMO code appears;
- a physical range is violated;
- `is_day` is not binary.

An hourly temperature change above 15 °C is recorded as a warning and is not silently repaired.

## Storage and idempotency

Raw JSON is written before parsing under:

```text
weather-raw/provider=open_meteo/dataset=<dataset>/ingestion_date=<date>/
  request_id=<fingerprint>/response.json
```

Conditional object creation prevents overwriting. Reusing a key with different bytes raises an
immutable-object collision.

Validated hourly rows are upserted by
`location_id + observed_at + provider + contract_version`. Curated Parquet is partitioned by year
and month and uses Zstandard compression.

## Daily targets

One target row requires all 24 hours of a complete Moscow local calendar day.

- temperature minimum, mean and maximum use `temperature_2m`;
- maximum wind gust uses `wind_gusts_10m`;
- hourly WMO codes are mapped to the six supported weather classes;
- the dominant class has the greatest hourly duration;
- equal durations use `thunderstorm > snow > rain > fog > cloudy > clear`.

Unknown codes and incomplete days fail the contract.
