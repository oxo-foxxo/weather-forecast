# Analyst forecast CSV contract

Import command:

```bash
weatherctl benchmark import-csv forecasts.csv
```

The file must be UTF-8 CSV with exactly these columns:

| Column | Contract |
|---|---|
| `location` | configured ID, currently `moscow` |
| `issue_time` | ISO 8601 timestamp with explicit offset |
| `valid_date` | ISO date strictly after the issue date |
| `target` | `temperature_min`, `temperature_mean`, `temperature_max`, `wind_gust_max` or `weather_class` |
| `predicted_value` | finite number, or one weather-class label |
| `probabilities` | empty for regression; JSON object for classification |
| `source_id` | non-empty analyst/team/source identifier |
| `model_version` | optional desk/model/version label |

Classification probabilities must contain exactly `clear`, `cloudy`, `fog`, `rain`, `snow` and
`thunderstorm`; every value must be within `[0,1]` and the vector must sum to one within `1e-6`.
Wind gust cannot be negative. Naive timestamps, unknown targets, extra/missing columns, duplicate
issued targets and mixed locations are rejected.

Example:

```csv
location,issue_time,valid_date,target,predicted_value,probabilities,source_id,model_version
moscow,2026-07-29T18:30:00+03:00,2026-07-30,temperature_mean,21.5,,desk-a,v2
moscow,2026-07-29T18:30:00+03:00,2026-07-30,weather_class,clear,"{""clear"":0.7,""cloudy"":0.1,""fog"":0.05,""rain"":0.05,""snow"":0.05,""thunderstorm"":0.05}",desk-a,v2
```

Imports are idempotent. An existing forecast with the same location, provider/model, issue time,
valid date and target is never overwritten. The original file URI is retained as provenance.
