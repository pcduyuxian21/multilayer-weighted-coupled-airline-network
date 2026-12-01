# Raw flight records (not distributed)

Place the merged 2025 FME export here as:

```
data/inputs/raw/fme2025_merged_2.csv
```

or point the environment variable `FME_CSV` at it from anywhere:

```bash
export FME_CSV=/path/to/fme2025_merged_2.csv      # Windows: set FME_CSV=D:\path\to\file.csv
python code/build_network_real.py
```

## What the file is

Twelve monthly CSV exports of the monitoring-centre FME feed, concatenated: 75 columns, ~5.9 million
valid flight records, ~815 MB. Mixed UTF-8 / GBK encoding with embedded commas and line breaks in some
rows, so `build_network_real.py` reads it as `latin-1` and falls back to UTF-8 → GBK per cell.

Only eight columns are consumed:

| Column (source header) | Used as |
| --- | --- |
| `passenger or cargo` | layer flag (1 = passenger, 2 = cargo) |
| `scheduled departure time`, `scheduled arrival time` | schedule reconstruction |
| `actual departure airport`, `actual arrival airport` | OD pair (ICAO) |
| `actual departure time`, `actual arrival time` | block time |
| `actual aircraft type` | seat-band lookup |

## Why it is not in this repository

The feed is licensed to the authors by the air-traffic monitoring centre and cannot be redistributed.
Its derived product — the three-layer edge lists — is committed under `data/inputs/real/`, so every
result in this repository is reproducible without the raw file.
