# Data directory

Everything under `data/` is **derived** from the 2025 FME flight-operation feed plus public airport
reference tables. The raw feed itself is not redistributed (see the last section).

```
data/
├── inputs/                  input layer edge lists and reference tables
│   ├── real/                canonical three-layer edge lists used in the paper
│   ├── *.xlsx, *.csv, *.dat reference tables (throughput, MCT, seat bands, ICAO codes, coordinates)
│   └── edges_*.csv          OUTPUT of the legacy synthetic builder (build_network.py) — not the paper network
├── codebook/                field definitions and data requirements (md + docx)
├── results_real/            ranking, robustness, sensitivity, event validation
├── results_sir_uniform/     SIR spreading benchmark over 10 infection probabilities
├── results_sir_sec542/      differential-seed spreading campaign (seed-locked)
└── results_fig3_fig9/       distinguishability and top-K diagnostic tables
```

---

## `inputs/real/` — canonical network (used by every result in this repository)

Loaded by `methods_real.load_real_data()`. All files UTF-8 with BOM, comma separated.

| File | Rows | Content |
| --- | --- | --- |
| `airports.csv` | 551 | node id (ICAO), name, lat/lon, `is_china` flag, layer memberships, throughput attributes |
| `edges_dom.csv` | 8 014 | domestic passenger layer: `src, dst, freq, time_h, seats_sum, flow, fare, distance_km` |
| `edges_int.csv` | 2 541 | international passenger layer, same schema |
| `edges_cargo.csv` | 1 653 | cargo layer, same schema; `flow` is annual cargo tonnage, `seats_sum` its capacity proxy |

Layer sizes after projection: 267 / 303 / 251 nodes, 4 118 / 1 304 / 1 034 undirected edges. The
co-location coupled supra-graph has 821 replicas and 6 789 edges (Table 1 of the manuscript).

## `inputs/` — reference tables

| File | Used by | Content |
| --- | --- | --- |
| `全国机场四字码.csv` | `build_network_real.py` | airport name → ICAO code (GBK) |
| `2025年全国机场吞吐量.xlsx` | `build_network_real.py` | annual passenger / cargo throughput |
| `2025年全国主要机场国内、国际航线吞吐量.xlsx` | `build_network_real.py` | split by domestic / international |
| `中转衔接时间标准.xlsx` | `build_network_real.py` | MCT / MACT standards behind the coupling weight |
| `机型及参考座位数.xlsx` | `build_network_real.py` | aircraft type → seat band midpoint |
| `ACI_2025全球机场吞吐量数据.md` | `build_network_real.py` | public ACI throughput for overseas hubs |
| `airports_of.dat` | `build_network_real.py` | OpenFlights coordinates (ICAO → lat/lon) |
| `edges_*.csv`, `airports.csv` (top level) | `build_network.py` | **output** of the legacy synthetic builder — smaller and unrelated to the paper network; kept only so that script still runs |

## `results_real/` — evaluation of the 267 Chinese airports

| File | Content |
| --- | --- |
| `rankings_real.csv` | ranks of the proposed method and 8 single-indicator baselines, one row per airport |
| `scores_real.csv` | raw indicator scores before ranking |
| `rankings_real_unified.csv`, `scores_real_unified.csv` | unified 11-method set (proposed + 10 baselines) |
| `removal_auc_real.csv`, `removal_curves.csv` | top-35 % sequential removal: AUC and decay curves |
| `sensitivity_real.csv`, `sensitivity_loadfactor.csv`, `sensitivity_seatband.csv` | hyper-parameter and estimate-parameter sensitivity |
| `param_sensitivity*.csv/json` | spreading-model parameter sensitivity |
| `event_removal.csv`, `event_details.json`, `event_hit_rate.csv` | three real 2025 cancellation events |
| `kendall_real.npy`, `kendall_main.npy` | Kendall τ matrices |
| `layer_stats_real.csv`, `tbl1_network_stats.csv` | Table 1 topology statistics |
| `meta_real.json` | network metadata: node/edge counts, spectral radius, calibration outcome |

## `results_sir_uniform/` — spreading benchmark

`sigma_by_beta.csv` holds the final infected fraction σ of every airport at each infection probability
(`b0.01` … `b0.1` plus sub-threshold points). `kendall_by_beta.csv` / `tau_summary.csv` hold the resulting
Kendall τ against σ; `ablation_sir.csv` feeds Figure 12. `analysis_uniform.md` is the generated summary
(rank table, top-10 coverage, permutation-test p-values).

## `results_sir_sec542/` — differential-seed campaign

`curves_*.csv`, `band_*.csv`, `summary_*.csv` are the mean/CI curves behind Figure 8. `SEED_LOCK.json`
records the seed sequence and the MD5 of every produced table, so
`code/reproduce_round860.py` can verify a re-run byte-for-byte.

## `results_fig3_fig9/` — diagnostics

`rankfreq_by_scope.csv` (rank–frequency distributions), `finegrained_metrics.csv` (distinct ranks, maximum
tie size), `topk_infected_by_K.csv`, `topk_slope_metrics.csv` (top-K average infection size and slopes).

---

## Not distributed: raw flight records

The paper's network is built from twelve monthly CSV exports of the monitoring-centre FME feed
(75 columns, ~5.9 million valid rows, ~815 MB, mixed UTF-8/GBK encoding with embedded delimiters).
The feed is licensed to the authors and cannot be redistributed.

To rebuild the network from raw data, place the merged file at `data/inputs/raw/fme2025_merged_2.csv`
(or set `FME_CSV` to its path) and run `python code/build_network_real.py`. No result reported in this
repository depends on that step — `inputs/real/` already contains its output.

Column semantics, encoding handling and cleaning rules: [`codebook/data_description.md`](codebook/data_description.md)
and [`codebook/data_requirements_v2.md`](codebook/data_requirements_v2.md).
