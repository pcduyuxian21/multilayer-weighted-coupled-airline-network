# Experiment index

Twelve experiments back the manuscript. Each row gives the driver, what it consumes, what it writes and
where the result appears. Runtimes are indicative, measured on a 16-core Windows workstation with the
pinned stack in `requirements.txt`.

Run everything from the repository root; every script resolves paths relative to its own location.

---

## E1 — Network construction and topology (Section 3.1, Table 1, Fig. 2)

```bash
python code/build_network_real.py        # only if the raw feed is available (see data/README.md)
python code/compute_tbl1_network_stats.py
```

* **Input** `data/inputs/real/{airports,edges_dom,edges_int,edges_cargo}.csv`
* **Output** `data/results_real/tbl1_network_stats.csv`, `layer_stats_real.csv`
* **Runtime** seconds
* Computes *n*, *m*, ⟨k⟩, k_max, clustering (Watts–Strogatz), degree assortativity (Newman) and degree
  heterogeneity ⟨k²⟩/⟨k⟩² (Hu–Wang) on the undirected unweighted projection of each layer, the aggregate
  network and the supra-graph. Nodes with k < 2 contribute C = 0.
* Reference values: domestic 267 / 4 118 / 30.85 / 170 / 0.7174 / −0.3700 / 2.3188; international
  303 / 1 304 / 8.61 / 117 / 0.0000 / −0.4361 / 3.7706; cargo 251 / 1 034 / 8.24 / 100 / 0.3432 /
  −0.4623 / 4.2557; aggregate 551 / 5 988 / 21.74 / 301 / 0.6810 / −0.4808 / 4.3792; supra-graph
  821 / 6 789 / 16.54 / 172 / 0.3077 / −0.1336 / 3.4855.

## E2 — Indicator scoring and baseline set (Section 3.2, Tables 2–3)

```bash
python code/run_experiments_real.py      # writes the unified score/rank matrices
python code/compute_extra_baselines.py   # adds the baselines introduced in the revised method set
python code/unified_eval.py              # removal-robustness evaluation over the unified set
```

* **Output** `data/results_real/scores_real_unified.csv`, `rankings_real_unified.csv`,
  `removal_auc_real.csv`
* **Runtime** ≈10 min (ranking) + ≈8 min (removal)
* Method set: proposed method + 10 baselines (DC, BC, CC, EC, PR, WKS, EDCC, DCC, PC, FTOPSIS) =
  11 approaches. Presentation order in the figures differs from run order for PC/DCC only.

## E3 — SIR spreading model (Section 3.3)

```bash
python code/run_sir_uniform.py
```

* **Input** supra-graph, 267 Chinese airports as evaluation scope
* **Output** `data/results_sir_uniform/sigma_by_beta.csv`, `curves_*.csv`
* **Runtime** ≈40 min for the ten main infection probabilities plus sub-threshold points
* Uniform infection probability on every directed edge (independent of edge weight); γ load-heterogeneous
  (γ₀ = 0.1, λ = 0.5); T = 25; 40 repetitions per seed group; seeds drawn by flow rank.

## E4 — Ranking results (Section 3.4, Table 4)

```bash
python code/run_experiments_real.py
```

* **Output** `data/results_real/rankings_real.csv`, `scores_real.csv`, `meta_real.json`
* Top-ranked airports and the full ranking of the 267 Chinese airports.

## E5 — Ranking distinguishability (Section 3.5, Figs. 3–4)

```bash
python code/run_fig3_rankfreq.py
python code/redraw_pdf_fig03_rankfreq.py
python code/redraw_pdf_fig04_granularity.py
```

* **Output** `data/results_fig3_fig9/rankfreq_by_scope.csv`, `finegrained_metrics.csv`
* The proposed method assigns **267 distinct ranks to 267 airports**; baselines with heavy ties are shown
  in the tie-zoom panel.

## E6 — Ranking accuracy against spreading (Section 3.6, Table 5, Figs. 5–7)

```bash
python code/run_sir_uniform.py
python code/plot_kendall_heatmap.py
python code/redraw_pdf_fig05_kendall.py
python code/redraw_pdf_fig06_07_tau.py
```

* **Output** `sigma_by_beta.csv`, `kendall_real.npy`, `kendall_by_beta.csv`
* Headline: mean Kendall τ = **0.5690**, mean rank **1.1** across the ten infection probabilities; first
  place in nine of the ten groups. The best five methods are not statistically separable in the head of
  the ranking — see the manuscript for the caveat.
* `perm_test_ours_vs_ftopsis.py` reproduces the permutation test quoted in the text.

## E7 — Differential-seed spreading (Section 3.7, Fig. 8)

```bash
SIR_LOCK=1 python code/run_sir_diffseeds_rand.py     # replays the locked seed sequence
python code/redraw_pdf_fig08_diffseeds.py
```

* **Input** `data/results_sir_sec542/SEED_LOCK.json`
* **Output** `curves_diffseeds_*.csv`, `band_diffseeds_*.csv`, `summary_diffseeds_*.csv`
* **Runtime** ≈30 min
* Single random realisation per baseline, β = 0.01, T = 200. Without `SIR_LOCK` the seeds come from OS
  entropy and the curves will not match the archived run — this is expected.

## E8 — Top-K average infection size (Section 3.8, Fig. 9)

```bash
python code/run_fig9_topk.py
python code/redraw_pdf_fig09_topk.py
```

* **Output** `data/results_fig3_fig9/topk_infected_by_K.csv`, `topk_slope_metrics.csv`
* `topk_spreading_models.py` provides the SI / SIR / IC implementations used by this experiment.

## E9 — Node-removal robustness (Section 3.9, Table 6, Fig. 10)

```bash
python code/unified_eval.py
python code/replot_removal_unified.py
python code/redraw_pdf_fig10_removal.py
```

* **Output** `data/results_real/removal_auc_real.csv`, `removal_curves.csv`
* Sequential removal of the top 35 % of airports in each ranking; area under the LCC and efficiency decay
  curves is the comparison metric (lower AUC = faster degradation = better identification of critical nodes).

## E10 — Ablation study (Section 4.1, Fig. 11)

```bash
python code/recompute_sir_benchmark.py
python code/redraw_pdf_fig11_ablation.py
```

* **Output** `data/results_sir_uniform/ablation_sir.csv`
* Four configurations: topology only, topology + function, topology + function + dynamics, and the full
  method under CRITIC versus equal weighting.

## E11 — Sensitivity analysis (Section 4.2, Figs. 12–13)

```bash
python code/run_sensitivity_real.py      # η, ε, w₃ perturbation, λ_c
python code/param_sensitivity.py         # spreading-model parameters
python code/redraw_pdf_fig12_sensitivity.py
python code/redraw_pdf_fig13_loadfactor.py
```

* **Output** `sensitivity_real.csv`, `sensitivity_loadfactor.csv`, `sensitivity_seatband.csv`,
  `param_sensitivity*.csv`
* **Runtime** ≈40 min
* The manuscript reports the minimum τ over each sweep rather than an average, so the individual
  perturbation points in the CSVs are the quantities to check.

## E12 — Real cancellation events (Section 4.3, Figs. 14–15)

```bash
python code/run_experiments_real.py      # event module runs as part of the pipeline
python code/redraw_pdf_fig14_15_event.py
```

* **Input** three 2025 events: Shenzhen ZGSZ (typhoon), Haikou ZJHK (typhoon), and a five-airport
  simultaneous closure in Zhejiang
* **Output** `data/results_real/event_removal.csv`, `event_details.json`, `event_hit_rate.csv`
* Reports the removed replicas, the aggregated LCC and efficiency ratios, the number of failed and
  affected physical airports, cascade rounds and the cross-layer failure ratio
  χ = (n_fail − n_rem) / n_fail.
* Headline: all three events rank inside the top 80 of the proposed ranking (ZGSZ 4th, ZJHK 13th,
  the five Zhejiang airports within the top 80).

---

## Utility scripts that are not experiments

`md2docx.py`, `md2docx_v2.py`, `mathutil.py`, `build_math_phrases.py`, `docx_stats.py` build the Word
version of the manuscript and play no part in the results. They need `python-docx` and the manuscript
sources, which are not part of this repository.

`analyze_rownorm.py`, `plot_rownorm_figures.py`, `run_spreading_rownorm.py`, `run_topk_rownorm.py`,
`analyze_edge_prob_dist.py`, `make_sec542_readme.py`, `regen_archive_reports_11m.py` belong to an earlier
normalisation study kept for traceability; they read from `_历史归档/`, which is not distributed, and will
not run as shipped.

`reproduce_round860.py` replays the locked differential-seed round and self-checks the produced tables
against `data/results_sir_sec542/SEED_LOCK.json`; it is the verification entry point for E7.

`search_parameters*.py`, `test_weights*.py`, `search_optimal_params.py` are the hyper-parameter searches
that produced the calibration reported in the manuscript. They are slow and were run once; keep them for
audit, not for reproduction.
