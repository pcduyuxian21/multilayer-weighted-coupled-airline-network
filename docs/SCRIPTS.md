# Script index

All 78 scripts in `code/`, grouped by role. Keep the directory flat — each script resolves paths from
`BASE = dirname(dirname(__file__))`, so moving one into a sub-folder breaks its data paths.

## Core libraries (6)

| Script | Role |
| --- | --- |
| `methods_real.py` | Main algorithm library: network loading, three-layer construction, supra-graph, indicators, cascading failure, CRITIC, TOPSIS |
| `methods.py` | Same library for the earlier synthetic network (kept for `run_experiments.py`) |
| `methods_real_13m_ref.py` | Frozen snapshot of the 13-method configuration, used as a reference for the retired baselines |
| `paper_fig_style.py` | Shared figure style: font size, palettes, legend auto-placement, post-layout hooks |
| `topk_spreading_models.py` | SI / SIR / IC spreading kernels used by the top-K experiment |
| `mathutil.py` | ASCII pseudo-math → LaTeX → OMML conversion for the Word build |

## Network construction (2)

| Script | Role |
| --- | --- |
| `build_network_real.py` | Builds the three weighted layers from the raw FME feed; writes `data/inputs/real/` |
| `build_network.py` | Legacy synthetic network generator (writes the top-level `data/inputs/edges_*.csv`) |

## Experiment drivers — main pipeline (8)

| Script | Experiment |
| --- | --- |
| `run_experiments_real.py` | E4, E12 — ranking pipeline, node removal and the three real cancellation events |
| `run_sir_uniform.py` | E3, E6 — SIR benchmark over ten infection probabilities |
| `run_fig3_rankfreq.py` | E5 — rank–frequency statistics behind Figs. 3–4 |
| `run_fig9_topk.py` | E8 — top-K average infection size |
| `run_sensitivity_real.py` | E11 — hyper-parameter sweeps (η, ε, w₃, λ_c) |
| `unified_eval.py` | E2, E9 — unified 11-method evaluation and top-35 % removal robustness |
| `compute_extra_baselines.py` | E2 — fills in the baselines added in the revised method set |
| `recompute_sir_benchmark.py` | E10 — ablation under the SIR benchmark |

## Experiment drivers — differential-seed spreading (7)

| Script | Role |
| --- | --- |
| `run_sir_diffseeds_rand.py` | E7 — differential-seed campaign; `SIR_LOCK=1` replays the locked seeds |
| `run_sir_diffseeds_beta001_T200.py` | Same campaign with a fixed seed (superseded by the version above) |
| `run_sir_top10seeds_beta001_T200.py` | Top-10 full-seed variant used for the seeding check |
| `run_sir_beta001_long.py` | Single-seed, long-horizon (T = 200) run at β = 0.01 |
| `run_batch_until_stop.py` | Batch rerunner with a stop condition; seeds not hard-coded |
| `rerun_spreading_weight.py` | Re-runs spreading with the `β_ij = β₀·w_ij/w_max` convention |
| `run_experiments.py` | Original full pipeline on the synthetic network (kept for reference) |

## Analysis and verification (11)

| Script | Role |
| --- | --- |
| `analyze_sir_uniform.py` | E6 — turns the SIR output into `analysis_uniform.md` (ranks, coverage, permutation p) |
| `compute_tbl1_network_stats.py` | E1 — the seven topological indices of Table 1 |
| `fig9_fullrank_check.py` | Full-rank monotonicity check for Fig. 9 |
| `perm_test_ours_vs_ftopsis.py` | Permutation test of the proposed method against FTOPSIS |
| `param_sensitivity.py` | SI / SIR / IC parameter sensitivity |
| `recalc_mean_sigma.py` | Mean final infected fraction per parameter point |
| `sigma_weight_check.py` | Pre-check of the σ distribution under the new spreading convention |
| `replot_removal_unified.py` | Redraws the removal curves from the unified evaluation |
| `exclude_ks_replot.py` | Recomputes the result set after removing the K-shell and fused baselines |
| `build_scores_13m.py` | 13-method score matrix (exploratory, not written to the deliverable) |
| `reproduce_round860.py` | Replays the locked round and verifies the tables against `SEED_LOCK.json` |

## Hyper-parameter search (6)

| Script | Role |
| --- | --- |
| `search_parameters.py` | Parameter search over w₃ and the dynamics sub-set |
| `search_parameters_fast.py` | Reduced-grid version |
| `search_parameters_final.py` | Final reduced search that produced the calibration in the manuscript |
| `search_optimal_params.py` | Objective-driven search (v3) |
| `test_weights.py` | Quick scan of w₃ and dynamics sub-sets against AUC and τ |
| `test_weights_v2.py` | Same scan, revised objective |

These are slow (hours) and were run once; they are kept for audit rather than reproduction.

## Figure generators — manuscript (15)

| Script | Figure |
| --- | --- |
| `redraw_pdf_fig01_framework.py` | Fig. 1 |
| `redraw_pdf_fig02_layers.py` | Fig. 2 (three layers) |
| `make_colocation_fig.py` | §2.1.4 co-location coupling schematic |
| `redraw_pdf_fig03_rankfreq.py` | Fig. 3 |
| `redraw_pdf_fig04_granularity.py` | Fig. 4 |
| `redraw_pdf_fig05_kendall.py` | Fig. 5 |
| `redraw_pdf_fig06_07_tau.py` | Figs. 6–7 |
| `redraw_pdf_fig08_diffseeds.py` | Fig. 8(a)–(j) |
| `redraw_pdf_fig09_topk.py` | Fig. 9 |
| `redraw_pdf_fig10_removal.py` | Fig. 10 |
| `redraw_pdf_fig11_ablation.py` | Fig. 11 |
| `redraw_pdf_fig12_sensitivity.py` | Fig. 12 |
| `redraw_pdf_fig13_loadfactor.py` | Fig. 13 |
| `redraw_pdf_fig14_15_event.py` | Figs. 14–15 |
| `make_fig01_pptx.py` | Editable PowerPoint version of Fig. 1 |

## Figure generators — earlier iterations (11)

| Script | Role |
| --- | --- |
| `plot_kendall_heatmap.py` | Earlier heat-map renderer, superseded by `redraw_pdf_fig05_kendall.py` |
| `plot_ablation_real.py` | Earlier ablation renderer |
| `plot_fig3_paperstyle.py`, `plot_fig3_rankfreq.py` | Exploratory rank–frequency renderers |
| `plot_fig9_paperstyle.py`, `plot_fig9_topk.py` | Exploratory top-K renderers |
| `plot_sir_uniform.py` | Earlier SIR benchmark renderer |
| `plot_sir_diffseeds_rand_errbar.py`, `plot_sir_pairwise_errbar.py`, `plot_sir_top10seeds_errbar.py` | Error-bar variants of the Fig. 8 panels |
| `make_framework_fig.py` | First Chinese framework figure (pre-dates Fig. 1) |

## Earlier normalisation study (7)

| Script | Role |
| --- | --- |
| `run_spreading_rownorm.py` | Row-normalised infection probability experiment |
| `run_topk_rownorm.py` | Top-10 spreading under the row-normalised convention |
| `analyze_rownorm.py` | Old vs new convention comparison |
| `analyze_edge_prob_dist.py` | Distribution of β_ij under both conventions |
| `plot_rownorm_figures.py` | Figures for that study |
| `make_sec542_readme.py` | Generates the README of the differential-seed data directory |
| `regen_archive_reports_11m.py` | Rebuilds the archived reports under the 11-method set |

These read from `实验材料/_历史归档/`, which is not distributed, so they will not run as shipped.

## Manuscript tooling (4)

| Script | Role |
| --- | --- |
| `md2docx.py` | Markdown → DOCX converter (first version) |
| `md2docx_v2.py` | High-fidelity converter used for the submitted Word file |
| `build_math_phrases.py` | Converts ASCII pseudo-math in the Markdown sources to LaTeX |
| `docx_stats.py` | Counts paragraphs, tables, images, OMML equations |

Require `python-docx` and the manuscript sources, which are not part of this repository.

## Miscellaneous (1)

| Script | Role |
| --- | --- |
| `preview_couple_new.py` | Quick preview of the top ranks under the revised coupling weight |
