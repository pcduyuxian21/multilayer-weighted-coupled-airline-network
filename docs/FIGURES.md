# Figure index

Every manuscript figure is produced as **vector PDF panels** and consumed by LaTeX either panel-by-panel
or as a composite PNG. The panels are **not stored in this repository**: everything under `figures/` is
git-ignored, so run the generator (or `make figures`) and the files appear under `figures/pdf/` and
`figures/manuscript/`. All generators import `code/paper_fig_style.py`, which fixes the font size
(14 pt; 16 pt for the Fig. 8 family), palette and legend placement, so regenerating any subset keeps the
manuscript style consistent.

| Fig. | Section | Panels written to `figures/pdf/` | Generator | Composite PNG in `figures/manuscript/` |
| --- | --- | --- | --- | --- |
| 1 | 2 (framework) | `fig01_framework.pdf` | `redraw_pdf_fig01_framework.py` | `fig01.png` |
| 2 | 2.1 (three-layer topology) | `fig02a_domestic.pdf`, `fig02b_international.pdf`, `fig02c_cargo.pdf`; `fig_sec214_colocation_en.pdf` (§2.1.4 coupling schematic) | `redraw_pdf_fig02_layers.py`; `make_colocation_fig.py` | `fig02.png` |
| 3 | 3.5 | `fig03a_rankfreq_cn267.pdf`, `fig03b_rankfreq_cn_int.pdf`, `fig03c_rankfreq_cn_cargo.pdf`, `fig03d_tie_zoom.pdf` | `redraw_pdf_fig03_rankfreq.py` | `fig03.png` |
| 4 | 3.5 | `fig04a_distinct_ranks.pdf`, `fig04b_max_tie.pdf` | `redraw_pdf_fig04_granularity.py` | `fig04.png` |
| 5 | 3.6 | `fig05_kendall_heatmap.pdf` | `redraw_pdf_fig05_kendall.py` | `fig05.png` |
| 6 | 3.6 | `fig06_tau_vs_beta.pdf` | `redraw_pdf_fig06_07_tau.py` | `fig06.png` |
| 7 | 3.6 | `fig07_tau_beta0.10.pdf` | `redraw_pdf_fig06_07_tau.py` | `fig07.png` |
| 8 | 3.7 | `fig08a…fig08j_diff_ours_vs_<baseline>.pdf` (10 panels) | `redraw_pdf_fig08_diffseeds.py` | `fig08a.png … fig08j.png` |
| 9 | 3.8 | `fig09a_topk_all267.pdf`, `fig09b_topk_cn_int.pdf`, `fig09c_topk_cn_cargo.pdf`, `fig09d_scope_compare.pdf` | `redraw_pdf_fig09_topk.py` | `fig09.png` |
| 10 | 3.9 | `fig10a_removal_lcc.pdf`, `fig10b_removal_efficiency.pdf` | `redraw_pdf_fig10_removal.py` | `fig10.png` |
| 11 | 4.1 | `fig11a_ablation_tau.pdf`, `fig11b_ablation_auc.pdf` | `redraw_pdf_fig11_ablation.py` | `fig11.png` |
| 12 | 4.2 | `fig12a_eta.pdf`, `fig12b_epsilon.pdf`, `fig12c_w3_perturb.pdf`, `fig12d_lambda.pdf` | `redraw_pdf_fig12_sensitivity.py` | `fig12.png` |
| 13 | 4.2 | `fig13a_loadfactor.pdf`, `fig13b_seatband.pdf` | `redraw_pdf_fig13_loadfactor.py` | `fig13.png` |
| 14 | 4.3 | `fig14a_event_lcc.pdf`, `fig14b_event_eff.pdf`, `fig14c_event_supra_eff.pdf` | `redraw_pdf_fig14_15_event.py` | `fig14.png` |
| 15 | 4.3 | `fig15_event_layers.pdf` | `redraw_pdf_fig14_15_event.py` | `fig15.png` |

## Notes

* **Fig. 8 is one figure split into ten panels**, one per baseline (DC, BC, CC, EC, PR, WKS, EDCC, DCC, PC,
  FTOPSIS). The baseline order in the panel letters is the *presentation* order; the *run* order inside
  `run_sir_diffseeds_rand.py` differs for PC and DCC only, because it determines how the random stream is
  consumed. Do not reorder the run groups when replaying locked seeds.
* **Fig. 1** can also be exported as an editable PowerPoint (`figures/fig01_framework.pptx`, 32 native
  shapes, no images) with `python code/make_fig01_pptx.py`. That script reads the same layout dictionary as
  the matplotlib generator, so both versions stay in sync — edit the text in
  `redraw_pdf_fig01_framework.py` and re-run both.
* Some generators also drop intermediate renders into `figures/png/` and `figures/png_real/`; those are
  legacy naming, and both directories are git-ignored along with the rest of `figures/`.
* `redraw_pdf_fig01_framework.py` and `make_colocation_fig.py` also emit a PNG next to their PDF;
  `redraw_pdf_fig01_framework.py` additionally copies it to `figures/manuscript/fig01.png`, the composite
  consumed by the manuscript.
* Regenerating everything:

  ```bash
  make figures
  ```
