# Thin convenience wrapper around the experiment drivers.
# Every target is a plain `python code/<script>.py` call; read the README before running the long ones.

PY ?= python

.PHONY: help table1 figures ranks sir spread robustness ablation sensitivity events analysis all clean

help:
	@echo "make table1      - Table 1: seven topological indices for the five networks      (~5 s)"
	@echo "make figures     - Redraw every vector figure panel into figures/pdf/           (~2-4 min)"
	@echo "make ranks       - Ranking pipeline on the real network (Table 2-4, Fig. 3)     (~10 min)"
	@echo "make sir         - SIR uniform-infection benchmark, 10 betas (Tables 3-5)      (~40 min)"
	@echo "make spread      - Differential-seed spreading campaign (Fig. 8)                (~30 min)"
	@echo "make robustness  - Top-35% node-removal robustness (Table 6)                    (~8 min)"
	@echo "make ablation    - Ablation study under the SIR benchmark (Fig. 11)             (~15 min)"
	@echo "make sensitivity - Hyper-parameter sensitivity (Figs. 12-13)                    (~40 min)"
	@echo "make events      - Three real 2025 cancellation events (Figs. 14-15)            (~5 min)"
	@echo "make analysis    - Re-summarise existing SIR results into analysis_uniform.md   (<1 s)"
	@echo "make all         - table1 + ranks + robustness + events"
	@echo "make clean       - Remove __pycache__ and temporary files"

table1:
	$(PY) code/compute_tbl1_network_stats.py

figures:
	$(PY) code/redraw_pdf_fig01_framework.py
	$(PY) code/redraw_pdf_fig02_layers.py
	$(PY) code/redraw_pdf_fig03_rankfreq.py
	$(PY) code/redraw_pdf_fig04_granularity.py
	$(PY) code/redraw_pdf_fig05_kendall.py
	$(PY) code/redraw_pdf_fig06_07_tau.py
	$(PY) code/redraw_pdf_fig08_diffseeds.py
	$(PY) code/redraw_pdf_fig09_topk.py
	$(PY) code/redraw_pdf_fig10_removal.py
	$(PY) code/redraw_pdf_fig11_ablation.py
	$(PY) code/redraw_pdf_fig12_sensitivity.py
	$(PY) code/redraw_pdf_fig13_loadfactor.py
	$(PY) code/redraw_pdf_fig14_15_event.py
	$(PY) code/make_colocation_fig.py

ranks:
	$(PY) code/run_experiments_real.py

sir:
	$(PY) code/run_sir_uniform.py

spread:
	$(PY) code/run_sir_diffseeds_rand.py

robustness:
	$(PY) code/unified_eval.py
	$(PY) code/replot_removal_unified.py

ablation:
	$(PY) code/recompute_sir_benchmark.py

sensitivity:
	$(PY) code/run_sensitivity_real.py
	$(PY) code/param_sensitivity.py

events:
	@echo "Event-injection module lives inside run_experiments_real.py (no CLI flag);"
	@echo "running it regenerates rankings_real.csv as well as event_removal.csv."
	$(PY) code/run_experiments_real.py

analysis:
	$(PY) code/analyze_sir_uniform.py

all: table1 ranks robustness events

clean:
	$(PY) -c "import pathlib, shutil; [shutil.rmtree(p) for p in pathlib.Path('.').rglob('__pycache__')]"
