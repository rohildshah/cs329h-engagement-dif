# Reproduce every result, figure and table in the paper.
#
#   make setup      create .venv with pinned packages (needs `uv`, or see README for pip)
#   make data       download KuaiRand-Pure (47 MB)
#   make all        full pipeline (~40 min on a 10-core laptop) + paper PDF
#   make quickstart small version on 15% of users (~7 min); writes results/quick, figures/quick
#   make test       unit tests (~15 s)
#
# Each figure/table has its own script; the rule names below say which script
# produces which output.

PY ?= .venv/bin/python
Q ?=            # set Q=--quick for the small-scale version of any target

.PHONY: setup data all results figures tables paper quickstart test clean submission

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -r requirements.txt
	uv pip install --python $(PY) -e .

data:
	bash scripts/00_download_data.sh

results:
	$(PY) scripts/01_prepare_data.py $(Q)      # Table 1, Fig 1 inputs
	$(PY) scripts/06_local_dependence.py $(Q)  # Fig 2, Table 2
	$(PY) scripts/03_fit_dif.py $(Q)           # Fig 3, Fig 4, Table 3 (anchor sweep + bootstrap)
	$(PY) scripts/05_lasso.py $(Q)             # Fig 5, Table 4 (lasso anchor selection)
	$(PY) scripts/04_lr_tests.py $(Q)          # Table 3 (naive LR comparison)
	$(PY) scripts/07_value_shift.py $(Q)       # Fig 6
	$(PY) scripts/02_simulation.py $(Q)        # Table 5 (simulation)

figures:
	$(PY) scripts/fig1_signal_rates.py $(Q)
	$(PY) scripts/fig2_local_dependence.py $(Q)
	$(PY) scripts/fig3_anchor_sweep.py $(Q) --variant dependence
	$(PY) scripts/fig3_anchor_sweep.py $(Q) --variant independent   # appendix Fig A1
	$(PY) scripts/fig4_group_means.py $(Q)
	$(PY) scripts/fig5_lasso_path.py $(Q)
	$(PY) scripts/fig6_signal_value.py $(Q)

tables:
	$(PY) scripts/tab1_data.py $(Q)
	$(PY) scripts/tab2_local_dependence.py $(Q)
	$(PY) scripts/tab3_dif_summary.py $(Q)
	$(PY) scripts/tab4_lasso.py $(Q)
	$(PY) scripts/tab5_simulation.py $(Q)

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode -quiet main.tex

all: data results figures tables paper

quickstart: data
	$(MAKE) results figures tables Q=--quick

test:
	$(PY) -m pytest -q tests

clean:
	rm -rf results/quick figures/quick
	cd paper && latexmk -C

# Build Gradescope files from the latest commit: submission/code.zip + manuscript PDF
submission: paper
	mkdir -p submission
	git archive --format=zip --prefix=cs329h-engagement-dif/ -o submission/code.zip HEAD
	cp paper/main.pdf submission/Shah_CS329H_final_manuscript.pdf
