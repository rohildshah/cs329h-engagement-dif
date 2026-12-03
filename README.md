# Do Engagement Signals Mean the Same Thing for Everyone?

Code for the CS 329H (Stanford, Fall 2026) final project by Rohil Shah. It tests
whether short-video engagement signals (click, long view, like, follow, comment,
forward, hate, profile visit) measure a view's latent value the same way for
different user groups. It uses differential item functioning (DIF) in a
multi-group two-parameter logistic (2PL) measurement model, fit to the
random-exposure views of KuaiRand-Pure.

The paper is in [`paper/main.pdf`](paper/main.pdf).

## What the code does

| Step | Script | Produces |
|---|---|---|
| Download data | `scripts/00_download_data.sh` | `data/raw/KuaiRand-Pure/` |
| Build view table, descriptives | `scripts/01_prepare_data.py` | `data/processed/views.parquet`, `results/descriptives.csv` |
| Simulation study (validation) | `scripts/02_simulation.py` | `results/simulation*.csv` |
| Anchor sweep + cluster-bootstrap Wald DIF tests | `scripts/03_fit_dif.py` | `results/dif_{independent,dependence}.csv`, `results/fits/*.npz` |
| Naive view-level likelihood-ratio tests (comparison) | `scripts/04_lr_tests.py` | `results/lr_tests.csv` |
| Lasso anchor selection (Belzak & Bauer, 2020) | `scripts/05_lasso.py` | `results/lasso_summary.csv`, `results/lasso/*.npz` |
| Local-dependence tests (Q3, pairwise O/E, LR) | `scripts/06_local_dependence.py` | `results/local_dependence_*` |
| How much DIF changes the value of a signal | `scripts/07_value_shift.py` | `results/value_shift.csv`, `results/eap_shift.csv` |

**Figures and tables.** Each script produces exactly one paper figure or table.

| Paper item | Script | Output |
|---|---|---|
| Figure 1 | `scripts/fig1_signal_rates.py` | `figures/fig1_signal_rates.pdf` |
| Figure 2 | `scripts/fig2_local_dependence.py` | `figures/fig2_local_dependence.pdf` |
| Figure 3 | `scripts/fig3_anchor_sweep.py --variant dependence` | `figures/fig3_anchor_sweep_dependence.pdf` |
| Figure A1 | `scripts/fig3_anchor_sweep.py --variant independent` | `figures/fig3_anchor_sweep_independent.pdf` |
| Figure 4 | `scripts/fig4_group_means.py` | `figures/fig4_group_means.pdf` |
| Figure 5 | `scripts/fig5_lasso_path.py` | `figures/fig5_lasso_path.pdf` |
| Figure 6 | `scripts/fig6_signal_value.py` | `figures/fig6_signal_value.pdf` |
| Tables 1–5 | `scripts/tab{1..5}_*.py` | `paper/tables/tab*.tex` |

## Setup

You need Python 3.12 and about 2 GB of free disk space. The code was tested on
macOS 15 (Apple silicon) and needs no GPU.

```bash
# Option A (uv)
make setup

# Option B (pip)
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
```

All package versions are pinned in `requirements.txt`. The code lives in an
installable package, `src/difeng/`, which the scripts import.

## Reproducing the results

```bash
make data         # download KuaiRand-Pure (47 MB) from Zenodo
make test         # unit tests, ~15 s
make quickstart   # whole pipeline on 15% of users, 20 bootstrap draws: ~7 min
make results      # full pipeline: ~40 min on a 10-core laptop
make figures tables
make paper        # needs a LaTeX installation (latexmk)
```

`make quickstart` writes to `results/quick/` and `figures/quick/`, so it never
overwrites the full results. You can run any single script with `--quick` the
same way, for example `.venv/bin/python scripts/03_fit_dif.py --quick`.

**Runtime and compute.** These are approximate times on a 10-core M-series
laptop with 16 GB of RAM:

| Script | Time |
|---|---|
| `03_fit_dif.py` (8 cluster-bootstrap runs of 200 replicates; 9 worker processes) | ~10 min |
| `02_simulation.py` (24 simulated datasets, each bootstrapped and lasso-fitted) | ~20 min |
| `05_lasso.py` | ~4 min |
| `04_lr_tests.py` | ~2 min |
| everything else | under 1 min each |

Fits are fast because each grouping's ~1.2M views collapse to fewer than 200
unique (group, response pattern) rows.

**Randomness.** The global seed is in `config.yaml` (`seed: 329`). Each
bootstrap replicate and simulation replicate gets its own child seed derived
from that seed and the analysis name (`difeng.pipeline.child_seed`). Results
are therefore identical no matter how many worker processes run.

## Data

KuaiRand-Pure ([Gao et al., 2022](https://kuairand.com/)) is downloaded from
[Zenodo record 10439422](https://zenodo.org/records/10439422) by
`scripts/00_download_data.sh`. It is licensed CC BY-SA 4.0. We use only
`log_random_4_22_to_5_08_pure.csv` (views of randomly inserted videos) restricted to
the main feed (tab 1, 1,178,025 views, 27,000 users), and `user_features_pure.csv`
for the user groupings. The groupings are defined in `config.yaml`. The data
is not redistributed in this repository.

## Pre-specified decision rules

`config.yaml` contains the DIF decision rules. They were committed before any
DIF test was run on the real data (see the first commit in `git log`):

- Holm correction over every omnibus test within a model variant.
- An effect-size threshold: the expected absolute log-odds difference, with
  ETS-derived cut-points of 0.43 (moderate) and 0.64 (large).

A signal counts as having meaningful DIF only if it is both significant and large.

## Repository layout

```
config.yaml              all analysis settings and the pre-specified decision rules
src/difeng/
  data.py                raw data -> view table -> compressed response patterns
  model.py               multi-group (dependence) 2PL, marginal ML, linking, EAP, effect sizes
  dif.py                 anchor sweep, cluster bootstrap, Wald/LR tests, Holm, classification
  lasso.py               L1-penalised DIF via proximal Newton, BIC selection
  simulate.py            data simulation from a known model (with user clustering)
  pipeline.py            CLI, seeds, paths, quick mode
  plotting.py            shared figure style
scripts/                 numbered analysis steps; fig*/tab* scripts make one item each
tests/test_core.py       unit tests (recovery, linking equivalence, effect sizes, Holm, lasso)
paper/                   LaTeX source of the manuscript
results/, figures/       outputs (created by the scripts)
```

## Attribution

All code was written for this project. The lasso DIF method follows Belzak
& Bauer (2020), but it is a new PyTorch implementation, not a port of their R
package `regDIF`. The dependence model follows Hoskens & De Boeck (1997). AI
assistance (Claude) was used while writing the code; see the AI-use statement
in the paper.

## License

Code: MIT (see `LICENSE`). The KuaiRand data is not redistributed here; it is
downloaded from its original source and is licensed CC BY-SA 4.0.
