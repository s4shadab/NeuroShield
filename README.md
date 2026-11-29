# NeuroShield

Code and result files for the manuscript *NeuroShield: A Deep Kernel Continual Learning Framework for Zero-Day Intrusion Detection*.

NeuroShield is a continual intrusion detector built on a deep kernel. Its encoder is trained with class-balanced replay, a background class of benign-derived pseudo-attacks and a reconstruction term, and an alert-aligned calibration step bounds the total benign false-alert rate at every stage. This repository contains the full experiment pipeline (CPU PyTorch, resumable) and every per-run result file behind the tables and figures.

## Data

The datasets are public and are not redistributed here.

| Dataset | Source | Files used |
|---|---|---|
| UNSW-NB15 | University of New South Wales | official training and testing CSV files |
| CIC-IDS2017 | Canadian Institute for Cybersecurity | eight labelled-flow CSV files (`TrafficLabelling`) |
| CSE-CIC-IDS2018 | Canadian Institute for Cybersecurity | ten processed-traffic CSV files |

## Setup

```
conda create -n neuroshield python=3.11
conda activate neuroshield
pip install -r requirements.txt
```

## Run

Edit the three dataset folders at the top of `run_all.bat`, then run it. It prepares the data, runs every experiment into `rerun\`, and compares the result with `reference\`. It can be restarted after an interruption; finished runs are skipped, and `run.py` stops with a message if a results folder already holds runs made with other settings.

CSE-CIC-IDS2018 is reduced once before the first run:

```
python reduce_cic2018.py <folder with the ten CSV files>
```

Results depend slightly on the number of CPU threads; `--threads` fixes it.

## Files

| File | Purpose |
|---|---|
| `prepare.py` | intake for UNSW-NB15 (`unsw`), CIC-IDS2017 (`cic`) and CIC-IDS2017 with destination port (`cicp`) |
| `reduce_cic2018.py`, `prepare18.py` | reduction and intake for CSE-CIC-IDS2018 (`cic18`) |
| `run.py` | all methods and decision rules; one JSON file per dataset, withheld family, seed and method |
| `compare.py` | compares a rerun with `reference\` |
| `reference\` | the per-run result files behind the manuscript |
| `cache\*.json` | intake audits: row counts, removals and split sizes |
| `tables\` | scripts that turn result files into the tables and figures |

## Method names

| Name in `run.py` | Name in the manuscript |
|---|---|
| `frozen` | Frozen (macro-F1 over the initial classes only) |
| `finetune` | Fine-tuning |
| `replay` | Replay |
| `derpp` | DER++ |
| `gram` | Gram |
| `neuroshield` | Margin |
| `ns2` | NeuroShield |
| `ns2_oe` | + pseudo-attacks (no reconstruction) |
| `ns2_rec` | + reconstruction (no pseudo-attacks) |
| `ns2_gauss` | NeuroShield with Gaussian-noise pseudo-attacks |

Every run is scored under four decision rules: `kernel` (novelty-only), `energy`, `alert` (alert-aligned, used in the manuscript) and `fused`. The final stage also stores `sweep`: novelty-only, margin-only, alert-aligned and fused rules at eight targets from 0.5% to 10%.

## Result folders

| Folder | Content |
|---|---|
| `results_v2` | 1% target, UNSW-NB15 and CIC-IDS2017 |
| `results_a06` | 6% target, CIC-IDS2017 with and without destination port |
| `results_ports` | 1% target, CIC-IDS2017 with destination port |
| `results18` | 1% target, CSE-CIC-IDS2018 |
| `results18_a06` | 6% target, CSE-CIC-IDS2018 |
| `results_sweep` | 1% target runs with the operating curve |

## Tables and figures

Set `NS_ROOT` to the results root (for example `reference`) if it is not `rerun`.

| Command | Output |
|---|---|
| `python tables\tables.py` | numbers of Tables 3-5 and 7-11 |
| `python tables\build_assets.py` | Tables 3-5 and 7-11 as `tables.json`; Figures 1-4 |
| `python tables\gen18.py` | Tables 12-14 as `tables18.json`; Figure 5 |
| `python tables\review_tables.py reference` | Tables 6, 15 and 16, the macro-F1 paired test, Figure 6 |

## Licence

MIT. See `LICENSE`. To cite the code, see `CITATION.cff`.
