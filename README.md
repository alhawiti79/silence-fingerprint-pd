# Silence as a site fingerprint: private, label-free adaptation and shortcut auditing for federated Parkinson's speech detection

Code for the paper *"Silence as a Site Fingerprint: Private, Label-Free Adaptation and Shortcut Auditing for
Federated Parkinson's Speech Detection"* (K. M. Alhawiti, under review).

Repository: https://github.com/alhawiti79/silence-fingerprint-pd

It contains feature extraction, the federated simulation (FedAvg, FedProx, FedLO, mitigations), per-speaker DP-SGD,
membership-inference attacks, differentially private release of silence fingerprints, label-free threshold
calibration, a reusable shortcut-audit tool, the pre-registration files, and the script that generates every number,
table and figure in the manuscript. **No audio and no feature caches are included**; download the corpora from the
links below.

## Setup (Python 3.11, CPU is sufficient)
```
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```
(Linux/macOS: `python3.11 -m venv .venv && .venv/bin/pip install ...`.)

## Data (all public, no registration needed)
Place each corpus under `data/` as shown.

| Corpus | Folder | Public download | Licence |
|---|---|---|---|
| MDVR-KCL (English, smartphone; read text + dialogue) | `data/mdvr_kcl/` | https://doi.org/10.5281/zenodo.2867216 | CC BY 4.0 |
| Italian Parkinson's Voice and Speech (read passages; young controls excluded) | `data/italian_pvs/` | mirror: https://huggingface.co/datasets/birgermoell/Italian_Parkinsons_Voice_and_Speech (original: https://doi.org/10.21227/aw6b-tg17) | CC BY 4.0 |
| Iyer et al. 2023 (English, telephone, sustained /a/) | `data/iyer_figshare/` | https://doi.org/10.6084/m9.figshare.23849127 | CC BY 4.0 |

Notes: some PD folder names in the Italian corpus repeat across sub-folders, so cross-validation groups same-name
folders (`group_id`). The RMIT sustained-phoneme corpus (figshare 12618755) has no diagnosis labels and NeuroVoz needs
an access request; neither is used.

## Reproduce
Run from the repository root (Windows paths shown).
```
$env:HF_HOME="$PWD\models\hf"
# 1. features (WavLM-base-plus, eGeMAPSv02, VoxLingua107 language ID)
.venv\Scripts\python src\extract_features.py --datasets mdvr_kcl iyer_figshare
.venv\Scripts\python src\extract_features.py --datasets italian_pvs --tasks "^read" --suffix _read
.venv\Scripts\python src\confound_silence.py --datasets mdvr_kcl italian_pvs_read iyer_figshare
# 2. experiments (each writes results\*.csv)
.venv\Scripts\python src\baselines.py          # within-site baselines            -> baselines table
.venv\Scripts\python src\cross_dataset.py      # cross-language transfer           -> cross-language table
.venv\Scripts\python src\fl_sim.py             # FL within / leave-one-site-out    -> FL table
.venv\Scripts\python src\fedlo_silence.py      # FedLO-silence (negative result)
.venv\Scripts\python src\dp_mia.py --part diag # per-speaker DP-SGD                -> DP table
.venv\Scripts\python src\dp_mia.py --part mia  # membership inference (LiRA, loss)
.venv\Scripts\python src\mitigation.py         # per-client standardisation, DANN  -> mitigation table
.venv\Scripts\python src\scfilm.py             # SC-FiLM and label-free calibration
.venv\Scripts\python src\dp_fingerprint.py     # DP release of silence fingerprints
.venv\Scripts\python src\audit.py --project --out results\audit
# 3. numbers, tables, figures for the manuscript
.venv\Scripts\python manuscript\make_numbers.py
.venv\Scripts\python manuscript\check_manuscript.py
```
The `results/` folder of this repository holds the result files used in the paper, so step 3 can be run without
re-running the experiments. To build the PDF see `manuscript/README.md`.

## Shortcut audit tool (`src/audit.py`)
Model-agnostic, speaker-independent audit for multi-site speech-based disease detection:
1. **Silence-only probe**: logistic regression on leading/trailing non-speech only (per site, grouped CV,
   speaker-level AUC with bootstrap CI). Flag if the CI lower bound > 0.60.
2. **Site decodability**: logistic regression predicting the site from speech features. Flag if macro AUC > 0.90.
3. **Leave-one-site-out gap**: AUC on an unseen site vs within-site CV AUC. Flag if the gap > 0.10.

```
.venv\Scripts\python src\audit.py --meta my_meta.csv --feats my_feats.npz --out my_audit
```
`my_meta.csv` needs columns `site, speaker_id, label` (1 = patient); `my_feats.npz` needs `speech` (n x d) and
optionally `silence` (n x d', NaN rows when a recording has < 0.3 s of edge silence; see `src/confound_silence.py`).
Outputs `<out>.csv` (all numbers) and `<out>.txt` (plain-language verdict).

## Pre-registrations
`PREREGISTRATION_stage3.md`, `PREREGISTRATION_stage4.md` and `PREREGISTRATION_stage5.md` were committed before the
corresponding experiments were run; the commit history shows the order.

## Layout
- `src/` experiment code (`pd_datasets.py` indexers, `common.py` metrics/bootstrap/DeLong, one script per experiment)
- `results/` result tables (CSV) and logs
- `manuscript/` LaTeX source, generated numbers/tables/figures, bibliography
- `refs/` bibliographic metadata used while writing

## Licence
Code: MIT (see `LICENSE`). The corpora keep their own licences.
