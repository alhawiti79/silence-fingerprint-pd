# pd-fedlo — Language-invariant, privacy-preserving FL for cross-lingual PD detection from speech

Local experiment workspace. Raw audio, downloads, model caches and feature arrays are **not** tracked (see `.gitignore`).

## Layout
- `data/` — raw datasets (untracked)
  - `mdvr_kcl/` — MDVR-KCL, English (UK), Zenodo 2867216, CC BY 4.0
  - `iyer_figshare/` — Iyer et al. 2023, figshare 23849127, sustained /a/ over the phone, CC BY 4.0
  - `italian_pvs/` — Italian Parkinson's Voice and Speech (Dimauro et al. 2017), from the HF mirror
    birgermoell/Italian_Parkinsons_Voice_and_Speech, CC BY 4.0. 15 YHC / 22 EHC / 28 PD; YHC is excluded from experiments.
    Some PD folder names repeat across sub-folders; CV groups by name (`group_id`) to be safe.
- `downloads/rmit/` — RMIT "Screening PD using sustained phonemes" (figshare 12618755, CC BY-NC-ND 4.0).
  80 subjects (IDs 201–281). **No PD/HC labels are included**, so it is unusable until the labels come from the authors.
- `src/pd_datasets.py` — dataset indexers (dataset, language, speaker_id, label, task, file)
- `src/extract_features.py` — 16 kHz mono; WavLM-base-plus 13-layer mean-pooled (13×768), eGeMAPSv02 functionals (88),
  VoxLingua107 ECAPA language-ID embedding (256) + predicted language; 10 s windows averaged (duration-weighted).
  Outputs `features/<ds>_meta.parquet` + `features/<ds>_feats.npz`.
- `src/baselines.py` — speaker-independent StratifiedGroupKFold(5) × 5 seeds, logistic regression (C tuned by inner grouped CV),
  speaker-level AUC / F1 / balanced accuracy with 95% speaker-bootstrap CIs → `results/baselines.csv`.

## Shortcut audit tool (`src/audit.py`)
Model-agnostic, speaker-independent audit for multi-site speech-based disease detection:
1. **Silence-only probe** — logistic regression on leading/trailing non-speech features only (per site, grouped CV,
   speaker-level AUC with bootstrap CI). Flag if the CI lower bound > 0.60: recording conditions differ between groups.
2. **Site decodability** — multi-class LR predicting the site from speech features. Flag if macro AUC > 0.90.
3. **Leave-one-site-out** — AUC on an unseen site vs within-site CV AUC. Flag if the gap > 0.10.

```
.venv\Scripts\python src\audit.py --project --out results\audit
.venv\Scripts\python src\audit.py --meta my_meta.csv --feats my_feats.npz --out my_audit
```
`my_meta.csv` needs columns `site, speaker_id, label`; `my_feats.npz` needs `speech` (n×d) and optionally `silence`
(n×d', NaN rows when a recording has < 0.3 s of edge silence; `src/confound_silence.py` shows how to extract it).
Outputs `<out>.csv` (all numbers) and `<out>.txt` (plain-language verdict).

## Pre-registrations
`PREREGISTRATION_stage3.md`, `PREREGISTRATION_stage4.md`, `PREREGISTRATION_stage5.md` were committed before the
corresponding runs (see git log).

## Not downloadable without login or request
- Italian Parkinson's Voice and Speech on IEEE DataPort needs a login (the HF mirror above was used instead).
- NeuroVoz (Castilian Spanish, Zenodo 10777657): restricted access, needs a request.

## Run
```
py -3.11 -m venv .venv
.venv\Scripts\pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install transformers soundfile librosa scikit-learn pandas pyarrow opensmile flwr opacus speechbrain
$env:HF_HOME="$PWD\models\hf"; .venv\Scripts\python src\extract_features.py
.venv\Scripts\python src\baselines.py
```
