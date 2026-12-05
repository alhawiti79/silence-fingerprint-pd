# Pre-registration — Stage 3 (written before any Stage-3 result was computed)

Date: 2026-12-06. Commit of this file precedes the Stage-3 runs.

## A. Per-speaker DP-SGD
- Unit of privacy: **speaker** (all recordings of a speaker form one DP sample; per-speaker gradient
  = gradient of the mean recording loss of that speaker; clipped as one vector).
- Local DP-SGD inside each client, Poisson sampling (expected 16 speakers / step), clip C = 1.0,
  Gaussian noise σ·C, Adam on the privatised gradient (post-processing).
- Accounting: Opacus RDP accountant per client over all local steps of all rounds;
  δ_k = 1 / N_speakers(k); target ε ∈ {1, 2, 4, 8, ∞} (∞ = same speaker-bag training, no clip/noise).
- FL: FedAvg and FedProx (μ = 0.01), gated-fusion head, 30 rounds × 2 local epochs, lr 1e-3.
- Reported: diagnosis AUC (within-client CV and leave-one-client-out), 5 seeds.

## B. Membership inference (speaker level)
- For each ε: 8 FedAvg models, each trained on an independent random 50 % of speakers per client (seed-fixed).
- Score per speaker = mean over its recordings of logit-scaled confidence on the true label.
- Attacks: (i) loss/confidence threshold (AUC of score, members vs non-members),
  (ii) LiRA-lite (online, leave-one-model-out: each model is the target in turn, the other 7 are shadows;
  per-speaker Gaussian fits of IN and OUT scores; likelihood ratio). Report mean attack AUC over the 8 targets.

## C. FedLO-silence (variant b)
- Conditioning variable l = concatenation of standardised silence WavLM layer-mean (768) and silence eGeMAPS (88)
  from the leading/trailing non-speech of the same recording (≥ 0.3 s; otherwise the client's own mean silence vector).
- Target x = concatenation of standardised speech WavLM layer-mean (768) and speech eGeMAPS (88).
- Statistics (n, Σl, Σx, LᵀL, LᵀX) aggregated across training clients; PCA of l to k dims from the pooled
  covariance; ridge W = (S_LL + λ·tr/k·I)⁻¹ S_LX; every client applies x̃ = x − Wᵀ Pᵀ(l − μ_l).
- Variants: stats from healthy controls only (`hc`) or from all training speakers (`all`).
- Grid: variant ∈ {hc, all}, k ∈ {8, 16, 32, 64}, λ ∈ {0.1, 1, 10} (24 configs).
- **Selection rule:** for each outer held-out client c, using ONLY the two training clients:
  inner leave-one-training-client-out — train FedAvg (gated head, same hyper-parameters, seeds 0 and 1)
  on one training client with the projection fitted on that client only, evaluate speaker-level AUC on the
  other training client; average over the two directions and both seeds; choose the config with the highest
  mean inner AUC (ties → smaller k, then larger λ, then `hc`). The held-out client c is never used for selection.
- Then train FedAvg and FedProx with the selected projection on both training clients (5 seeds) and test on c.
- Comparisons: DeLong (seed-mean predictions) FedAvg+FedLO-silence vs FedAvg and vs FedProx, per held-out client.
- Shortcut test: silence-only speaker-level AUC (grouped 5-fold LR, as in confound_silence.py) on MDVR and
  Italian silence features (l, 856-d) after removing the k-dim silence principal subspace P (l̃ = l − P Pᵀ(l − μ_l)),
  with P and μ_l from the OTHER clients' pooled statistics (out-of-client fit, non-tautological), for the
  config selected for that held-out client; compared with the unprojected silence-only AUC.
  The in-client fit (P from the client itself) is also reported but is expected to be near-trivially low.
  Secondary probe: speaker-level AUC of LR on the removed component x − x̃ (how much label information the
  projection takes out of the speech features).
- No result from Stage 3 will be used to change this rule; any deviation will be reported as such.
