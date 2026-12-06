# Pre-registration — Stage 5: silence as a per-site acoustic fingerprint

Written and committed before any Stage-5 result was computed. Date: 2026-12-06.
Common setup as in Stages 2–4: clients MDVR-KCL (EN), Italian PVS read (IT, elderly HC vs PD), Iyer /a/ (EN);
gated-fusion head; FedAvg / FedProx (μ = 0.01), 30 rounds × 2 local epochs; leave-one-client-out; 5 seeds;
the Stage-4 calibration subset (5 HC speakers per client, rng 2026) is excluded from every test set so all
methods are evaluated on the same speakers; speaker-level AUC, bootstrap 95 % CI, paired DeLong on seed-mean predictions.

## 1. SC-FiLM (silence-conditioned feature-wise linear modulation)
Input x = speech features [WavLM layer-mean ; eGeMAPS] after `sil_center` (each client subtracts its own silence mean;
selected in Stage 4), then federated global scaling. Conditioning vector s:
- `site`: per-client fingerprint = [mean ; std] of the client's own standardised silence features (computed locally,
  label-free; a new client uses its own silence), projected to k dims with a federated PCA basis (pooled covariance of the
  training clients' silence features, sufficient statistics only).
- `rec`: the recording's own standardised silence vector (client mean if < 0.3 s), projected with the same PCA basis.
Modulation: x' = (1 + tanh(Γ(s))) ⊙ x + B(s), Γ, B = Linear(k→32)-ReLU-Linear(32→856), last layers zero-initialised
(identity at start); x' feeds the gated-fusion head. Trained end-to-end with FedAvg / FedProx.
- Grid: level ∈ {site, rec}, k ∈ {8, 32}.
- Selection: nested inner leave-one-training-client-out (train FedAvg on one training client, validate speaker AUC on the
  other training client excluding its calibration HC), seeds 0, 1, highest mean AUC; ties → `rec`, then smaller k.
  Declared limitation: with one inner training client the `site` variant sees a single fingerprint value.
- Comparators (re-run for paired tests): FedProx, FedAvg+sil_center, FedProx+sil_center, FedAvg+DANN and
  FedProx+DANN with the Stage-4 selected λ.
- Probes: site decodability (3-way LR on 64-d codes, grouped CV) and silence-through-encoder (as Stage 4).

## 2. Label-free threshold calibration at the unseen client
Applied post hoc to speaker-level scores (seed-mean) of FedProx, sil_center (FedAvg, FedProx) and SC-FiLM (FedAvg, FedProx):
- `fixed0.5`: threshold 0.5 (reference).
- `quantile`: label the top π̂ fraction of target speakers as PD, π̂ = PD prevalence of the training clients (speakers).
- `em_prior`: Saerens–Latinne–Decaestecker EM prior adaptation of the target posteriors starting from π_train
  (100 iterations or Δπ < 1e-6), then threshold 0.5 on the adapted posteriors.
Reported: BAcc, F1, sensitivity, specificity for each; plus the oracle sensitivity at specificity = 0.80 (uses labels;
reference only). No target labels are used by `quantile` or `em_prior`.

## 3. Differential privacy for one-shot statistics
Released object: a client's silence fingerprint (mean of per-speaker silence vectors, 856-d, standardised with fixed
public scaling = Stage-4 pooled statistics of the OTHER clients). Each speaker vector is L2-clipped to C = median norm
of the training clients (fixed before release); replace-one sensitivity Δ = 2C / n_speakers; analytic Gaussian mechanism
(Balle & Wang 2018) with δ = 1 / n_speakers; ε ∈ {0.5, 1, 2, 4, 8, ∞}.
- Utility: `sil_center` where every client (training and unseen) centres with its own DP-released mean, FedAvg,
  unseen-client AUC (5 seeds) vs ε, shown next to the Stage-3 DP-SGD curve.
- Attack (membership/tracing on the released mean; per client with ≥ 30 % recordings having silence):
  20 random splits; members = random half of speakers (release built from them), reference = half of the rest,
  test non-members = other half; score_i = ⟨v_i − r̄, m̃ − r̄⟩ (r̄ = reference mean, m̃ = released mean);
  attack AUC members vs test non-members, mean over splits, per ε.

## 4. Audit tool
`src/audit.py`: given per-recording features (+ silence features), runs (a) silence-only probe, (b) site-decodability
probe, (c) leave-one-site-out LR evaluation; writes a CSV and a short text verdict. Documented in README.

No Stage-5 result will be used to change these rules; deviations will be reported.
