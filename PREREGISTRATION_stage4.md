# Pre-registration — Stage 4: federated mitigation of site / recording-condition shortcuts

Written and committed before any Stage-4 result was computed. Date: 2026-12-06.

## Common setup (unchanged from Stage 2/3)
Clients: MDVR-KCL (EN), Italian PVS read (IT, elderly HC vs PD), Iyer /a/ (EN). Gated-fusion head,
30 rounds × 2 local epochs, Adam 1e-3, FedAvg and FedProx (μ = 0.01). Regime: leave-one-client-out (unseen client).
5 seeds. Speaker-level AUC / F1 / BAcc, speaker bootstrap 95 % CI, paired DeLong on seed-mean predictions.

**Calibration subset (fixed before running):** for every client, 5 healthy-control speakers (CV groups) drawn with
`numpy.random.default_rng(2026)`. When a client is the unseen client, these 5 HC speakers are used ONLY for
calibration statistics and are excluded from its test set. **All methods, including the FedAvg / FedProx
baselines, are evaluated on the same remaining speakers**, so DeLong comparisons are paired.

## Method 1 — per-client reference standardisation (no data shared, nothing learned across clients)
Each client z-scores its own WavLM layer-mean (768) and eGeMAPS (88) features with statistics computed locally:
- `hc_z`:      mean and std of its own healthy controls (training clients: all their HC; unseen client: the 5 calibration HC).
- `hc_center`: subtract own HC mean only, then divide by the federated pooled std of the training clients.
- `sil_z`:     mean and std of its own silence-segment features (all its recordings with ≥ 0.3 s edge silence; label-free).
- `sil_center`: subtract own silence mean only, then divide by the federated pooled std.
All four are reported. In addition, one variant is chosen per held-out client by nested inner
leave-one-training-client-out (train on one training client, validate on the other with that client's own
calibration statistics; seeds 0, 1; highest mean speaker AUC; ties → order listed above) and reported as `norm_selected`.

## Method 2 — federated domain-adversarial head (DANN with gradient reversal)
Shared encoder = gated-fusion representation z (64-d). Label head as before; domain head Linear(64 → #training clients)
behind a gradient-reversal layer with coefficient λ. Each client knows only its own site id; the full model
(encoder + both heads) is averaged by FedAvg / FedProx. Inputs use the federated global standardisation (as the baselines).
- Grid: λ ∈ {0.01, 0.1, 0.3, 1.0}.
- **Selection rule:** cross-site inner validation is impossible with two training clients (a one-client inner fit has a
  single domain), so λ is chosen by grouped 3-fold CV over speakers WITHIN the two training clients
  (validation speakers from both clients, mean per-client speaker AUC, seeds 0, 1; ties → smaller λ).
  This deviation from leave-one-training-client-out selection is declared here in advance.

## Shortcut probes (reported for every method)
- Silence-only probe through the trained encoder: the held-out client's silence features are fed through the
  model's (seed-0) encoder after the method's own preprocessing; LR with grouped 5-fold CV on the 64-d codes
  (speaker AUC, PD vs HC). Lower = less shortcut information passes the encoder. Baseline encoders are probed identically.
- Raw silence-only AUC after Method-1 preprocessing is reported for completeness; it is unchanged by construction
  because a per-client affine transform does not change a within-client linear classifier.
- Site decodability: 3-way LR (grouped CV) predicting the client from the 64-d codes of all clients' speech (seed-0, LOCO
  model of each held-out client); macro AUC. Lower = more site-invariant.

No Stage-4 result will be used to change these rules; any deviation will be reported.
