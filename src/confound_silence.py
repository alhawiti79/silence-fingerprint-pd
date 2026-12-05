"""E2: recording-condition confound check.

For each recording, take only the leading + trailing non-speech (energy VAD), require >= 0.3 s,
compute WavLM layer-mean and eGeMAPS on that silence only, then run the same speaker-level
grouped-CV logistic regression as baselines.py. High AUC on silence => the channel / room /
device differs systematically between PD and HC, i.e. a recording-condition bias.

Usage: python src/confound_silence.py  ->  results/confound_silence.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, FEAT  # noqa: E402
from extract_features import load_audio, SR  # noqa: E402
import baselines  # noqa: E402

MIN_SIL = 0.3
DATASETS = ["mdvr_kcl", "italian_pvs_read"]


def edge_silence(x, frame=400, hop=160, margin=0.05):
    n = 1 + max(0, (len(x) - frame) // hop)
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    db = 10 * np.log10((x[idx] ** 2).mean(1) + 1e-12)
    floor, top = np.percentile(db, 5), np.percentile(db, 95)
    thr = floor + 0.3 * (top - floor)
    act = db > thr
    # speech onset/offset = first/last run of >= 10 active frames (100 ms)
    run = np.convolve(act.astype(int), np.ones(10, int), "valid") >= 10
    if not run.any():
        return np.zeros(0, np.float32), float(top - floor)
    on = np.argmax(run)
    off = len(run) - 1 - np.argmax(run[::-1]) + 9
    m = int(margin * SR / hop)
    lead_end = max(0, on - m) * hop
    trail_start = min(len(x), (off + 1 + m) * hop + frame)
    sil = np.concatenate([x[:lead_end], x[trail_start:]])
    return sil.astype(np.float32), float(top - floor)


def extract(ds):
    from transformers import AutoFeatureExtractor, WavLMModel
    import opensmile
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
    wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval()
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    meta = pd.read_parquet(FEAT / f"{ds}_meta.parquet")
    W, E, dur, dyn = [], [], [], []
    for f in meta.file:
        x = load_audio(str(ROOT / f))
        s, dr = edge_silence(x)
        dur.append(len(s) / SR)
        dyn.append(dr)
        if len(s) < MIN_SIL * SR:
            W.append(np.full(768, np.nan, np.float32)); E.append(np.full(88, np.nan, np.float32))
            continue
        s = s[: 10 * SR]
        with torch.inference_mode():
            inp = fe(s, sampling_rate=SR, return_tensors="pt")
            hs = wavlm(inp.input_values, output_hidden_states=True).hidden_states
            W.append(torch.stack([h[0].mean(0) for h in hs]).mean(0).numpy())
        E.append(smile.process_signal(s, SR).values[0].astype(np.float32))
    meta["silence_s"] = dur
    meta["dyn_range_db"] = dyn
    return meta, np.stack(W), np.stack(E)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    rows = []
    for ds in args.datasets:
        t0 = time.time()
        meta, W, E = extract(ds)
        print(f"[{ds}] silence extraction {time.time() - t0:.0f}s", flush=True)
        if "group_id" not in meta:
            meta["group_id"] = meta["speaker_id"]
        keep = np.isfinite(W).all(1)
        if "group" in meta:
            keep &= (meta["group"] != "YHC").values
        meta.to_parquet(FEAT / f"{ds}_silence_meta.parquet", index=False)
        np.savez_compressed(FEAT / f"{ds}_silence_feats.npz", wavlm=W, egemaps=E)
        if args.no_eval:
            print(f"[{ds}] saved; recordings with >=0.3 s silence: {int(np.isfinite(W).all(1).sum())}/{len(W)}")
            continue
        m = meta[keep].reset_index(drop=True)
        Wk, Ek = W[keep], np.nan_to_num(E[keep])
        sil = meta[keep].groupby("label").silence_s.describe()[["count", "mean", "50%"]]
        print(sil)
        for fname, X in {"wavlm_layermean": Wk, "egemaps": Ek, "concat": np.hstack([Wk, Ek])}.items():
            r = baselines.evaluate(m, X)
            r = {"dataset": ds, "input": "edge_silence_only", "features": fname,
                 "n_recordings": int(keep.sum()), "n_recordings_dropped": int((~keep).sum()),
                 "mean_silence_s_hc": float(m[m.label == 0].silence_s.mean()),
                 "mean_silence_s_pd": float(m[m.label == 1].silence_s.mean()), **r}
            print(f"{ds:18s} {fname:16s} AUC {r['auc']:.3f} [{r['auc_ci_lo']:.3f},{r['auc_ci_hi']:.3f}]", flush=True)
            rows.append(r)
    if rows:
        pd.DataFrame(rows).to_csv(ROOT / "results" / "confound_silence.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
