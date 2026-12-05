"""Per-recording feature extraction.

For each recording: resample to 16 kHz mono, then
  (a) frozen microsoft/wavlm-base-plus hidden states, mean-pooled over time, all 13 layers (13x768)
  (b) eGeMAPSv02 functionals via openSMILE (88-d)
  (c) speechbrain/lang-id-voxlingua107-ecapa embedding (256-d) + predicted language
Recordings longer than 10 s are split into 10 s windows; window features are
averaged (weighted by window duration).

Outputs: features/<dataset>_meta.parquet and features/<dataset>_feats.npz
Usage:  python src/extract_features.py --datasets mdvr_kcl iyer_figshare
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pd_datasets import INDEXERS, ROOT  # noqa: E402

SR = 16000
WIN = 10 * SR
MIN_TAIL = 1 * SR  # trailing chunk shorter than 1 s is dropped (unless it is the only one)


def load_audio(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    peak = np.abs(x).max()
    if peak > 0:
        x = x / peak * 0.95
    return x


def chunks(x):
    out = [x[i:i + WIN] for i in range(0, len(x), WIN)]
    if len(out) > 1 and len(out[-1]) < MIN_TAIL:
        out = out[:-1]
    return out


class Extractor:
    def __init__(self, cache):
        from transformers import AutoFeatureExtractor, WavLMModel
        import opensmile
        from speechbrain.inference.classifiers import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        self.fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval()
        self.smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                     feature_level=opensmile.FeatureLevel.Functionals)
        self.lid = EncoderClassifier.from_hparams(
            source="speechbrain/lang-id-voxlingua107-ecapa",
            savedir=str(cache / "lang-id-voxlingua107-ecapa"),
            run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)
        self.egemaps_names = None

    @torch.inference_mode()
    def __call__(self, x):
        cs = chunks(x)
        w = np.array([len(c) for c in cs], dtype=np.float64)
        w /= w.sum()
        wl, li, lp = [], [], []
        for c in cs:
            inp = self.fe(c, sampling_rate=SR, return_tensors="pt")
            hs = self.wavlm(inp.input_values, output_hidden_states=True).hidden_states
            wl.append(torch.stack([h[0].mean(0) for h in hs]).numpy())        # 13x768
            t = torch.from_numpy(c).unsqueeze(0)
            emb = self.lid.encode_batch(t).squeeze().numpy()                   # 256
            li.append(emb)
            lp.append(self.lid.mods.classifier(torch.from_numpy(emb)[None, None]).squeeze().numpy())
        wavlm = np.tensordot(w, np.stack(wl), axes=1).astype(np.float32)
        lid = np.tensordot(w, np.stack(li), axes=1).astype(np.float32)
        logp = np.tensordot(w, np.stack(lp), axes=1)
        lang = self.lid.hparams.label_encoder.decode_ndim(int(np.argmax(logp)))
        # eGeMAPS functionals: per 10 s window, duration-weighted average
        eg = []
        for c in cs:
            df = self.smile.process_signal(c, SR)
            self.egemaps_names = list(df.columns)
            eg.append(df.values[0])
        egemaps = np.tensordot(w, np.stack(eg), axes=1).astype(np.float32)
        return wavlm, egemaps, lid, lang, len(x) / SR, len(cs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(INDEXERS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tasks", default=None, help="regex on task column to keep a subset")
    ap.add_argument("--suffix", default="", help="output name suffix, e.g. _read")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = ROOT / "features"
    out.mkdir(exist_ok=True)
    t0 = time.time()
    ex = Extractor(ROOT / "models")
    print(f"models loaded in {time.time() - t0:.1f}s", flush=True)
    timings = []
    for name in args.datasets:
        meta = INDEXERS[name]()
        if args.tasks and not meta.empty:
            meta = meta[meta.task.str.contains(args.tasks, regex=True)].reset_index(drop=True)
        out_name = name + args.suffix
        if meta.empty:
            print(f"[{name}] no files found, skipping")
            continue
        t1 = time.time()
        W, E, L, langs, durs, nch = [], [], [], [], [], []
        for i, r in enumerate(meta.itertuples()):
            x = load_audio(r.file)
            wv, eg, lid, lang, dur, nc = ex(x)
            W.append(wv); E.append(eg); L.append(lid); langs.append(lang); durs.append(dur); nch.append(nc)
            if i % 10 == 0:
                print(f"[{name}] {i + 1}/{len(meta)} {dur:.1f}s audio, elapsed {time.time() - t1:.0f}s", flush=True)
        meta["lid_pred"] = langs
        meta["duration_s"] = durs
        meta["n_chunks"] = nch
        meta["file"] = [str(Path(f).relative_to(ROOT)) for f in meta["file"]]
        meta.to_parquet(out / f"{out_name}_meta.parquet", index=False)
        np.savez_compressed(out / f"{out_name}_feats.npz", wavlm=np.stack(W), egemaps=np.stack(E),
                            langid=np.stack(L), egemaps_names=np.array(ex.egemaps_names))
        el = time.time() - t1
        timings.append(dict(dataset=out_name, n_files=len(meta), audio_hours=sum(durs) / 3600,
                            extract_seconds=el, rtf=el / sum(durs)))
        print(f"[{name}] done: {len(meta)} files, {sum(durs) / 60:.1f} min audio in {el:.0f}s", flush=True)
    tp = ROOT / "results" / "extraction_timings.csv"
    old = pd.read_csv(tp) if tp.exists() else pd.DataFrame()
    new = pd.DataFrame(timings)
    if not old.empty:
        old = old[~old.dataset.isin(new.dataset)]
    pd.concat([old, new]).to_csv(tp, index=False)
    print(new.to_string(index=False))


if __name__ == "__main__":
    main()
