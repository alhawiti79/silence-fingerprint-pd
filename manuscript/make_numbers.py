"""Generate every number, table and figure used in the manuscript from results/*.csv.

Writes manuscript/generated/numbers.tex (macros: \\R{key}), manuscript/generated/tab_*.tex and
manuscript/figures/*.pdf. Nothing in the manuscript body should be typed by hand.
Usage: .venv\\Scripts\\python manuscript\\make_numbers.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
GEN = ROOT / "manuscript" / "generated"
FIG = ROOT / "manuscript" / "figures"
GEN.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

N = {}  # key -> string


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def put(k, v):
    N[k] = v


def ci(r, m="auc"):
    return f"{r[m]:.2f} [{r[m + '_ci_lo']:.2f}, {r[m + '_ci_hi']:.2f}]"


def read(name):
    return pd.read_csv(RES / name)


CL = {"mdvr_en": "MDVR-KCL", "pvs_it": "Italian PVS", "iyer_en": "Iyer"}
CLORDER = ["mdvr_en", "pvs_it", "iyer_en"]


def tabular(path, header, rows, align, caption_note=None):
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        if r == "MID":
            lines.append(r"\midrule")
        else:
            lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- datasets
def datasets():
    from common import load_features
    rows = []
    for key, name, lang, task in [("mdvr", "mdvr_kcl", "English (UK)", "read text; spontaneous dialogue"),
                                  ("ita", "italian_pvs_read", "Italian", "read text (B1, B2)"),
                                  ("iyer", "iyer_figshare", "English (US, telephone)", "sustained /a/")]:
        m, _ = load_features(name)
        spk = m.groupby("speaker_id").label.first()
        put(f"ds-{key}-rec", str(len(m))); put(f"ds-{key}-pd", str(int(spk.sum())))
        put(f"ds-{key}-hc", str(int((1 - spk).sum()))); put(f"ds-{key}-spk", str(len(spk)))
        rows.append([name.replace("_", r"\_"), lang, task, str(len(m)), str(int(spk.sum())), str(int((1 - spk).sum()))])
    t = read("extraction_timings.csv")
    put("audio-hours", f"{t.audio_hours.sum():.1f}")
    put("rtf-min", f"{t.rtf.min():.2f}"); put("rtf-max", f"{t.rtf.max():.2f}")
    rows = [[r"MDVR-KCL~\cite{mdvr}", rows[0][1], rows[0][2], *rows[0][3:]],
            [r"Italian PVS~\cite{dimauro2017}", rows[1][1], rows[1][2], *rows[1][3:]],
            [r"Iyer et al.~\cite{iyer2023}", rows[2][1], rows[2][2], *rows[2][3:]]]
    tabular("tab_datasets.tex", ["Corpus", "Language", "Task(s) used", "Rec.", "PD", "HC"], rows, "lllrrr")


# ----------------------------------------------------------------------------- baselines + silence
def baselines_and_silence():
    b = read("baselines.csv")
    s = read("confound_silence.csv")
    rows = []
    for ds, task, lab in [("mdvr_kcl", "all", "MDVR-KCL (all)"), ("mdvr_kcl", "ReadText", "MDVR-KCL read"),
                          ("mdvr_kcl", "SpontaneousDialogue", "MDVR-KCL spont."),
                          ("italian_pvs_read", "all", "Italian PVS read"), ("iyer_figshare", "all", "Iyer /a/")]:
        r = [lab]
        for fe in ["wavlm_layermean", "egemaps", "concat"]:
            x = b[(b.dataset == ds) & (b.task == task) & (b.features == fe)].iloc[0]
            r.append(ci(x))
        rows.append(r)
    tabular("tab_baselines.tex", ["Data", "WavLM", "eGeMAPS", "Concat."], rows, "llll")
    for ds, k in [("mdvr_kcl", "mdvr"), ("italian_pvs_read", "ita")]:
        for fe, kk in [("wavlm_layermean", "wavlm"), ("egemaps", "egemaps"), ("concat", "concat")]:
            x = s[(s.dataset == ds) & (s.features == fe)].iloc[0]
            put(f"sil-{k}-{kk}", f2(x.auc)); put(f"sil-{k}-{kk}-ci", f"{x.auc_ci_lo:.2f}--{x.auc_ci_hi:.2f}")
        x = s[s.dataset == ds].iloc[0]
        put(f"sil-{k}-dur-hc", f"{x.mean_silence_s_hc:.1f}"); put(f"sil-{k}-dur-pd", f"{x.mean_silence_s_pd:.1f}")
        put(f"sil-{k}-dropped", str(int(x.n_recordings_dropped)))
    x = b[(b.dataset == "italian_pvs_read") & (b.task == "all") & (b.features == "concat")].iloc[0]
    put("base-ita-concat", f2(x.auc))
    x = b[(b.dataset == "mdvr_kcl") & (b.task == "all") & (b.features == "concat")].iloc[0]
    put("base-mdvr-concat", f2(x.auc))
    x = b[(b.dataset == "iyer_figshare") & (b.features == "wavlm_layermean")].iloc[0]
    put("base-iyer-wavlm", f2(x.auc))
    # figure: silence-only probe vs full-speech baseline
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    cols = ["#257de0", "#f47230", "#00b894"]
    labs = ["WavLM", "eGeMAPS", "Concat."]
    for j, (fe, c) in enumerate(zip(["wavlm_layermean", "egemaps", "concat"], cols)):
        for i, ds in enumerate(["mdvr_kcl", "italian_pvs_read"]):
            x = s[(s.dataset == ds) & (s.features == fe)].iloc[0]
            pos = i + (j - 1) * 0.24
            ax.bar(pos, x.auc - 0.5, bottom=0.5, width=0.2, color=c, label=labs[j] if i == 0 else None)
            ax.errorbar(pos, x.auc, yerr=[[x.auc - x.auc_ci_lo], [x.auc_ci_hi - x.auc]], color="#191919", lw=1, capsize=2)
    ax.axhline(0.5, color="#666666", lw=0.8, ls="--")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["MDVR-KCL", "Italian PVS"])
    ax.set_ylabel("Speaker-level AUC\n(silence only)"); ax.set_ylim(0.4, 1.02)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "silence_probe.pdf"); fig.savefig(FIG / "silence_probe.eps"); plt.close(fig)


# ----------------------------------------------------------------------------- cross-dataset + FedLO
def cross_and_fl():
    c = read("cross_dataset.csv")
    rows = []
    for st, tr, te, lab in [("cross", "en_mdvr_read", "it_pvs_read", r"EN $\rightarrow$ IT"),
                            ("cross", "it_pvs_read", "en_mdvr_read", r"IT $\rightarrow$ EN"),
                            ("pooled_cv", None, "en_mdvr_read", "EN+IT, test EN (CV)"),
                            ("pooled_cv", None, "it_pvs_read", "EN+IT, test IT (CV)")]:
        q = c[(c.setting == st) & (c.test == te)]
        if tr:
            q = q[q.train == tr]
        r = [lab]
        for fe in ["wavlm_layermean", "wavlm_layermean+LO", "egemaps", "concat", "concat+LO"]:
            r.append(f2(q[q.features == fe].iloc[0].auc))
        rows.append(r)
    tabular("tab_cross.tex", ["Setting", "WavLM", "WavLM+LO", "eGeMAPS", "Concat.", "Concat.+LO"], rows, "lccccc")
    x = c[(c.setting == "cross") & (c.train == "en_mdvr_read") & (c.features == "egemaps")].iloc[0]
    put("cross-en-it-egemaps", f2(x.auc))
    x = c[(c.setting == "cross") & (c.train == "it_pvs_read") & (c.features == "egemaps")].iloc[0]
    put("cross-it-en-egemaps", f2(x.auc))
    cr = c[c.setting == "cross"]
    put("cross-bacc-min", f2(cr.bacc.min())); put("cross-bacc-max", f2(cr.bacc.max()))
    # FedLO equivalence (recomputed)
    import fedlo
    from common import load_features
    cl = []
    for n in ["mdvr_kcl", "italian_pvs_read", "iyer_figshare"]:
        m, f = load_features(n); h = m.label.values == 0; cl.append((f["langid"][h], f["wavlm"][h]))
    e = fedlo.equivalence_check(cl, lam=1.0, k=32)
    put("fedlo-maxdiff", f"{e['max_abs_diff_PW']:.1e}".replace("e-", r"\times10^{-") + "}")
    # Stage 2 FL table
    fl = read("fl_results.csv")
    names = {"local": "Local only", "central": "Centralized", "central_lo": "Centralized + FedLO",
             "fedavg": "FedAvg", "fedprox": "FedProx", "fedavg_lo": "FedAvg + FedLO",
             "hybrid_central": "Hybrid head~\\cite{alhawiti2025}, centralized",
             "hybrid_fedavg": "Hybrid head~\\cite{alhawiti2025}, FedAvg"}
    rows = []
    for m_, lab in names.items():
        r = [lab]
        for reg in ["within", "loco"]:
            q = fl[(fl.method == m_) & (fl.regime == reg)].set_index("client")
            if q.empty:
                r += ["--"] * 4
                continue
            r += [f2(q.loc[k].auc) for k in CLORDER] + [f"\\textbf{{{q.auc.mean():.3f}}}"]
        rows.append(r)
    tabular("tab_fl.tex", ["Method", "MDVR", "IT", "Iyer", "Mean", "MDVR", "IT", "Iyer", "Mean"], rows, "lcccccccc")
    for reg in ["within", "loco"]:
        for m_ in names:
            q = fl[(fl.method == m_) & (fl.regime == reg)]
            if len(q):
                put(f"fl-{reg}-{m_}", f3(q.auc.mean()))
    d = read("fl_delong.csv")
    q = d[(d.method_a == "fedavg_lo") & (d.method_b == "fedavg")]
    put("fl-delong-within-pmin", pfmt(q[q.regime == "within"].p.min()))
    put("fl-delong-within-pmax", pfmt(q[q.regime == "within"].p.max()))
    q = d[(d.regime == "loco") & (d.client == "pvs_it") & (d.method_a == "central_lo")].iloc[0]
    put("fl-delong-centrallo-ita-p", pfmt(q.p)); put("fl-centrallo-ita", f2(q.auc_a)); put("fl-central-ita", f2(q.auc_b))


# ----------------------------------------------------------------------------- FedLO-silence
def fedlo_silence():
    u = read("fedlo_silence_unseen.csv"); d = read("fedlo_silence_delong.csv"); s = read("fedlo_silence_shortcut.csv")
    rows = []
    for k in CLORDER:
        q = u[u.held_out == k].set_index("method")
        cfg = q.loc["fedavg_flos"].config
        dd = d[(d.held_out == k) & (d.method_a == "fedavg_flos") & (d.method_b == "fedavg")].iloc[0]
        rows.append([CL[k], cfg.replace("'", "").replace("(", "").replace(")", "").replace(", ", "/"),
                     f2(q.loc["fedavg"].auc), f2(q.loc["fedprox"].auc), f2(q.loc["fedavg_flos"].auc),
                     f2(q.loc["fedprox_flos"].auc), pfmt(dd.p)])
    tabular("tab_flos.tex", ["Held-out", "Selected (var./$k$/$\\lambda$)", "FedAvg", "FedProx", "FedAvg+FLoS",
                             "FedProx+FLoS", "$p$ (vs FedAvg)"], rows, "llccccc")
    dd = d[(d.held_out == "mdvr_en") & (d.method_a == "fedavg_flos") & (d.method_b == "fedavg")].iloc[0]
    put("flos-mdvr-p", pfmt(dd.p)); put("flos-mdvr-auc", f2(dd.auc_a)); put("flos-mdvr-base", f2(dd.auc_b))
    for k, kk in [("mdvr_en", "mdvr"), ("pvs_it", "ita")]:
        q = s[s.held_out == k].set_index("probe")
        put(f"flos-{kk}-sil-raw", f2(q.loc["silence_unprojected"].auc))
        put(f"flos-{kk}-sil-out", f2(q.loc["silence_minus_P_out_of_client"].auc))
        put(f"flos-{kk}-sil-in", f2(q.loc["silence_minus_P_in_client"].auc))
        put(f"flos-{kk}-removed", f2(q.loc["speech_removed_component_x_minus_xtilde"].auc))


# ----------------------------------------------------------------------------- privacy
def privacy():
    dp = read("dp_results.csv"); mia = read("mia_results.csv"); fu = read("dp_fingerprint_utility.csv")
    fa = read("dp_fingerprint_attack.csv")
    rows = []
    for e in [1.0, 2.0, 4.0, 8.0, np.inf]:
        w = dp[(dp.method == "fedavg") & (dp.regime == "within") & (dp.epsilon == e)].auc.mean()
        l = dp[(dp.method == "fedavg") & (dp.regime == "loco") & (dp.epsilon == e)].auc.mean()
        m = mia[mia.epsilon == e].iloc[0]
        lab = r"$\infty$" if np.isinf(e) else f"{e:g}"
        rows.append([lab, f2(w), f2(l), f"{m.threshold_attack_auc:.2f}", f"{m.lira_attack_auc:.2f}"])
        kk = "inf" if np.isinf(e) else f"{int(e)}"
        put(f"dp-within-{kk}", f2(w)); put(f"dp-loco-{kk}", f2(l))
        put(f"mia-thr-{kk}", f2(m.threshold_attack_auc)); put(f"mia-lira-{kk}", f2(m.lira_attack_auc))
    tabular("tab_dp.tex", [r"$\varepsilon$", "Within AUC", "Unseen AUC", "MIA (loss)", "MIA (LiRA)"], rows, "ccccc")
    put("dp-sigma-1", f"{dp[(dp.epsilon == 1.0) & (dp.regime == 'within')].mean_noise_multiplier.mean():.1f}")
    put("dp-sigma-8", f"{dp[(dp.epsilon == 8.0) & (dp.regime == 'within')].mean_noise_multiplier.mean():.1f}")
    # fingerprint DP
    rows = []
    for e in [0.5, 1.0, 2.0, 4.0, 8.0, np.inf]:
        q = fu[np.isclose(fu.epsilon, e) | (np.isinf(e) & np.isinf(fu.epsilon))].set_index("held_out")
        a = fa[np.isclose(fa.epsilon, e) | (np.isinf(e) & np.isinf(fa.epsilon))].set_index("client")
        lab = r"$\infty$" if np.isinf(e) else f"{e:g}"
        rows.append([lab] + [f2(q.loc[k].auc) for k in CLORDER] + [f2(q.auc.mean())] +
                    [f2(a.loc[k].attack_auc) for k in ["mdvr_en", "pvs_it"]])
    tabular("tab_dpfp.tex", [r"$\varepsilon$", "MDVR", "IT", "Iyer", "Mean", "Trace MDVR", "Trace IT"], rows, "ccccccc")
    put("fp-trace-min", f2(fa.attack_auc.min())); put("fp-trace-max", f2(fa.attack_auc.max()))
    put("fp-trace-inf-max", f2(fa[np.isinf(fa.epsilon)].attack_auc.max()))
    put("fp-ita-05", f2(fu[(fu.held_out == "pvs_it") & np.isclose(fu.epsilon, 0.5)].auc.iloc[0]))
    for tag, sel in (("05", np.isclose(fu.epsilon, 0.5)), ("inf", np.isinf(fu.epsilon))):
        put(f"fp-mean-{tag}", f2(fu[sel].auc.mean()))
        put(f"fp-mdvr-{tag}", f2(fu[sel & (fu.held_out == "mdvr_en")].auc.iloc[0]))
    put("fp-ita-inf", f2(fu[(fu.held_out == "pvs_it") &np.isinf(fu.epsilon)].auc.iloc[0]))
    # figure: privacy-utility
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    xs = {0.5: 0, 1.0: 1, 2.0: 2, 4.0: 3, 8.0: 4, np.inf: 5.3}
    def series(df, sel, col):
        es = sorted(df[sel].epsilon.unique(), key=lambda v: (np.isinf(v), v))
        return [xs[e] for e in es], [df[sel & ((df.epsilon == e) | (np.isinf(e) & np.isinf(df.epsilon)))].groupby(
            "held_out" if "held_out" in df else "client").auc.first().mean() for e in es]
    x1, y1 = series(dp, (dp.method == "fedavg") & (dp.regime == "loco"), None)
    x2, y2 = series(fu, fu.auc.notna(), None)
    x3, y3 = series(dp, (dp.method == "fedavg") & (dp.regime == "within"), None)
    ax.plot(x2, y2, "-o", color="#257de0", lw=2, ms=6, label="DP silence fingerprint (sil_center), unseen site")
    ax.plot(x1, y1, "-s", color="#f47230", lw=2, ms=6, label="DP-SGD per speaker (FedAvg), unseen site")
    ax.plot(x3, y3, "--s", color="#f47230", lw=1.5, ms=5, mfc="white", label="DP-SGD per speaker, within site")
    ax.axhline(0.5, color="#666666", lw=0.8, ls=":")
    ax.set_xticks(list(xs.values())); ax.set_xticklabels(["0.5", "1", "2", "4", "8", r"$\infty$"])
    ax.set_xlabel(r"Privacy budget $\varepsilon$"); ax.set_ylabel("Mean speaker-level AUC")
    ax.set_ylim(0.4, 0.95)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "privacy_utility.pdf"); fig.savefig(FIG / "privacy_utility.eps"); plt.close(fig)


# ----------------------------------------------------------------------------- mitigation + SC-FiLM + calibration
def mitigation():
    mu = read("mitigation_unseen.csv"); md = read("mitigation_delong.csv"); mp = read("mitigation_probes.csv")
    su = read("scfilm_unseen.csv"); sd = read("scfilm_delong.csv"); sp = read("scfilm_probes.csv")
    cal = read("calibration.csv")
    allu = pd.concat([mu, su[su.method.str.contains("scfilm")]], ignore_index=True)
    allp = pd.concat([mp, sp[sp.method.str.contains("scfilm")]], ignore_index=True)
    names = {"fedavg": "FedAvg", "fedprox": "FedProx", "fedavg_hc_z": "FedAvg + HC $z$-score",
             "fedavg_hc_center": "FedAvg + HC centering", "fedavg_sil_z": "FedAvg + silence $z$-score",
             "fedavg_sil_center": "FedAvg + silence centering", "fedprox_sil_center": "FedProx + silence centering",
             "fedavg_dann": "FedAvg + DANN", "fedprox_dann": "FedProx + DANN",
             "fedavg_scfilm": "FedAvg + SC-FiLM", "fedprox_scfilm": "FedProx + SC-FiLM"}
    rows = []
    for m_, lab in names.items():
        q = allu[allu.method == m_].set_index("held_out")
        p = allp[allp.method == m_].set_index("held_out")
        rows.append([lab] + [f2(q.loc[k].auc) for k in CLORDER] + [f"\\textbf{{{q.auc.mean():.3f}}}"] +
                    [f2(p.site_decodability_auc.mean()), f2(p.loc["pvs_it"].silence_probe_auc)])
        put(f"mit-{m_}-mean", f3(q.auc.mean()))
        for k in CLORDER:
            put(f"mit-{m_}-{k}", f2(q.loc[k].auc))
        put(f"mit-{m_}-site", f2(p.site_decodability_auc.mean()))
    tabular("tab_mitigation.tex", ["Method", "MDVR", "IT", "Iyer", "Mean", "Site AUC", "Sil.\\ IT"], rows, "lcccccc")
    q = md[(md.method == "fedavg_sil_center") & (md.held_out == "mdvr_en")].set_index("vs")
    put("mit-sc-mdvr-p-fedavg", pfmt(q.loc["fedavg"].p)); put("mit-sc-mdvr-p-fedprox", pfmt(q.loc["fedprox"].p))
    put("mit-sc-mdvr-d-fedavg", f"{q.loc['fedavg'].auc_method - q.loc['fedavg'].auc_base:+.3f}")
    q = md[(md.method == "fedavg_sil_center") & (md.held_out == "pvs_it")].set_index("vs")
    put("mit-sc-ita-p", pfmt(q.loc["fedavg"].p))
    q = md[md.method.str.contains("hc_")]
    put("mit-hc-pmax-mdvr", pfmt(q[q.held_out == "mdvr_en"].p.max()))
    q = md[md.method.str.contains("dann")]
    put("mit-dann-pmin", pfmt(q.p.min()))
    put("scf-pmin", pfmt(sd.p.min()))
    s = read("mitigation_selection.csv")
    put("mit-n-cal", "5")
    # calibration table
    rows = []
    for m_, lab in [("fedprox", "FedProx"), ("fedavg_sil_center", "FedAvg + silence centering"),
                    ("fedavg_scfilm", "FedAvg + SC-FiLM")]:
        for cb, cl in [("fixed0.5", "threshold 0.5"), ("quantile", "quantile matching"), ("em_prior", "EM prior shift")]:
            q = cal[(cal.method == m_) & (cal.calib == cb)].set_index("held_out")
            rows.append([lab if cb == "fixed0.5" else "", cl] + [f2(q.loc[k].bacc) for k in CLORDER])
        rows.append("MID")
    rows = rows[:-1]
    tabular("tab_calib.tex", ["Model", "Calibration", "MDVR", "IT", "Iyer"], rows, "llccc")
    q = cal[(cal.method == "fedavg_sil_center")].set_index(["held_out", "calib"])
    put("cal-sc-mdvr-fixed", f2(q.loc[("mdvr_en", "fixed0.5")].bacc)); put("cal-sc-mdvr-q", f2(q.loc[("mdvr_en", "quantile")].bacc))
    put("cal-sc-ita-fixed", f2(q.loc[("pvs_it", "fixed0.5")].bacc)); put("cal-sc-ita-q", f2(q.loc[("pvs_it", "quantile")].bacc))
    em = cal[cal.calib == "em_prior"].pi_hat
    put("cal-em-collapse", str(int(((em < 0.15) | (em > 0.85)).sum()))); put("cal-em-n", str(len(em)))
    # figure: unseen-site AUC with CIs (small multiples)
    order = ["fedavg", "fedprox", "fedavg_dann", "fedavg_scfilm", "fedavg_sil_center", "fedprox_sil_center"]
    labs = ["FedAvg", "FedProx", "FedAvg+DANN", "FedAvg+SC-FiLM", "FedAvg+sil. centering", "FedProx+sil. centering"]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.8), sharey=True)
    for ax, k in zip(axs, CLORDER):
        for i, m_ in enumerate(order):
            r = allu[(allu.method == m_) & (allu.held_out == k)].iloc[0]
            col = "#257de0" if "sil_center" in m_ else "#666666"
            ax.errorbar(r.auc, i, xerr=[[r.auc - r.auc_ci_lo], [r.auc_ci_hi - r.auc]], fmt="o", color=col, ms=5,
                        lw=1.2, capsize=2)
        ax.axvline(0.5, color="#666666", lw=0.8, ls=":")
        ax.set_title(f"Unseen: {CL[k]}", fontsize=9); ax.set_xlim(0.25, 1.0)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        ax.set_xlabel("AUC", fontsize=8)
    axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels(labs, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "unseen_auc.pdf"); fig.savefig(FIG / "unseen_auc.eps"); plt.close(fig)


def audit():
    a = read("audit.csv")
    q = a[a.check == "leave_one_site_out"].set_index("site")
    put("audit-iyer-within", f2(q.loc["iyer_en"].within_auc)); put("audit-iyer-loso", f2(q.loc["iyer_en"].auc))
    put("audit-site", f2(a[a.check == "site_decodability"].auc.iloc[0]))


def main():
    datasets(); baselines_and_silence(); cross_and_fl(); fedlo_silence(); privacy(); mitigation(); audit()
    lines = ["% generated by manuscript/make_numbers.py -- do not edit",
             r"\makeatletter", r"\newcommand{\R}[1]{\@ifundefined{rn@#1}{\textbf{??#1??}}{\csname rn@#1\endcsname}}"]
    for k, v in sorted(N.items()):
        lines.append(r"\expandafter\def\csname rn@" + k + r"\endcsname{" + v + "}")
    lines.append(r"\makeatother")
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(N)} macros, tables and figures written")


if __name__ == "__main__":
    main()
