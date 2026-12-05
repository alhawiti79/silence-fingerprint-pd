"""Dataset indexers: each returns a DataFrame with columns
dataset, language, speaker_id, label (PD=1/HC=0), task, file (absolute path)."""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def index_mdvr_kcl():
    rows = []
    for f in sorted((DATA / "mdvr_kcl").rglob("*.wav")):
        task = f.parent.parent.name            # ReadText | SpontaneousDialogue
        grp = f.parent.name.upper()            # HC | PD
        spk = f.name.split("_")[0]             # IDxx
        rows.append(dict(dataset="mdvr_kcl", language="en", speaker_id=f"kcl_{spk}",
                         label=int(grp == "PD"), task=task, file=str(f)))
    return pd.DataFrame(rows)


def index_iyer_figshare():
    """Iyer et al. 2023 figshare 23849127: sustained /a/ over the telephone.
    Speaker id = sample id in the file name (one recording per speaker)."""
    rows = []
    for grp in ("PD_AH", "HC_AH"):
        for f in sorted((DATA / "iyer_figshare" / grp).glob("*.wav")):
            sid = f.stem.split("-")[0]         # AH_<sampleid>
            rows.append(dict(dataset="iyer_figshare", language="en-US", speaker_id=f"iyer_{sid}",
                             label=int(grp.startswith("PD")), task="vowel_a", file=str(f)))
    return pd.DataFrame(rows)


def index_rmit():
    """RMIT figshare 12618755: sustained phonemes, Australian English speakers.
    Folder / file naming is parsed heuristically; see README for the layout."""
    rows = []
    base = DATA / "rmit"
    for f in sorted(base.rglob("*.wav")):
        parts = [p.lower() for p in f.relative_to(base).parts]
        joined = "/".join(parts)
        if re.search(r"(^|[/_\- ])(pd|pwp|parkinson)", joined):
            label = 1
        elif re.search(r"(^|[/_\- ])(hc|control|healthy)", joined):
            label = 0
        else:
            continue
        # speaker: first path component that looks like a subject id, else parent folder
        spk = None
        for p in f.relative_to(base).parts[:-1]:
            if re.search(r"\d", p):
                spk = p
        spk = spk or f.parent.name
        m = re.search(r"(?:^|[_\- ])([aeioum])(?:[_\- .]|\d|$)", f.stem.lower())
        task = f"phoneme_{m.group(1)}" if m else "phoneme"
        rows.append(dict(dataset="rmit", language="en-AU", speaker_id=f"rmit_{spk}",
                         label=label, task=task, file=str(f)))
    return pd.DataFrame(rows)


ITALIAN_TASKS = {"B1": "read_text_B1", "B2": "read_text_B2", "PR": "phrase", "FB": "words",
                 "D": "ddk_syllables", "VA": "vowel_a", "VE": "vowel_e", "VI": "vowel_i",
                 "VO": "vowel_o", "VU": "vowel_u"}


def index_italian_pvs():
    """Italian Parkinson's Voice and Speech (Dimauro et al. 2017), HF mirror
    birgermoell/Italian_Parkinsons_Voice_and_Speech. Groups: 15 YHC, 22 EHC, 28 PD.
    speaker_id = group/subfolder/name folder. group_id = initials-name only, because some
    PD folder names repeat across sub-folders (e.g. 'Vito S' x3); grouping by name keeps
    any possible repeat recordings of one person in the same CV fold (conservative)."""
    base = DATA / "italian_pvs" / "italian_parkinson"
    rows = []
    for f in sorted(base.rglob("*.wav")):
        rel = f.relative_to(base).parts
        g = rel[0].lower()
        grp = "YHC" if "young" in g else "EHC" if "elderly" in g else "PD"
        m = re.match(r"([A-Z]+?)(\d)", f.name)
        code, rep = m.group(1), m.group(2)
        task = ITALIAN_TASKS.get(code, code)
        if code in ("B", "PR", "FB"):
            task = ITALIAN_TASKS.get(code + rep, task) if code == "B" else task
        elif rep:
            task = f"{task}_{rep}"
        name = f.parent.name
        rows.append(dict(dataset="italian_pvs", language="it",
                         speaker_id="ita_" + "/".join(rel[:-1]).replace(" ", "_"),
                         group_id=f"ita_{grp}_{name.replace(' ', '_')}",
                         label=int(grp == "PD"), group=grp, task=task, file=str(f)))
    return pd.DataFrame(rows)


INDEXERS = {"mdvr_kcl": index_mdvr_kcl, "iyer_figshare": index_iyer_figshare, "rmit": index_rmit,
            "italian_pvs": index_italian_pvs}
