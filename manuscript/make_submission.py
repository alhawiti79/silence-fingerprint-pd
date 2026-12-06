"""Build the flat Applied Intelligence submission folder (manuscript/submission_AI) and SUBMISSION_FIELDS.txt.
Run after make_numbers.py and a full LaTeX build of main.tex (main.bbl must exist)."""
import re
import shutil
from pathlib import Path

M = Path(__file__).resolve().parent
OUT = M / "submission_AI"
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir()

tex = (M / "main.tex").read_text(encoding="utf-8")
flat = tex.replace("{generated/", "{").replace("{figures/", "{")
(OUT / "main.tex").write_text(flat, encoding="utf-8")
for f in ["main.bbl", "refs.bib", "sn-jnl.cls", "sn-mathphys-num.bst", "main.pdf"]:
    shutil.copy(M / f, OUT / f)
for f in (M / "generated").glob("*.tex"):
    shutil.copy(f, OUT / f.name)
order = ["silence_probe", "unseen_auc", "privacy_utility"]  # order of appearance in the paper
for i, n in enumerate(order, 1):
    shutil.copy(M / "figures" / f"{n}.pdf", OUT / f"{n}.pdf")
    shutil.copy(M / "figures" / f"{n}.eps", OUT / f"Fig{i}.eps")
for f in ["cover_letter.tex", "cover_letter.pdf"]:
    if (M / f).exists():
        shutil.copy(M / f, OUT / f)

# plain-text fields for Editorial Manager
nums = dict(re.findall(r"rn@(.+?)\\endcsname\{(.*?)\}", (M / "generated" / "numbers.tex").read_text(encoding="utf-8")))
ab = re.search(r"\\abstract\{(.+?)\}\s*\\keywords", tex, re.S).group(1)
ab = re.sub(r"\\R\{([^}]+)\}", lambda m: nums[m.group(1)], ab)
ab = ab.replace(r"$\varepsilon\le 8$", "ε ≤ 8").replace(r"$\varepsilon=0.5$", "ε = 0.5").replace("--", "–")
ab = re.sub(r"\s+", " ", ab).strip()
assert "\\" not in ab and "$" not in ab
title = re.sub(r"\s+", " ", re.search(r"\\title\[([^]]*)\]\{(.+?)\}\s*\n\s*\n", tex, re.S).group(2))
running = re.search(r"\\title\[([^]]*)\]", tex).group(1)
kw = re.search(r"\\keywords\{(.+?)\}", tex, re.S).group(1)
decl = tex.split(r"\bmhead{Statements and Declarations}")[1].split(r"\bibliography")[0]


def field(name):
    m = re.search(r"\\textbf\{" + re.escape(name) + r"\.\}(.+?)(?=\\noindent|$)", decl, re.S)
    s = m.group(1)
    s = re.sub(r"\\url\{([^}]+)\}", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


n_words = len(ab.split())
out = f"""APPLIED INTELLIGENCE - EDITORIAL MANAGER FIELDS (plain text, ready to paste)

Article type: Original Research (Research Article)

Title:
{title}

Running title:
{running}

Author: Khaled M. Alhawiti (sole and corresponding author)
Affiliation: Faculty of Computers and Information Systems, University of Tabuk, Tabuk, Saudi Arabia
Email: Khalhawiti@ut.edu.sa
ORCID: 0009-0005-4529-1301

Abstract ({n_words} words):
{ab}

Keywords:
{kw.replace(', ', '; ')}

Funding:
{field('Funding')}

Competing interests:
{field('Competing interests')}

Ethics approval:
{field('Ethics approval')}

Consent to participate:
{field('Consent to participate')}

Consent for publication:
{field('Consent for publication')}

Data availability:
{field('Data availability')}

Code availability:
{field('Code availability')}

Author contributions:
{field('Author contributions')}

Use of AI-assisted tools:
{field('Use of AI-assisted tools')}
"""
(OUT / "SUBMISSION_FIELDS.txt").write_text(out, encoding="utf-8")
print(out)
