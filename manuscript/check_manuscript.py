"""Static checks for the manuscript (no TeX engine needed): undefined \\R keys, missing citations,
unresolved VERIFY entries, word counts."""
import re
from pathlib import Path

M = Path(__file__).resolve().parent
tex = (M / "main.tex").read_text(encoding="utf-8")
nums = (M / "generated" / "numbers.tex").read_text(encoding="utf-8")
bib = (M / "refs.bib").read_text(encoding="utf-8")
defined = set(re.findall(r"rn@(.+?)\\endcsname", nums))
used = set(re.findall(r"\\R\{([^}]+)\}", tex))
print("undefined macros:", sorted(used - defined) or "none")
keys = set(re.findall(r"@\w+\{([^,]+),", bib))
cited = set(k.strip() for c in re.findall(r"\\cite[pt]?\{([^}]+)\}", tex) for k in c.split(","))
for t in (M / "generated").glob("tab_*.tex"):
    cited |= set(k.strip() for c in re.findall(r"\\cite[pt]?\{([^}]+)\}", t.read_text(encoding="utf-8")) for k in c.split(","))
print("cited but missing in bib:", sorted(cited - keys) or "none")
print("in bib but never cited:", sorted(keys - cited) or "none")
ver = re.findall(r"@\w+\{([^,]+),[^@]*?VERIFY", bib, flags=re.S)
print("bib entries flagged VERIFY:", ver)
abstract = (re.search(r"\\begin\{abstract\}(.+?)\\end\{abstract\}", tex, re.S) or re.search(r"\\abstract\{(.+?)\}\s*\\keywords", tex, re.S)).group(1)


def words(s):
    s = re.sub(r"\\R\{[^}]+\}", " 0.00 ", s)
    s = re.sub(r"\\(cite|ref|label|input|includegraphics|url)\*?(\[[^]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"%.*", "", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
    s = re.sub(r"[{}$\\~]", " ", s)
    return len([w for w in s.split() if re.search(r"[A-Za-z0-9]", w)])


body = tex.split(r"\maketitle")[1].split(r"\bibliography{")[0]
print("abstract words:", words(abstract))
print("body words (incl. captions, excl. tables/refs):", words(body))
