# Manuscript (draft for Applied Intelligence)

1. Regenerate numbers, tables and figures from `results/*.csv`:
   `.venv\Scripts\python manuscript\make_numbers.py`
2. Static checks (undefined numbers, missing citations, VERIFY entries, word count):
   `.venv\Scripts\python manuscript\check_manuscript.py`
3. Compile (needs a TeX distribution, e.g. MiKTeX or TeX Live; none is installed on the build machine):
   `pdflatex main && bibtex main && pdflatex main && pdflatex main` from this folder.

All numbers in `main.tex` come from `generated/numbers.tex` via `\R{key}`; an undefined key prints `??key??` in bold.
The draft uses `article`; to move to the Springer Nature template use `\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}`.
Bib entries containing `VERIFY` must be checked against the publisher record before submission.
