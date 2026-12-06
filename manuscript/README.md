# Manuscript (Applied Intelligence, Springer Nature template)

1. Regenerate numbers, tables and figures from `results/*.csv`:
   `.venv\Scripts\python manuscript\make_numbers.py`
2. Static checks (undefined numbers, missing citations, VERIFY entries, word count):
   `.venv\Scripts\python manuscript\check_manuscript.py`
3. Get the Springer Nature LaTeX template (v3.1, December 2024) from
   https://www.springernature.com/gp/authors/campaigns/latex-author-support and copy `sn-jnl.cls` and
   `bst/sn-mathphys-num.bst` into this folder (they are not redistributed in this repository).
4. Compile (MiKTeX or TeX Live) from this folder:
   `pdflatex main && bibtex main && pdflatex main && pdflatex main`

All numbers in `main.tex` come from `generated/numbers.tex` via `\R{key}`; an undefined key prints `??key??` in bold.
Bib entries containing `VERIFY` must be checked against the publisher record before submission.
