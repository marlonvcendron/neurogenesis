#!/bin/sh

./scripts/clean.sh

# references.bib = Zotero export (sn-bibliography.bib) + journal-format corrections (bib-overrides.bib)
python3 scripts/make_bib.py || exit 1

BSTINPUTS=./bst: latexmk -pdf -pdflatex="pdflatex" -output-directory=build sn-article.tex -f

mv build/sn-article.pdf ./

BSTINPUTS=./bst: latexmk -pdf -pdflatex="pdflatex" -output-directory=build online-resource-1.tex -f

mv build/online-resource-1.pdf ./

./scripts/clean.sh
