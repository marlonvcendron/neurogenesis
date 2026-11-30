#!/bin/sh
# Regenerate the flat submission bundle in ../paper-submission from paper/ (run from paper/ after scripts/build.sh).
# The bundle is compiled on its own in a temporary copy, so a missing file fails here rather than at the publisher.

OUT=../paper-submission
set -e

[ -f online-resource-1.pdf ] || { echo "run scripts/build.sh first"; exit 1; }

# Article source; in the submitted version only the first author is the corresponding author
sed 's/^\\author\*\[2, 3\]/\\author[2, 3]/' sn-article.tex > "$OUT/sn-article.tex"
grep -q '^\\author\[2, 3\]' "$OUT/sn-article.tex" || { echo "author line not found"; exit 1; }

# Only the references cited in the article, with the journal-format corrections
python3 scripts/make_bib.py --cited sn-article.tex "$OUT/references.bib"
rm -f "$OUT/sn-bibliography.bib"

cp Fig1.pdf Fig2.pdf Fig3.pdf Fig4.pdf Fig5.pdf bc.png hipp.png ica3.png igc.png mc.png mgc.png pca3.png pp.png \
  sn-jnl.cls bst/sn-basic.bst "$OUT/"
cp online-resource-1.pdf "$OUT/ESM_1.pdf"

# Compile the bundle as uploaded and keep the .bbl and the PDF
TMP=$(mktemp -d)
cp "$OUT"/* "$TMP/"
(cd "$TMP" && latexmk -pdf -interaction=nonstopmode sn-article.tex > build.log 2>&1) || true
if grep -q "undefined" "$TMP/sn-article.log" || [ ! -f "$TMP/sn-article.pdf" ]; then
  grep -i "undefined\|error" "$TMP/sn-article.log" | head
  echo "bundle build failed, see $TMP"
  exit 1
fi
cp "$TMP/sn-article.bbl" "$TMP/sn-article.pdf" "$OUT/"
rm -r "$TMP"

ls "$OUT"
