BASE=${1:-5d0e8f5}
PREAMBLE=scripts/diff-preamble.tex

make_diff() {
  git show "$BASE:$2" > "$1-old.tex" || return 1
  latexdiff --preamble="$PREAMBLE" --math-markup=whole "$1-old.tex" "$1.tex" > "$1-diff.tex"
  BSTINPUTS=./bst: latexmk -lualatex -interaction=nonstopmode -output-directory=build "$1-diff.tex" -f
  mv "build/$1-diff.pdf" ./
  latexmk -C -output-directory=build "$1-diff.tex"
  rm -f "$1-old.tex" "$1-diff.tex" "build/$1-diff.bbl"
}

make_diff sn-article paper-submission/sn-article.tex
make_diff online-resource-1 paper/online-resource-1.tex
