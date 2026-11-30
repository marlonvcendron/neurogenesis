# lualatex exits on unsupported locales (e.g. pt_BR without locale data)
export LC_ALL=C.UTF-8
BASE=${1:-5d0e8f5}
PREAMBLE=scripts/diff-preamble.tex

# make_diff NAME OLD_PATH_AT_BASE [NEW_FILE]; the article is compared with the submission copy (same author line as
# the submitted version)
make_diff() {
  git show "$BASE:$2" > "$1-old.tex" || return 1
  latexdiff --preamble="$PREAMBLE" --math-markup=whole "$1-old.tex" "${3:-$1.tex}" > "$1-diff.tex"
  # Line numbers, so the response letter can point to each change
  if grep -q '^\\documentclass\[.*\]{sn-jnl}' "$1-diff.tex"; then
    sed -i 's/^\\documentclass\[/\\documentclass[lineno,/' "$1-diff.tex"
  else
    sed -i '0,/^\\begin{document}/s//\\usepackage{lineno}\n\\begin{document}\n\\linenumbers/' "$1-diff.tex"
  fi
  BSTINPUTS=./bst: latexmk -lualatex -interaction=nonstopmode -output-directory=build "$1-diff.tex" -f
  mv "build/$1-diff.pdf" ./
  latexmk -C -output-directory=build "$1-diff.tex"
  rm -f "$1-old.tex" "$1-diff.tex" "build/$1-diff.bbl"
}

make_diff sn-article paper-submission/sn-article.tex ../paper-submission/sn-article.tex
make_diff online-resource-1 paper/online-resource-1.tex
