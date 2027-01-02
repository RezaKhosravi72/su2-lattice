#!/bin/sh
# Schematics: LaTeX -> figures/<name>.png
cd "$(dirname "$0")" || exit 1
for name in staples three_moves checkerboard lattice_and_bayes; do
    tectonic -X compile "$name.tex" && pdftoppm -r 220 -png -singlefile "$name.pdf" "../$name" && rm "$name.pdf"
done
