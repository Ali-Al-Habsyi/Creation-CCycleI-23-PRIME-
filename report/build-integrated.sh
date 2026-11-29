#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
report_python=${REPORT_PYTHON:-python}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export MPLCONFIGDIR=${MPLCONFIGDIR:-"$scratch/matplotlib"}

"$report_python" report/integrated_figures.py
"$report_python" report/tables.py > "$scratch/original-tables.md"
"$report_python" report/integrated_tables.py > "$scratch/integrated-tables.md"

pandoc report/INTEGRATED-REPORT.md report/REPORT.md "$scratch/original-tables.md" "$scratch/integrated-tables.md" \
    --from=markdown+tex_math_single_backslash+raw_tex \
    --pdf-engine=xelatex --resource-path=.:report \
    --include-in-header=report/resources/header.tex \
    --include-before-body=report/resources/integrated-cover.tex \
    --toc --toc-depth=1 --number-sections \
    -V documentclass=article -V fontsize=10pt -V papersize=a4 \
    -V geometry:margin=20mm -V geometry:headsep=5mm \
    -V mainfont='DejaVu Serif' -V sansfont='DejaVu Sans' \
    -V monofont='DejaVu Sans Mono' -V mathfont='Latin Modern Math' \
    -V colorlinks=true -o "$scratch/report.pdf"
mv "$scratch/report.pdf" report/Creation-Construction-Cycle-22-PRIME.pdf
cp report/Creation-Construction-Cycle-22-PRIME.pdf website/assets/prime-integrated-report.pdf
