#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
report_python=${REPORT_PYTHON:-python}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export MPLCONFIGDIR=${MPLCONFIGDIR:-"$scratch/matplotlib"}

"$report_python" report/migration_figures.py
"$report_python" report/tables.py > "$scratch/original.md"
"$report_python" report/integrated_tables.py > "$scratch/cycle22.md"
"$report_python" report/migration_tables.py > "$scratch/cycle23.md"

pandoc report/MIGRATION-REPORT.md report/INTEGRATED-REPORT.md report/REPORT.md \
    "$scratch/original.md" "$scratch/cycle22.md" "$scratch/cycle23.md" \
    --from=markdown+tex_math_single_backslash+raw_tex --pdf-engine=xelatex --resource-path=.:report \
    --include-in-header=report/resources/header.tex --include-before-body=report/resources/migration-cover.tex \
    --toc --toc-depth=1 --number-sections \
    -V documentclass=article -V fontsize=10pt -V papersize=a4 \
    -V geometry:margin=20mm -V geometry:headsep=5mm \
    -V mainfont='DejaVu Serif' -V sansfont='DejaVu Sans' \
    -V monofont='DejaVu Sans Mono' -V mathfont='Latin Modern Math' \
    -V colorlinks=true -o "$scratch/report.pdf"
mv "$scratch/report.pdf" report/Creation-Construction-Cycle-23-PRIME.pdf
cp report/Creation-Construction-Cycle-23-PRIME.pdf website/assets/prime-migration-report.pdf
