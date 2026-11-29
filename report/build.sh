#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
report_python=${REPORT_PYTHON:-python}
report_output=${1:-report/Creation-Construction-Cycle-PRIME.pdf}

for dependency in pandoc xelatex; do
    if ! command -v "$dependency" > /dev/null; then
        printf 'The report build requires %s.\n' "$dependency" >&2
        exit 1
    fi
done

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export MPLCONFIGDIR=${MPLCONFIGDIR:-"$scratch/matplotlib"}
"$report_python" report/figures.py
"$report_python" report/tables.py > "$scratch/appendix.md"
mkdir -p "$(dirname "$report_output")"

pandoc report/REPORT.md "$scratch/appendix.md" \
    --from=markdown+tex_math_single_backslash+raw_tex \
    --pdf-engine=xelatex --resource-path=.:report \
    --include-in-header=report/resources/header.tex \
    --include-before-body=report/resources/cover.tex \
    --toc --toc-depth=1 --number-sections \
    -V documentclass=article -V fontsize=10pt -V papersize=a4 \
    -V geometry:margin=20mm -V geometry:headsep=5mm \
    -V mainfont='DejaVu Serif' -V sansfont='DejaVu Sans' \
    -V monofont='DejaVu Sans Mono' -V mathfont='Latin Modern Math' \
    -V colorlinks=true -o "$scratch/report.pdf"
mv "$scratch/report.pdf" "$report_output"
