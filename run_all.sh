#!/usr/bin/env bash
# Runs the complete thesis pipeline in the right order.
#   bash run_all.sh            full settings (about 30 core-hours; set JOBS to the number of cores)
#   bash run_all.sh --quick    smoke test: seed 42 only, few surrogates and permutations (about 1.5 h)
# On Windows, run it from Git Bash, or type the commands below one by one in a terminal.
set -euo pipefail
JOBS="${JOBS:-4}"
QUICK=""
[ "${1:-}" = "--quick" ] && QUICK="--quick"
cd "$(dirname "$0")"

echo "== 1. networks (R): glasso + StARS, seeds 42 and 1-9, covariate-adjusted networks, toxic units"
(cd networks && Rscript 01_networks.R $QUICK)

echo "== 2. Leiden reference partitions"
(cd networks && python 01b_partitions_leiden.py)

echo "== 3. all network analyses (lenses, surrogate nulls, robustness, topology, gradient)"
(cd networks && python 02_analyses.py --jobs "$JOBS" $QUICK)

echo "== 4. mixture risk"
(cd mixture_risk && python analysis.py && python ecotox_extensions.py && python multiendpoint.py)

echo "== 5. figures"
(cd networks && python 04_extra_figures.py && python 05_fig_source_fate_v2.py \
              && python 06_fig_degree_by_route.py && python 03_figures.py)

echo "Done. Thesis figures: networks/outputs/figures_thesis/  Tables: networks/outputs/, mixture_risk/results/"
