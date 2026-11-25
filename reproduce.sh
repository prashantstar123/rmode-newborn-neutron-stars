#!/bin/bash
# Regenerates Figures 1-3 and Tables 1-2 of the paper from data/, then compares the fresh files with the shipped ones.
# Run from anywhere: the script works in its own directory. Python >= 3.10 with numpy and matplotlib (versions used: ENVIRONMENT.txt).
#   PYTHON=/path/to/python   interpreter (default python3)
set -e; cd "$(dirname "$0")"
export MPLBACKEND=Agg; PY=${PYTHON:-python3}
if [ ! -d shipped ]; then mkdir shipped; cp -r figs tables shipped/; fi      # keep the shipped files for the comparison at the end
run(){ echo "== $*"; "$@"; }
run $PY code/make_fig1.py
run $PY code/make_fig2.py
run $PY code/make_fig3.py
run $PY code/make_tables.py
echo "== comparison with the shipped files"
$PY code/compare_with_shipped.py shipped
