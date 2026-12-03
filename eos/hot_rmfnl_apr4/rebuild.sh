#!/bin/bash
# Rebuilds the hot RMF-NL and APR4 tables of this folder, runs the checks of README.md and compares the tables with
# published_tables/ (compare_published.py). Python >= 3.10 with numpy and scipy. About ten minutes on one core.
#   PYTHON=/path/to/python   interpreter (default python3)
#   APR_DRIVER=/path/to/apr_bulk_driver   also run the check against the APR code of Schneider et al. (README.md)
set -e; cd "$(dirname "$0")"; PY=${PYTHON:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run(){ echo "== $*"; "$@"; }
for m in RMFNL APR4; do for s in S1 S2 S3; do run $PY build_hot_nl_apr.py $m $s; done; done
for m in RMFNL APR4; do for s in S1 S2 S3; do run $PY build_hot_env_nl_apr.py $m $s; done; done
run $PY check_cold_rmfnl.py
run $PY compare_hs_rmfnl.py compose_hs_fsg FSU
run $PY compare_hs_rmfnl.py compose_hs_iuf IUFSU
run $PY check_apr.py
if [ -n "${APR_DRIVER:-}" ]; then run $PY compare_apr_schneider.py "$APR_DRIVER"; fi
for s in S1 S2 S3; do
  [ -f ../dd2_hot/tables/DD2_N_emu_$s.npz ] || (cd ../dd2_hot && run $PY build_hot.py N $s)
  run $PY build_hot_env_nl_apr.py DD2 $s
done
run $PY compare_env_dd2_low.py
run $PY compare_published.py
