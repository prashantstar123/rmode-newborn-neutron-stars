#!/bin/bash
# Rebuilds the EOS tables of the paper with the codes of this folder and compares them with paper_tables/ (compare_rebuilt.py).
# Python >= 3.10 with numpy, scipy and h5py. The hot envelope needs the public HS(DD2) table: set HSDD2_H5=/path/to/hsdd2.h5, or
# dd2_hot/get_hsdd2.sh downloads it (333 MB). A few minutes on one core.
#   PYTHON=/path/to/python   interpreter (default python3)
set -e; cd "$(dirname "$0")"; PY=${PYTHON:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run(){ echo "== $*"; "$@"; }
(cd dd2_cold && run $PY build_tables.py leptons=emu only=DD2_N_emu,DD2_NY_emu,DD2_NYD_emu && run $PY build_refined.py DD2_N_emu DD2_NY_emu DD2_NYD_emu)
(cd apr4 && run $PY build_apr4_table.py)
cd dd2_hot
if [ -z "${HSDD2_H5:-}" ]; then [ -f hsdd2/hsdd2.h5 ] || ./get_hsdd2.sh; export HSDD2_H5=$PWD/hsdd2/hsdd2.h5; fi
for s in S1 S2 S3; do run $PY build_hot.py N $s; done
run $PY make_dummyjoin_hot.py DD2_N_emu_S1 DD2_N_emu_S2 DD2_N_emu_S3
run $PY compare_hsdd2_h5.py "$HSDD2_H5"
for s in S1 S2 S3; do run $PY build_hot_env.py $s; done
run $PY make_dummyjoin_hot.py DD2_N_emu_S1_he DD2_N_emu_S2_he DD2_N_emu_S3_he
cd ..
run $PY compare_rebuilt.py
