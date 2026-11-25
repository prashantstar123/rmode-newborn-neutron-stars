#!/bin/bash
# Full pipeline, every step single-threaded, in dependency order:
#   self-tests -> cold tables -> hot core tables (+ _dj) -> envelope tables (+ _he_dj) -> HS(DD2) check
#   -> residuals of the reference states -> T -> 0 limit of the hot solver -> row-by-row comparison with the Python
#   reference tables -> markdown tables for the report.
# usage: scripts/run_all.sh /path/to/hsdd2.h5      (JULIA, PYTHON override the interpreters)
# The comparison steps need the Python tables built first (../README.md: rebuild of the EOS tables).
set -euo pipefail
cd "$(dirname "$0")/.."
H5="$1"
export JULIA_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J="${JULIA:-julia} --project=. --startup-file=no"
P="${PYTHON:-python3}"
step() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
step selftest;            $J scripts/selftest.jl
step build_cold;          $J scripts/build_cold.jl
step build_hot;           $J scripts/build_hot.jl S1 S2 S3
step build_envelope;      $J scripts/build_envelope.jl "$H5" S1 S2 S3
step check_hsdd2;         $J scripts/check_hsdd2.jl "$H5"
step reference_residuals; $J scripts/reference_residuals.jl
step cold_limit;          $J scripts/cold_limit.jl
step compare;             $P -I compare/compare_tables.py
step report_tables;       $P -I compare/make_report_tables.py > /dev/null
step done
