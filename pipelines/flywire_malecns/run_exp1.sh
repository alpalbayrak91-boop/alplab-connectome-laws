#!/usr/bin/env bash
set -euo pipefail
cd /var/tmp/dimorphic_aday2
g++ -O3 -march=native -fopenmp cpp_dimorphic_1000perm.cpp -o cpp_dimorphic_1000perm
/var/tmp/dimorphic_aday2/.venv2/bin/python exp1_flywire_dimorphic_prep.py > exp1.log 2>&1
OMP_NUM_THREADS=12 ./cpp_dimorphic_1000perm 1000 >> exp1.log 2>&1
echo 'ALL_EXP1_DONE' >> exp1.log
