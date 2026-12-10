#!/bin/sh
# Runs every line of batch_all.txt (n1 n2 rho kappa sigma a q) with weight 0.8 on the new iterate and tolerance 1e-8, four at a time.
cd /mnt/project-files/research/signaling-hikes/status-table/nonlinear_r9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cat batch_all.txt | xargs -P 4 -L 1 sh -c 'timeout 4000 python3 -I nlmpbe.py "$0" "$1" "$2" "$3" "$4" "$5" "$6" 0.8 1e-8 > "run_$0_$1_$2_$3_$4_$5_$6.out" 2>&1'
