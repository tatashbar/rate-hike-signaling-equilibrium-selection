#!/bin/sh
# Runs the one-sided-floor solver on the cases in cases.txt (n1 n2 rho kappa sigma a q MODE phi), one at a time (each uses 4 processes).
cd "$(dirname "$0")"; HERE=$(pwd)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
while read n1 n2 rho kap sig a q mode phi; do
  [ -z "$n1" ] && continue
  echo "== $n1 $n2 $rho $kap $sig $a $q $mode $phi" 
  (cd /tmp && timeout 3600 python3 -I "$HERE/onesided.py" $n1 $n2 $rho $kap $sig $a $q $mode $phi) > "logs/run_${n1}_${n2}_${rho}_${q}_${mode}_${phi}.log" 2>&1
  tail -1 "logs/run_${n1}_${n2}_${rho}_${q}_${mode}_${phi}.log"
done < "${1:-cases.txt}"
