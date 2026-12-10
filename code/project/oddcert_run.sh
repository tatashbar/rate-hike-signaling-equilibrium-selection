#!/bin/sh
# Odd/even blocks of DT_N at the 19 certified fixed points of M_N (companion, paragraph "Symmetry and the two blocks").
# Run from code/project/.  Writes oc2_*.json (oddcert2.py) and even_*.json (oc_even.py); logs oddcert2.log, oc_even.log.
cd "$(dirname "$0")"
for rho in 0.5 0.7 0.9; do for f in 0.1 0.4 0.7 0.95; do
 r=$(python3 -I -c "import json;d=[x for x in json.load(open('r14_recert_$rho.json')) if abs(x['f']-$f)<1e-9][0];print(d['r'])")
 python3 -I oddcert2.py batch $rho $f $r >> oddcert2.log 2>&1
done; done
for a in "0.5 1.03 31 41" "0.5 1.05 31 41" "0.5 1.08 31 41" "0.7 1.17 31 41" "0.5 1.05 61 81" "0.5 1.08 61 81" "0.7 1.17 61 81"; do
 set -- $a; python3 -I oddcert2.py node $1 $2 1e-10 $3 $4 >> oddcert2.log 2>&1
done
python3 -I oc_even.py batch 0.5 0.7 1e-10 >> oc_even.log 2>&1
python3 -I oc_even.py batch 0.5 0.95 1e-10 >> oc_even.log 2>&1
for a in "0.5 1.03 31 41" "0.5 1.05 31 41" "0.5 1.08 31 41" "0.5 1.05 61 81" "0.5 1.08 61 81"; do
 set -- $a; python3 -I oc_even.py node $1 $2 1e-10 $3 $4 >> oc_even.log 2>&1
done
