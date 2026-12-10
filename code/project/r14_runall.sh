#!/bin/bash
# round 14: continuum-defect enclosures at S=1000, g=2
cd "$(dirname "$0")"
if [ "$1" == grids ]; then
  for gk in "32 40" "32 80" "48 60" "64 40" "64 80"; do set -- $gk; python3 r14_enc.py 0.5 0.1 r13_x_$1_$2.npy $1 $2 1000 2; done
else
  for f in 0.1 0.4 0.7 0.95; do python3 r14_enc.py $1 $f r14_x_$1_$f.npy 32 40 1000 2; done
fi
