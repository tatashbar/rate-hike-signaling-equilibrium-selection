#!/bin/sh
# usage: sh runpts.sh RHO KAP SIG A_NUM A_DEN INIT NAME [N2]   (runs solve, krawczyk, readoff at J16 K40; N2 = number of uniforms in nu, default 2)
export MN_RHO=$1 MN_KAP=$2 MN_SIG=$3 MN_N2=${8:-}
python3 -I solve.py 16 40 $4 $5 $6 > pt_$7.out 2>&1 && python3 -I krawczyk.py 16 40 $4 $5 >> pt_$7.out 2>&1 && python3 -I readoff.py 16 40 $4 $5 >> pt_$7.out 2>&1
echo EXIT $? >> pt_$7.out
