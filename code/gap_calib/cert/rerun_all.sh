#!/bin/sh
# Re-run every Krawczyk test and NL read-off with the current mn13.py (radii as certified).
# usage: sh rerun_all.sh [1|2|3]  (three parallel parts; output rerun_all_<part>.out)
cd "$(dirname "$0")"
k() { python3 -I krawczyk.py "$@" | grep -E '"tag"|pass_|max_lhs|norm_I'; python3 -I readoff.py $1 $2 $3 $4 | grep -E 'Dl_lo|Dl_hi|Gp_lo|NL_cert'; }
{
case "$1" in
1) k 16 40 10 9 1e-9; k 16 80 10 9 1e-9; k 24 60 10 9 1e-9; k 16 40 18 1 1e-9
   MN_RHO=4/5 MN_KAP=1/10 MN_SIG=1 k 16 40 1 1 1e-9 ;;
2) MN_RHO=4/5 MN_KAP=17/100 MN_SIG=3/10 k 16 40 63 289 1e-9
   MN_RHO=4/5 MN_KAP=3/125 MN_SIG=1/2 k 16 40 3125 591 1e-9
   MN_RHO=7/10 MN_KAP=3/125 MN_SIG=1 k 16 40 3125 591 2.5e-10
   MN_RHO=4/5 MN_KAP=3/1000 MN_SIG=1 k 16 40 500 9 5e-12 ;;
3) MN_N2=4 MN_RHO=4/5 MN_KAP=1/10 MN_SIG=1 k 16 40 18 1 1e-9
   MN_N2=4 MN_RHO=4/5 MN_KAP=3/125 MN_SIG=1 k 16 40 125 18 1e-10
   MN_N2=4 MN_RHO=4/5 MN_KAP=3/1000 MN_SIG=3/10 k 16 40 31000 9 5e-12 ;;
esac
echo DONE
} > rerun_all_$1.out 2>&1
