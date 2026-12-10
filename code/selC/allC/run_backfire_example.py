# The backfire-at-the-lower-jump example of Remark rem:selCecon, through the exact D1/D2 test of check_allC.py.
from check_allC import check
B,C,a,y,e=0.98,0.196,5.,0.64,0.0205
r=check(B,C,a,y,e,n=6001)
print({k:r[k] for k in ('in_pool','icv','witness_margin','D1','D2')})
