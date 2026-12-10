"""Krawczyk test for M'_N (mn13.py) around the float solution saved by solve.py.  python3 -I krawczyk.py J K a_num a_den [r]
Adapted from research/signaling-hikes/code/r13_krawczyk.py (mr_mat and the test are the same)."""
import sys, time, json, numpy as np
import os; HERE=os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode=True; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
from ia import IA, _up, _dn
from mn13 import Model, envpar, envtag
eps=np.finfo(float).eps
def mr_mat(A,B):
    Bm=B.mid; Br=_up(_up((B.hi-B.lo)*0.5)+eps*np.abs(Bm))
    C=A@Bm; k=A.shape[1]; aA=np.abs(A); g=1.0+(k+4)*eps
    err=_up((aA@Br)*g+(k+2)*eps*(aA@np.abs(Bm))*g+1e-300)
    return IA(_dn(C-err),_up(C+err))
J,K=int(sys.argv[1]),int(sys.argv[2]); a=Fr(int(sys.argv[3]),int(sys.argv[4])); r0=float(sys.argv[5]) if len(sys.argv)>5 else 1e-9
tag='J%d_K%d_a%d_%d'%(J,K,a.numerator,a.denominator)+envtag()
M=Model(a=a,J=J,K=K,**envpar()); x=np.load(os.path.join(HERE,'x_%s.npy')%tag); n=len(x); r=np.full(n,r0)
t=time.time()
F0,J0,_=M.F(IA.c(x),xmid=x); A=np.linalg.inv(J0.mid)
X=IA(_dn(x-r),_up(x+r)); FX,JX,info=M.F(X,xmid=x)
AF=mr_mat(A,F0); AJ=mr_mat(A,JX); Id=np.eye(n)
B=IA(_dn(Id-AJ.hi),_up(Id-AJ.lo)); aB=np.maximum(np.abs(B.lo),np.abs(B.hi))
Br=_up(aB@r*(1+(n+2)*eps)+1e-300)
lhs=_up(np.maximum(np.abs(AF.lo),np.abs(AF.hi))+Br); ok=bool(np.all(lhs<r))
pj=np.array([float(M.dp_f*j) for j in range(1,J+1)])
res=dict(tag=tag,J=J,K=K,a=str(a),r=r0,pass_=ok,max_lhs_over_r=float((lhs/r).max()),norm_I_AJ=float(aB.sum(1).max()),
         residual=float(np.abs(F0.mid).max()),secs=time.time()-t,
         kinds=''.join(i['kind'][0] for i in info),
         v_lo=min(i['vmin'] for i in info),v_hi=max(i['vmax'] for i in info),vband=float(M.vmax.lo),
         Dl_lo=min(i['Dl_lo'] for i in info),Dl_hi=max(i['Dl_hi'] for i in info),
         Pi_over_p=list(np.round(x[:J]/pj,6)),X_over_p=list(np.round(x[J:]/pj,6)))
print(json.dumps(res,indent=1)); json.dump(res,open(os.path.join(HERE,'kraw_%s.json')%tag,'w'),indent=1)
