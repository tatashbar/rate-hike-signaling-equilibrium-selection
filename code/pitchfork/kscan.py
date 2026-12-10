import sys,os,json
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
PROJ=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','project'); sys.path.insert(0,PROJ)
import numpy as np
from r13_ia import IA
from r13_krawczyk import krawczyk
from branch import mk,solve,R,N
f=float(sys.argv[1]); x=np.load(os.path.join(HERE,'xodd_%.4f.npy'%f))
M,x,res,_=solve(f,x,freeze_at=x,it=4); x=0.5*(x+R(x)); M=mk(f,x)
FX,_,_=M.F(IA.c(x)); print('FX width max',float((FX.hi-FX.lo).max()),'mid max',float(abs(FX.mid).max()),flush=True)
for r0 in [float(a) for a in sys.argv[2:]]:
    try: ok,lhs,*_=krawczyk(M,x,np.full(N,r0)); print(r0,ok,'lhs/r %.3g'%(lhs.max()/r0),flush=True)
    except Exception as e: print(r0,'err',e,flush=True)
