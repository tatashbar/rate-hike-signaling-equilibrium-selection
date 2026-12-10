# A = (mid DT~(xc) - I)^-1 at a given centre (var_enc point Jacobian, S steps), and the point contraction kappa(xc).
# Usage: RHO=.. F=.. python3 kc2_Ax.py xc.npy S out.npy
import sys,os,time,numpy as np
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__))   # code/dgt1/semidisc; imports from here, ../ (code/dgt1) and ../../project
sys.path[:0]=[HERE,_os.path.join(HERE,'..'),_os.path.join(HERE,'..','..','project')]
def _in(fn):
    """Input file: looked up in this folder, then in code/dgt1, then as given."""
    for d in (HERE,_os.path.join(HERE,'..')):
        if _os.path.exists(_os.path.join(d,fn)): return _os.path.join(d,fn)
    return fn
def _out(fn): return _os.path.join(HERE,fn)   # outputs go to this folder
from fractions import Fraction as Fr
from r13_ia import IA
from r13_solve import qof
from node_disc import NodeDisc
from var_enc import VarEnc
F=float(os.environ.get('F','1.08')); RHO=float(os.environ.get('RHO','0.5'))
M=NodeDisc(rho=Fr(RHO).limit_denominator(100),q=qof(RHO,F),Np=31,K=321,Na=643); x=np.load(_in(sys.argv[1])); S=int(sys.argv[2]); I=np.eye(62)
t=time.time(); DT,info=VarEnc(M,x,0.0).run_jac(S,verbose=False); A=np.linalg.inv(0.5*(DT.lo+DT.hi)-I); np.save(_out(sys.argv[3]),A)
DTm=IA(DT.lo-I,DT.hi-I); lo=np.zeros((62,62)); hi=np.zeros((62,62))
for i in range(62):
    row=(IA(A[i][:,None],A[i][:,None])*DTm).sum(0); lo[i]=row.lo; hi[i]=row.hi
C=np.maximum(np.abs(I-hi),np.abs(I-lo))
print('S',S,'normA',np.abs(A).sum(1).max(),'kappa point',C.sum(1).max(),'max width DT',(DT.hi-DT.lo).max(),round(time.time()-t),'s',flush=True)
