# Float Newton (chord) iteration for the fixed point of T~ using midpoints of the second-order enclosure (enc2) at S steps.
# Usage: RHO=.. F=.. X0=start.npy python3 kc2_newton2.py S its   (A from kc2_A_{rho}_{f}.npy); writes kc2n2_x{it}_{rho}_{f}.npy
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
from r13_solve import qof
from node_disc import NodeDisc
from enc2 import Enc2
F=float(os.environ['F']); RHO=float(os.environ['RHO'])
M=NodeDisc(rho=Fr(RHO).limit_denominator(100),q=qof(RHO,F),Np=31,K=321,Na=643); A=np.load(_in('kc2_A_%g_%g.npy'%(RHO,F)))
S=int(sys.argv[1]); its=int(sys.argv[2]); x=np.load(_in(os.environ['X0']))
for it in range(its):
    t=time.time(); R=Enc2(M,x).run2(S,3,True); v=lambda a: 0.5*(a.lo+a.hi); w=lambda a: (a.hi-a.lo).max()
    d=np.concatenate([v(R['dP']),v(R['dX'])]); step=A@d
    print(it,'|mid d|',np.abs(d).max(),'width',max(w(R['dP']),w(R['dX'])),'|A d|',np.abs(step).max(),round(time.time()-t),'s',flush=True)
    x=x-step; np.save(_out('kc2n2_x%d_%g_%g.npy'%(it+1,RHO,F)),x)
