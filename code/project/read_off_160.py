# Read-off of Theorem E on the 64/160 grid, with the same routine (r13_krawczyk.read_off) used for the other grids.
# Loads the saved r17 fixed point (project/r17_x_64_160.npy, the polished centre r17_kn160.py saves), reruns the
# Krawczyk test at the radius given on the command line, and, if it passes, evaluates read_off on that box.
# Usage (from this folder): python3 -I read_off_160.py [r0 ...]   default r0 = 1e-10 (the radius in thm:E)
import sys,os,json,time
here=os.path.dirname(os.path.abspath(__file__)); os.chdir(here); sys.path.insert(0,'.')
import numpy as np
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import krawczyk,read_off
Np,K=64,160
radii=[float(a) for a in sys.argv[1:]] or [1e-10]
M=Disc(q=qof(0.5,0.1),Np=Np,K=K,Na=2*K+1); x=np.load('r17_x_64_160.npy')
Fv,J,_=M.F(IA.c(x)); print('float residual |F(x)|_inf = %.2e'%abs(Fv.mid).max(),flush=True)
out=[]
for r0 in radii:
    t=time.time(); r=np.full(len(x),r0)
    ok,lhs,FX,kinds,secs,res,aB=krawczyk(M,x,r)
    o=dict(grid='64/160',r=r0,ok=ok,ratio=float((lhs/r).max()),normB=float(aB.sum(1).max()),residual=res,kraw_secs=secs)
    print('Np=%d K=%d r=%.1e: Krawczyk %s  max(lhs/r)=%.3e  ||I-AJ||_inf=%.3e  residual %.1e  (%.0fs)'%(Np,K,r0,'PASS' if ok else 'FAIL',o['ratio'],o['normB'],res,secs),flush=True)
    if ok:
        ro=read_off(M,IA(x-r,x+r)); o.update(ro); o['kinds']=''.join(c[0] for c in kinds)
        print(json.dumps(ro,indent=1),flush=True)
    o['secs']=time.time()-t; out.append(o)
json.dump(out,open(os.path.join(here,'read_off_160.json'),'w'),indent=1)
