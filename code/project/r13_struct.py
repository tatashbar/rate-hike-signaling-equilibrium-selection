# Round 13: check that the frozen step counts of M_N are self-consistent at each certified point:
# min over through-zero nodes of the distance of K|m0|/2 (and K(2-|m0|)/2) to the nearest integer.
import sys,json; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
from r13_batch import init
rec=[]
orig=Disc.path_nodes
def pn(s,j,m0bar,kind):
    if kind=='tz':
        a=s.K*abs(m0bar)/2; b=s.K*(2-abs(m0bar))/2
        rec.append(min(abs(a-round(a)),abs(b-round(b))))
    return orig(s,j,m0bar,kind)
Disc.path_nodes=pn
out=[]
for rho in (0.5,0.7,0.9):
    for f in (0.1,0.4,0.7,0.95):
        rr=Fr(str(rho)); M=Disc(rho=rr,q=qof(rho,f),Np=32,K=40,Na=81); x=init(rho,f,32,float(rr/(1-rr)))
        for i in range(10):
            rec.clear(); M.segs={}
            Fv,J,k=M.F(IA.c(x)); r=Fv.mid
            if abs(r).max()<1e-14: break
            x=x-np.linalg.solve(J.mid,r)
        o=dict(rho=rho,f=f,min_int_dist=float(min(rec)) if rec else None); out.append(o); print(o,flush=True)
json.dump(out,open('r13_struct_results.json','w'),indent=1)
