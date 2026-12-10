import sys,json; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof, init as init05
from r13_batch import init
def segs_at(M,x):
    M.segs={}; M.F(IA.c(x)); return {j:[[t[2] for t in seg] for seg in v] for j,v in M.segs.items()}
out=[]
cases=[(0.5,0.1,Np,K,'r13_x_%d_%d.npy'%(Np,K),'grid') for Np,K in ((32,40),(32,80),(48,60),(64,40),(64,80))]
cases+=[(rho,f,32,40,'r14_x_%s_%s.npy'%(rho,f),'batch') for rho in (0.5,0.7,0.9) for f in (0.1,0.4,0.7,0.95)]
for rho,f,Np,K,xf,kind in cases:
    rr=Fr(str(rho)); M=Disc(rho=rr,q=qof(rho,f),Np=Np,K=K,Na=2*K+1)
    x0=init(rho,f,Np,float(rr/(1-rr))) if kind=='batch' else init05(Np)
    xs=np.load('../project/'+xf)
    a=segs_at(M,x0); b=segs_at(M,xs)
    d={j:(a[j],b[j]) for j in a if a[j]!=b[j]}
    print(kind,rho,f,Np,K,'differing nodes:',d,flush=True)
    out.append(dict(kind=kind,rho=rho,f=f,grid='%d/%d'%(Np,K),diff={str(j):v for j,v in d.items()}))
json.dump(out,open('segdiff.json','w'),indent=1)
