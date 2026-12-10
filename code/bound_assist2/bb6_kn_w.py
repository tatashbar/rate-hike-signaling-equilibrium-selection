# bb6: rigorous ||(I-DT_N)^{-1}|| in the weighted norm max(||Pi||, w||X||), same method as code/r15_kn.py
# (||J^-1|| <= ||A||/(1-||I-AJ(X)||)), weights w given on the command line. w = 1/4, 1/8 ... are exact in binary.
# Usage: python3 bb6_kn_w.py Np K xfile r0 w1 [w2 ...]
import sys,json; sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project'))
import numpy as np
from r13_ia import IA,_up,_dn
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import mr_mat
from fractions import Fraction as Fr
eps=np.finfo(float).eps
Np=int(sys.argv[1]); K=int(sys.argv[2]); x=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project','')+''+sys.argv[3]); r0=float(sys.argv[4]); ws=[float(a) for a in sys.argv[5:]]
M=Disc(rho=Fr('0.5'),q=qof(0.5,0.1),Np=Np,K=K,Na=2*K+1); n=M.n; N=len(x)
F0,J0,_=M.F(IA.c(x),box=True); A=np.linalg.inv(J0.mid)
X=IA(x-r0,x+r0); _,JX,_=M.F(X,box=True); AJ=mr_mat(A,JX)
Id=np.eye(N); aB=np.maximum(np.abs(_dn(Id-AJ.hi)),np.abs(_up(Id-AJ.lo)))
res=[]
for w in ws:
    s=np.ones(N); s[n:]=w; si=np.ones(N); si[n:]=1.0/w
    facu=_up(np.outer(s,si)*(1+4*eps))
    nB=float(_up((_up(aB*facu)).sum(1).max()*(1+(N+2)*eps)))
    nA=float(_up((_up(np.abs(A)*facu)).sum(1).max()*(1+(N+2)*eps)))
    # alpha = ||I + DT_N|| style quantity is not needed here; report the rigorous inverse bound
    o=dict(grid='%d/%d'%(Np,K),r=r0,w=w,normA=nA,normIminusAJ=nB,bound=float(_up(nA/_dn(1.0-nB))) if nB<1 else None)
    res.append(o); print(json.dumps(o),flush=True)
json.dump(res,open('bb6_kn_%d_%d.json'%(Np,K),'w'),indent=1)
