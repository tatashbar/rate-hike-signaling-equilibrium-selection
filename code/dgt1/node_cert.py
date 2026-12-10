# Newton solve of M_N with node play, then r13's Krawczyk test.  Usage: python3 node_cert.py f Np K [r]
import sys,json,time,os,numpy as np
sys.path.insert(0,'../project'); sys.path.insert(0,'.')
from r13_ia import IA,Dual
from r13_solve import qof
from r13_krawczyk import krawczyk, read_off
from node_disc import NodeDisc
from dgt1_dyn import ModelD
f=float(sys.argv[1]); Np=int(sys.argv[2]); K=int(sys.argv[3]); r0=float(sys.argv[4]) if len(sys.argv)>4 else 1e-9
rho=float(sys.argv[5]) if len(sys.argv)>5 else 0.5
from fractions import Fraction as Fr
q=qof(rho,f); GA=int(os.environ.get('GA','1')); tag='' if GA==1 else '_g%d'%GA
M=NodeDisc(rho=Fr(rho).limit_denominator(100),q=q,Np=Np,K=K,Na=2*K+1,ga=GA)
Md=ModelD(rho,float(q),1.0,Np=31,Nm=201); x0=np.load('x_%g_1_%g.npy'%(rho,f)); n0=len(Md.pg)
pc=M.pc.mid; x=np.concatenate([np.interp(pc,Md.pg,x0[:n0]),np.interp(pc,Md.pg,x0[n0:])])
import os
init=os.environ.get('INIT')
if init: x=np.load(init)
def Fm(x):
    Fv,J,k=M.F(IA.c(x)); return Fv.mid,J.mid,k
r,Jm,k=Fm(x)
for i in range(30):
    print(' newton',i,'|F|=%.2e'%abs(r).max(),''.join(c[0] for c in k),flush=True)
    if abs(r).max()<1e-14: break
    d=np.linalg.solve(Jm,r); t=1.0
    for _ in range(20):
        try:
            r2,J2,k2=Fm(x-t*d)
            if abs(r2).max()<abs(r).max()*(1-0.1*t) or abs(r2).max()<1e-14: break
        except ValueError: pass
        t*=0.5
    else: raise ValueError('line search failed')
    x=x-t*d; r,Jm,k=r2,J2,k2
np.save('nodeN_x_%g_%g_%d_%d%s.npy'%(rho,f,Np,K,tag),x)
print('node info',json.dumps({str(k_):v for k_,v in getattr(M,'node_info',{}).items()}),flush=True)
print('node lambda range',{str(k_):v for k_,v in getattr(M,'node_lam',{}).items()},flush=True)
rr=np.full(len(x),r0)
ok,lhs,FX,kinds,secs,res,aB=krawczyk(M,x,rr)
out=dict(ga=GA,rho=rho,f=f,q=float(q),Np=Np,K=K,r=r0,ok=ok,ratio=float((lhs/rr).max()),normB=float(aB.sum(1).max()),residual=res,secs=round(secs),kinds=''.join(c[0] for c in kinds),
         node_info={str(k_):v for k_,v in M.node_info.items()},node_lam={str(k_):v for k_,v in M.node_lam.items()})
print('Krawczyk',json.dumps(out),flush=True)
if ok:
    X=IA(x-rr,x+rr); ro=read_off(M,X); out.update(ro); print(json.dumps(ro),flush=True)
json.dump(out,open('nodeN_kraw_%g_%g_%d_%d%s.json'%(rho,f,Np,K,tag),'w'),indent=1)
