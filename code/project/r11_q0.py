# Round 11: local argument at q=0. Jacobian of F = T - I at the trivial fixed point (Pi,X)=(0,0), q=0, and at small q.
import numpy as np, sys, json
sys.path.insert(0,'.')
from multiprocessing import Pool
from r6_dyn import Model
from r7_anderson import anderson
from r9_fold import jac_svals
def job(args):
    rho,q=args; M=Model(rho,q,1.0,Np=31,Nm=201); n=len(M.pg)
    x=np.zeros(2*n)
    if q>0: x,it,res=anderson(M,x,tol=1e-10,maxit=150)
    else: res=float(np.abs(np.concatenate(M.update(x[:n],x[n:]))).max())
    smin,smax,rad,top=jac_svals(M,x)
    rec=dict(rho=rho,q=q,res=float(res),smin=smin,smax=smax,specrad_DT=rad,top=[[z.real,z.imag] for z in top])
    print(json.dumps(rec),flush=True); return rec
if __name__=='__main__':
    with Pool(4) as p: out=p.map(job,[(0.5,0.0),(0.5,0.05),(0.5,0.2),(0.7,0.0)],chunksize=1)
    json.dump(out,open('r11_q0_results.json','w'))
