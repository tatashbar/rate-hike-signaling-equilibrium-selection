# Round 9: is the stall past q-hat_D a fold? Smallest singular value of I - DT along the continuation in f.
import numpy as np, sys, json, time
sys.path.insert(0,'.')
from multiprocessing import Pool
from r6_dyn import Model
from r2_qcurve import qstar
from r3_qM import qM
from r7_anderson import anderson
def jac_svals(M,x,h=1e-6):
    n=len(M.pg); F=lambda v: np.concatenate(M.update(v[:n],v[n:]))-v
    f0=F(x); J=np.zeros((2*n,2*n))
    for j in range(2*n):
        e=np.zeros(2*n); e[j]=h; J[:,j]=(F(x+e)-F(x-e))/(2*h)
    sv=np.linalg.svd(J,compute_uv=False); ev=np.linalg.eigvals(J+np.eye(2*n))  # eigenvalues of DT
    return sv.min(), sv.max(), np.abs(ev).max(), sorted(ev,key=lambda z:-abs(z))[:3]
def job(case):
    rho,a,fs=case; qs=qstar(0.5,0.99,0.1,1.0,rho); qm=qM(0.5,0.99,0.1,1.0,rho,a)[0]; x=None; out=[]
    for f in fs:
        q=qm+f*(qs-qm); M=Model(rho,q,a,Np=31,Nm=201); n=len(M.pg)
        x,it,res=anderson(M,np.zeros(2*n) if x is None else x,tol=1e-9,maxit=120)
        smin,smax,rad,top=jac_svals(M,x)
        rec=dict(rho=rho,a=a,f=f,q=q,res=res,smin=smin,smax=smax,specrad_DT=rad,top_eigs_DT=[[z.real,z.imag] for z in top])
        print(json.dumps(rec),flush=True); out.append(rec)
    return out
if __name__=='__main__':
    cases=[(0.7,1.0,[1.0,1.06]),(0.7,1.0,[1.10,1.12]),(0.5,1.0,[0.7,1.0]),(0.5,1.0,[1.005,1.01,1.015])]
    with Pool(4) as p: res=p.map(job,cases,chunksize=1)
    json.dump(res,open('r9_fold_results.json','w'))
