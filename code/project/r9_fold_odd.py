# Round 15: the leading eigenvalue of DT in r9_fold.py, split by parity. The equilibria are odd,
# (Pi,X)(-p) = -(Pi,X)(p), and DT commutes with the reflection v -> -v(-p) at an odd fixed point,
# so DT splits into its action on odd and on even perturbations. Same model, grid and solver as r9_fold.py.
import numpy as np, sys, json, time
sys.path.insert(0,'.')
from multiprocessing import Pool
from r6_dyn import Model
from r2_qcurve import qstar
from r3_qM import qM
from r7_anderson import anderson
def split(J,n):
    R=np.zeros((2*n,2*n))
    for b in (0,n):
        for i in range(n): R[b+i,b+n-1-i]=1
    bases=[]
    for P in ((np.eye(2*n)-R)/2,(np.eye(2*n)+R)/2):
        U=np.linalg.svd(P)[0]; bases.append(U[:,:int(round(np.trace(P)))])
    Bo,Be=bases; Jo=Bo.T@J@Bo; Je=Be.T@J@Be
    leak=max(np.abs(Be.T@J@Bo).max(),np.abs(Bo.T@J@Be).max())/np.abs(J).max()
    sr=lambda A: float(np.abs(np.linalg.eigvals(A)).max())
    smin=lambda A: float(np.linalg.svd(np.eye(len(A))-A,compute_uv=False).min())
    return dict(specrad_all=sr(J),specrad_odd=sr(Jo),specrad_even=sr(Je),
                smin_IminusDT_all=smin(J),smin_IminusDT_odd=smin(Jo),smin_IminusDT_even=smin(Je),leak_odd_even=float(leak))
def job(case):
    rho,a,f=case; qs=qstar(0.5,0.99,0.1,1.0,rho); qm=qM(0.5,0.99,0.1,1.0,rho,a)[0]
    t=time.time(); q=qm+f*(qs-qm); M=Model(rho,q,a,Np=31,Nm=201); n=len(M.pg)
    x,it,res=anderson(M,np.zeros(2*n),tol=1e-9,maxit=150)
    F=lambda v: np.concatenate(M.update(v[:n],v[n:])); h=1e-6*max(np.abs(x).max(),1e-3); J=np.zeros((2*n,2*n))
    for j in range(2*n):
        e=np.zeros(2*n); e[j]=h; J[:,j]=(F(x+e)-F(x-e))/(2*h)
    xf=np.concatenate([x[:n][::-1],x[n:][::-1]])
    rec=dict(rho=rho,a=a,f=f,q=q,res=float(res),asym=float(np.abs(x+xf).max()),**split(J,n),secs=time.time()-t)
    print(json.dumps(rec),flush=True); return rec
if __name__=='__main__':
    cases=[(0.5,1.0,f) for f in (0.7,1.0,1.005,1.01)]
    with Pool(4) as p: res=p.map(job,cases,chunksize=1)
    json.dump(res,open('r9_fold_odd_results.json','w'))
