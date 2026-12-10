# Round 8: map the breaking point above q*: warm-started Anderson continuation in f (q = q_M + f(q* - q_M)).
# Tracks max D_l (slope-test line, D_l = 1) and min(r' - H') (actual backfire line, < 0).
import numpy as np, sys, json, time
sys.path.insert(0,'.')
from multiprocessing import Pool
from r6_dyn import Model
from r2_qcurve import qstar
from r3_qM import qM
from r7_anderson import anderson
def job(case):
    rho,a=case; qs=qstar(0.5,0.99,0.1,1.0,rho); qm=qM(0.5,0.99,0.1,1.0,rho,a)[0]
    t0=time.time(); x=None; f=1.0; step=0.04; out=[]
    while time.time()-t0<2700 and f<1.6:
        q=qm+f*(qs-qm)
        if q>=1: break
        M=Model(rho,q,a,Np=31,Nm=201); n=len(M.pg)
        try:
            xn,it,res=anderson(M,np.zeros(2*n) if x is None else x,tol=1e-9,maxit=80)
            ok=res<1e-7
            if ok:
                d=M.diagnose(xn[:n],xn[n:]); rec=dict(rho=rho,a=a,f=round(f,4),q=q,qs=qs,it=it,res=res,Dmax=max(z['Dmax'] for z in d),slack=min(z['slack'] for z in d))
            else: rec=dict(rho=rho,a=a,f=round(f,4),q=q,res=res,converged=False)
        except Exception as ex:
            ok=False; rec=dict(rho=rho,a=a,f=round(f,4),q=q,error=repr(ex)[:120])
        print(json.dumps(rec),flush=True); out.append(rec)
        if ok:
            x=xn
            if rec['slack']<0: break
            f+=step if rec['Dmax']<0.995 else 0.01
        else:
            if step<=0.01 and f>1.0: break
            f-=step if x is not None and f>1.0 else 0; step=0.01; f+=step
    return out
if __name__=='__main__':
    cases=[(0.5,1.0),(0.7,1.0),(0.9,1.0),(0.5,4.0),(0.6,1.0),(0.8,1.0),(0.7,4.0),(0.9,4.0)]
    with Pool(4) as p: res=p.map(job,cases,chunksize=1)
    json.dump(res,open('r8_qhat_results.json','w'))
