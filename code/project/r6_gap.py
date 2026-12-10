import numpy as np, sys, json, time
sys.path.insert(0,'.')
from multiprocessing import Pool
from r6_dyn import Model
from r2_qcurve import qstar
from r3_qM import qM
def run(case):
    rho,a,frac,Np,Nm=case
    qs=qstar(0.5,0.99,0.1,1.0,rho); qm=qM(0.5,0.99,0.1,1.0,rho,a)[0]
    q=qm+frac*(qs-qm); t=time.time()
    try:
        M=Model(rho,q,a,Np=Np,Nm=Nm)
        P,X,it,err=M.solve(damp=0.6,tol=1e-9,maxit=300)
        # contraction modulus estimate: one more step residual ratio
        nP,nX=M.update(P,X); r1=max(abs(nP-P).max(),abs(nX-X).max())
        d=M.diagnose(P,X)
        out=dict(rho=rho,a=a,frac=frac,q=q,qM=qm,qs=qs,Np=Np,Nm=Nm,it=it,res=r1,
            Dmax=max(x['Dmax'] for x in d),Dmin=min(x['Dmin'] for x in d),Gpmin=min(x['Gpmin'] for x in d),
            slack=min(x['slack'] for x in d),band=max(x['bandmax'] for x in d),kinds=sorted(set(x['kind'] for x in d)),
            Pi=list(P),X=list(X),pg=list(M.pg),secs=time.time()-t)
    except Exception as ex:
        out=dict(rho=rho,a=a,frac=frac,q=q,error=repr(ex))
    print(json.dumps({k:v for k,v in out.items() if k not in('Pi','X','pg')}),flush=True)
    return out
if __name__=='__main__':
    cases=[(rho,a,f,31,201) for rho in (0.5,0.7,0.9) for a in (0.5,1.0,4.0) for f in (0.1,0.4,0.7,0.95)]
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 4) as p: res=p.map(run,cases)
    json.dump(res,open('r6_gap_results.json','w'))
