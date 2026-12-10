# Converged fixed points near and at q* with Anderson acceleration (the plain damped iteration stalls there).
import numpy as np, sys, json, time
sys.path.insert(0,'.')
from multiprocessing import Pool
from r6_dyn import Model
from r2_qcurve import qstar
from r3_qM import qM
def anderson(M,x0,mem=6,tol=1e-10,maxit=200):
    n=len(M.pg); x=x0.copy(); Xs=[]; Fs=[]
    for it in range(maxit):
        tP,tX=M.update(x[:n],x[n:]); fx=np.concatenate([tP,tX])-x; res=np.abs(fx).max()
        if res<tol: return x,it,res
        Xs.append(x.copy()); Fs.append(fx.copy()); Xs=Xs[-mem:]; Fs=Fs[-mem:]
        if len(Fs)>1:
            dF=np.array([Fs[i+1]-Fs[i] for i in range(len(Fs)-1)]).T; dX=np.array([Xs[i+1]-Xs[i] for i in range(len(Xs)-1)]).T
            g,*_=np.linalg.lstsq(dF,fx,rcond=None); x=x+fx-(dX+dF)@g
        else: x=x+0.5*fx
    return x,maxit,res
def run(case):
    rho,a,frac=case; qs=qstar(0.5,0.99,0.1,1.0,rho); qm=qM(0.5,0.99,0.1,1.0,rho,a)[0]; q=qm+frac*(qs-qm); t=time.time()
    M=Model(rho,q,a,Np=31,Nm=201); n=len(M.pg)
    x,it,res=anderson(M,np.zeros(2*n))
    d=M.diagnose(x[:n],x[n:])
    from scipy.interpolate import CubicSpline
    P1=CubicSpline(M.pg,x[:n]).derivative()(np.linspace(M.pg[0],M.pg[-1],4001)); psis=0.1/(0.99*rho)
    out=dict(rho=rho,a=a,frac=frac,q=q,qs=qs,it=it,res=res,Dmax=max(z['Dmax'] for z in d),Gpmin=min(z['Gpmin'] for z in d),
             slack=min(z['slack'] for z in d),supPi_over_psis=P1.max()/psis,kinds=sorted(set(z['kind'] for z in d)),Pi=list(x[:n]),X=list(x[n:]),secs=time.time()-t)
    print(json.dumps({k:v for k,v in out.items() if k not in('Pi','X')}),flush=True); return out
if __name__=='__main__':
    cases=[(0.5,1.0,0.7),(0.5,1.0,0.99),(0.5,1.0,1.0),(0.5,4.0,1.0),(0.5,1.0,1.02),(0.5,4.0,1.02),(0.7,1.0,1.0),(0.9,1.0,1.0)]
    with Pool(4) as p: res=p.map(run,cases,chunksize=1)
    json.dump(res,open('r7_anderson_results.json','w'))
