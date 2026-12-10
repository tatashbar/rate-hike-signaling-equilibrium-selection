# Continue in f past q_hat_D with the node-aware stage play, warm-starting from the paper's solution.
import numpy as np, sys, json, time
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__))   # code/dgt1/semidisc; imports from here, ../ (code/dgt1) and ../../project
sys.path[:0]=[HERE,_os.path.join(HERE,'..'),_os.path.join(HERE,'..','..','project')]
def _in(fn):
    """Input file: looked up in this folder, then in code/dgt1, then as given."""
    for d in (HERE,_os.path.join(HERE,'..')):
        if _os.path.exists(_os.path.join(d,fn)): return _os.path.join(d,fn)
    return fn
def _out(fn): return _os.path.join(HERE,fn)   # outputs go to this folder
from dgt1_dyn import ModelD
from r2_qcurve import qstar
from r3_qM import qM
from r7_anderson import anderson
rho,a=float(sys.argv[1]),float(sys.argv[2]); fs=[float(x) for x in sys.argv[3].split(',')]
qs=qstar(0.5,0.99,0.1,1.0,rho); qm=qM(0.5,0.99,0.1,1.0,rho,a)[0]; import os; x=np.load(_in(os.environ["X0"])) if os.environ.get("X0") else None
for f in fs:
    q=qm+f*(qs-qm); M=ModelD(rho,q,a,Np=31,Nm=201); n=len(M.pg); t=time.time()
    try:
        xn,it,res=anderson(M,np.zeros(2*n) if x is None else x,tol=1e-9,maxit=120)
        d=M.diagnose(xn[:n],xn[n:])
        rec=dict(rho=rho,a=a,f=f,q=round(q,5),qs=round(qs,5),it=it,res=float(res),Dmax=float(max(z['Dmax'] for z in d)),
                 Dm0max=float(np.nanmax([z['Dm0'] for z in d])),slack=float(min(z['slack'] for z in d)),bf_share_max=max(z['bf_share'] for z in d),
                 kinds=sorted(set(z['kind'] for z in d)),secs=round(time.time()-t))
        if res<1e-7: x=xn; np.save(_out('x_%g_%g_%g.npy'%(rho,a,f)),xn)
    except Exception as ex: rec=dict(rho=rho,a=a,f=f,q=q,error=repr(ex)[:200])
    print(json.dumps(rec),flush=True)
