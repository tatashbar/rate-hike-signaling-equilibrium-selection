import numpy as np, time, sys
sys.path.insert(0,'.')
from r6_dyn import Model
from r2_qcurve import qstar
from r3_qM import qM
rho,a=0.5,1.0
print("q*=",qstar(0.5,0.99,0.1,1.0,rho)," q_M=",qM(0.5,0.99,0.1,1.0,rho,a))
t=time.time()
M=Model(rho,0.2,a,Np=31,Nm=201)
P,X,it,err=M.solve(verbose=True,damp=0.6,tol=1e-8)
print("iters",it,"err",err,"time",time.time()-t)
sl=np.polyfit(M.pg,P,1); print("Pi slope",sl, "X slope",np.polyfit(M.pg,X,1))
d=M.diagnose(P,X); print({k:d[len(d)//2][k] for k in d[0] if k not in('Piu','Xu')})
print("max D_l",max(x['Dmax'] for x in d),"min G'",min(x['Gpmin'] for x in d),"min slack",min(x['slack'] for x in d), "kinds",set(x['kind'] for x in d))
