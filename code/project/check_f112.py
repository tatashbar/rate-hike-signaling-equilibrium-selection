# r7 item 5: at rho=0.7, a=1, f=1.12, is D_l(m0)<=1 at every through-zero prior (so the c+ start of r6_dyn is the D1 play)?
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
from r6_dyn import Model
from r2_qcurve import qstar
from r3_qM import qM
from r7_anderson import anderson
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
rho,a=0.7,1.0; qs=qstar(0.5,0.99,0.1,1.0,rho); qm=qM(0.5,0.99,0.1,1.0,rho,a)[0]
x=None
for f in [1.0,1.04,1.08,1.10,1.11,1.12]:
    q=qm+f*(qs-qm); M=Model(rho,q,a,Np=31,Nm=201); n=len(M.pg)
    x,it,res=anderson(M,np.zeros(2*n) if x is None else x,tol=1e-9,maxit=120)
    print('f',f,'q',q,'res',res,flush=True); np.save('x_f%.2f.npy'%f,x)
Pi,X=CubicSpline(M.pg,x[:n]),CubicSpline(M.pg,x[n:])
rows=[]
for p in M.pg:
    A=M.stage(Pi,X,p,collect='arrays'); mg=A['m']; H=CubicSpline(mg,A['H']); G=CubicSpline(mg,A['G'])
    Dl=H.derivative()(mg)-G.derivative()(mg); Delta=A['Delta']
    if Delta.min()>0 or Delta.max()<0: rows.append(dict(p=float(p),kind='anchor',Dmax=float(Dl.max()))); continue
    i=np.where(np.diff(np.sign(Delta))!=0)[0][0]; m0=brentq(lambda m: m+G(m)-H(m),mg[i],mg[i+1])
    rows.append(dict(p=float(p),kind='through_zero',m0=float(m0),Dl_m0=float(H.derivative()(m0)-G.derivative()(m0)),Dmax=float(Dl.max()),argmax=float(mg[Dl.argmax()])))
for r in rows: print(json.dumps(r))
tz=[r for r in rows if r['kind']=='through_zero']
print('max Dl over all priors',max(r['Dmax'] for r in rows))
print('max Dl(m0) over through-zero priors',max(r['Dl_m0'] for r in tz) if tz else None)
