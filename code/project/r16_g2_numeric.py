"""G2: numerical checks of the concavity theorem with the paper's raw fixed-point function
(code/fold/r2_qcurve.py: G with the factor (1-q rho) and chi, not the closed form).
Run: python3 -I r16_g2_numeric.py"""
import sys, numpy as np
import os
_here=os.path.dirname(os.path.abspath(__file__))
for _p in ('../fold',):
    sys.path.insert(0,os.path.normpath(os.path.join(_here,_p)))
from r2_qcurve import G as Graw
def u_conv(D,a): return ((2*D+a)+np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a))
def Gv(q,D,s,b,k,sg,rho,a):
    psi=k*(D/s-1)/(b*rho); u=u_conv(D,a)
    R=np.where(np.abs(D-1)<1e-13,1.0,(D-u)/np.where(np.abs(D-1)<1e-13,1.0,D-1))
    X=np.where(np.abs(D-1)<1e-13,0.0,(1-u)*b*rho*psi/(k*np.where(np.abs(D-1)<1e-13,1.0,D-1)))
    return psi*(1-q*rho)-((1-q*rho)*(q*k*(1+sg*rho*psi)+q*b*rho*psi+(1-q)*b*rho*psi*R)+q*k*rho*(q*(1+sg*rho*psi)+(1-q)*X))
def zeros(v):  # number of sign changes
    sg_=np.sign(v); sg_=sg_[sg_!=0]; return int(np.sum(sg_[1:]!=sg_[:-1]))
rng=np.random.default_rng(16)
# the vectorized Gv is a copy of the raw formula of r2_qcurve.G: check they agree
mx=0.0
for _ in range(2000):
    s=rng.uniform(0.01,0.99); rho=rng.uniform(0.01,0.99); b=rng.uniform(0.5,0.999); k=10**rng.uniform(-2.5,0.5); sg=10**rng.uniform(-1,1); a=10**rng.uniform(-3,3); q=rng.uniform(0,1); D=rng.uniform(0,1)
    if abs(D-1)<1e-6: continue
    mx=max(mx,abs(Gv(q,np.array([D]),s,b,k,sg,rho,a)[0]-Graw(q,D,s,b,k,sg,rho,a)))
print('max |Gv - r2_qcurve.G| on 2000 random points:',mx)
N=20000; viol=dict(concave=0,uniq_sDM=0,uniq_all=0,below_s=0,qstar_lt_qlow=0)
nD=1201; ex_below=[]; nq=0
for t in range(N):
    s=rng.uniform(0.01,0.99); rho=rng.uniform(0.01,0.99); b=rng.uniform(0.5,0.999)
    k=10**rng.uniform(-2.5,0.5); sg=10**rng.uniform(-1,1); a=10**rng.uniform(-3,3)
    x=b*rho; DM=1-rho*(1-s)
    qs=(1-s)*(1-x)/(rho*(s*b+(1-s)*(1-x+sg*k))); ql=(1-x)/(rho*(1-x+sg*k))
    if not qs<ql: viol['qstar_lt_qlow']+=1
    G0=lambda D: Gv(0.,D,s,b,k,sg,rho,a); G1=lambda D: Gv(1.,D,s,b,k,sg,rho,a)
    g0M,g1M=G0(DM),G1(DM); qM=g0M/(g0M-g1M) if g1M<0 else np.inf
    # concavity of G0 on [s,1] by second differences, scaled
    Ds=np.linspace(s,1,nD); g=G0(Ds); h=Ds[1]-Ds[0]
    d2=(g[2:]-2*g[1:-1]+g[:-2])/h**2
    if np.max(d2)>1e-7*max(1,np.max(np.abs(g))): viol['concave']+=1
    # zero counts
    Dfine=np.concatenate([s+(DM-s)*np.geomspace(1e-9,1,1500)])
    Dall=np.concatenate([s+(1-s)*np.geomspace(1e-9,1,2500)])
    Dlo=(1-np.sqrt(1+a))/2+1e-12; Dneg=np.linspace(max(Dlo,-50),s,4000)[:-1]
    for qq in rng.uniform(0,1,6):
        nq+=1
        if qq<min(qM,1):
            if zeros(Gv(qq,Dfine,s,b,k,sg,rho,a))!=1: viol['uniq_sDM']+=1
        if qq<min(qs,1):
            if zeros(Gv(qq,Dall,s,b,k,sg,rho,a))!=1: viol['uniq_all']+=1
        if qq<=ql:
            if np.any(Gv(qq,Dneg,s,b,k,sg,rho,a)>=0): viol['below_s']+=1
        else:
            if len(ex_below)<3 and zeros(Gv(qq,Dneg,s,b,k,sg,rho,a))>0: ex_below.append((round(s,3),round(rho,3),round(b,3),round(k,3),round(sg,3),round(a,3),round(qq,3),round(ql,3)))
print('draws',N,'q values',nq); print('violations',viol)
print('examples of zeros with D<s (all have q>q_low):',ex_below)
# paper's baseline: full grid
b,k,sg=0.99,0.1,1.0; bad=0; cnt=0
for rho in np.linspace(0.02,0.98,49):
  for s in np.linspace(0.02,0.98,49):
    for a in 10**np.linspace(-3,3,13):
      DM=1-rho*(1-s); g0M,g1M=Gv(0.,DM,s,b,k,sg,rho,a),Gv(1.,DM,s,b,k,sg,rho,a)
      qM=g0M/(g0M-g1M) if g1M<0 else np.inf
      Dfine=s+(DM-s)*np.geomspace(1e-9,1,800)
      for qq in np.linspace(0,min(qM,1),12)[1:-1]:
        cnt+=1
        if zeros(Gv(qq,Dfine,s,b,k,sg,rho,a))!=1: bad+=1
print('baseline grid: (rho,s,a,q) cases',cnt,'without exactly one zero in (s,D_M):',bad)
