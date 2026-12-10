"""Numerical check of Lemma 'off0': if 0 is not in I=[lo,hi] (lo>0), then at every r in (2 cFI lo - c lo, c lo), type lo strictly
gains at belief lo, and F(z,m) > F(lo,m) for all z>lo, m in I. And random sweep: q(D) increasing on [s, D_M]."""
import sys; sys.dont_write_bytecode=True
import numpy as np
rng=np.random.default_rng(7); bad=0
for _ in range(20000):
    a=10**rng.uniform(-2,3); D=rng.uniform(0.01,0.999); C=rng.uniform(0,0.5); B=D+C
    u=((2*D+a)+np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a)); c=u+C; K=a*(1-u); cFI=(B+a*(1+C))/(1+a)
    lo=rng.uniform(0.01,1); hi=lo+rng.uniform(0.01,3)
    r=c*lo-rng.uniform(0,1)*(c-cFI)*lo*2*0.999
    F=lambda z,m:(B*m-r)**2+a*(z+C*m-r)**2-K*z**2
    zs=np.linspace(lo,hi,50)[1:]; ms=np.linspace(lo,hi,50)
    if not (F(lo,lo)<0 and all(F(z,m)>F(lo,m) for z in zs for m in ms) and cFI<c): bad+=1
print('lemma off0 random checks failed:',bad,'of 20000')
b=0.99
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'coverage.py')).read().split('def qstar')[0].split('b = 0.99')[1])
nonmono=0; N=0; minslope=np.inf
for _ in range(20000):
    s=rng.uniform(0.02,0.95); rho=rng.uniform(0.05,0.99); k=10**rng.uniform(-3,0); sg=10**rng.uniform(-1.3,0.7); a=10**rng.uniform(-2,4)
    DM=1-rho*(1-s); Ds=np.linspace(s+1e-7,DM,400)
    g0=np.array([G(0.,D,s,k,sg,rho,a) for D in Ds]); g1=np.array([G(1.,D,s,k,sg,rho,a) for D in Ds])
    if g1[-1]>=0: continue        # q_M = +inf there
    N+=1; q=g0/(g0-g1); ok=np.isfinite(q)&(q>0)
    d=np.diff(q[ok])
    if (d<=0).any(): nonmono+=1
print('random draws with finite q_M:',N,' q(D) not increasing on (s,D_M]:',nonmono)
