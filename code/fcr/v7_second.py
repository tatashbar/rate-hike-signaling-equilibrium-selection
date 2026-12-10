"""Own checks of the second independent report (corrections 1, 2a-2d, 3, 4). Float unless noted."""
import sys; sys.path.insert(0,'../papers/signaling-hikes-paper/code')
import numpy as np, sympy as sp
from scipy.integrate import solve_ivp
from mpmath import mpf, mp
from closed_forms import qM, qstar
rng=np.random.default_rng(7)
um=lambda B,a:((2*B+a)-np.sqrt(a*(a+4*B*(1-B))))/(2*(1+a))
up=lambda B,a:((2*B+a)+np.sqrt(a*(a+4*B*(1-B))))/(2*(1+a))
print('1. Lemma backPBE: two-part condition vs a <= B(3+B)^2/4')
bad=0
for _ in range(200000):
    B=rng.uniform(0.001,0.999); a=10**rng.uniform(-3,1.5); u=um(B,a)
    two=((a-B)/(1+a)<=u) or ((1+B)**2>=(1+a)*(1-u)); one=a<=B*(3+B)**2/4
    if two!=one and abs(a-B*(3+B)**2/4)>1e-9: bad+=1
print('   disagreements in 200000 draws:',bad)
Bs,as_=sp.symbols('B a',positive=True); u=((2*Bs+as_)-sp.sqrt(as_*(as_+4*Bs*(1-Bs))))/(2*(1+as_))
print('   at a=B(3+B)^2/4, (1+B)^2-(1+a)(1-u_-) simplifies to',sp.simplify(((1+Bs)**2-(1+as_)*(1-u)).subs(as_,Bs*(3+Bs)**2/4)))
print('   B=1/2 threshold',sp.Rational(1,2)*(3+sp.Rational(1,2))**2/4)
print('   first alternative a<=4B/(3-B) below second: min over B of B(3+B)^2/4-4B/(3-B) on grid =',min(B*(3+B)**2/4-4*B/(3-B) for B in np.linspace(1e-3,0.999,999)))
# stage-game PBE test for separating profiles, with a fine edge grid
def prof(B,C,a,lo,hi,r0,n=401):
    f=lambda z,r:[(B*(B*z-r[0])+a*C*(z+C*z-r[0]))/((B*z-r[0])+a*(z+C*z-r[0]))]
    s=solve_ivp(f,(lo,hi),[r0],rtol=1e-11,atol=1e-13,dense_output=True)
    if s.status!=0: return None
    zs=np.linspace(lo,hi,n); return zs,s.sol(zs)[0]
def margin(B,C,a,zs,rs,nm=201):
    lo,hi=zs[0],zs[-1]; U=(B*zs-rs)**2+a*(zs+C*zs-rs)**2; ms=np.linspace(lo,hi,nm); sp_=hi-lo
    ic=min(np.min((B*zs[j]-rs[j])**2+a*(zs+C*zs[j]-rs[j])**2-U) for j in range(len(zs)))
    ed=np.r_[np.geomspace(1e-7,0.05,120),np.linspace(0.05,3*sp_+3,300)]
    worst=np.inf
    for rr in np.r_[rs[-1]+ed,rs[0]-ed]:
        g=((B*ms[:,None]-rr)**2+a*(zs[None,:]+C*ms[:,None]-rr)**2)-U[None,:]
        worst=min(worst,g.min(axis=1).max())
    return ic,worst
print('2c. existence bound abar for the profile from r(lo)=B lo (fine edge grid)')
for B,C,lo,hi in [(0.5,0,0.2,1),(0.5,0,1,2),(0.8,0,0.1,1),(0.9,0.3,0.1,1),(0.7,0.2,0.5,2)]:
    D=B-C; ab=B**2*(hi-lo)**2/(4*(1+C)*(D*(hi**2-lo**2)+(1+C)*hi**2))
    for a in (ab,ab/2):
        zs,rs=prof(B,C,a,lo,hi,B*lo); U=(B*zs-rs)**2+a*(zs+C*zs-rs)**2; d=np.gradient(rs,zs)
        ic,w=margin(B,C,a,zs,rs)
        print('   B=%.1f C=%.1f I=[%.1f,%.0f] abar=%.5f a=%.5f: increasing %s, backfires %s, maxU=%.3e <= B^2(hi-lo)^2/4=%.3e; IC %+.1e; off-path margin %+.2e'%(B,C,lo,hi,ab,a,np.all(d>0),np.all(d<B),U.max(),B**2*(hi-lo)**2/4,ic,w))
print('2c/2d. Theorem R(iv) example B=1/2,C=0,a=0.2,I=[0.2,1] with fine edge grid')
B,C,a,lo,hi=0.5,0,0.2,0.2,1.0; cfi=(B+a)/(1+a); n=0;nb=0;best=-1
for r0 in np.linspace(-0.5*lo,cfi*lo*(1-1e-3),111):
    p=prof(B,C,a,lo,hi,r0)
    if p is None: continue
    zs,rs=p; d=np.gradient(rs,zs)
    if not(np.all(d>0) and np.all(d<B)): continue
    nb+=1; ic,w=margin(B,C,a,zs,rs); m=min(ic,w); best=max(best,m); n+=(m>=-1e-9)
print('   %d backfiring increasing profiles, %d PBE, best margin %+.4f'%(nb,n,best))
zs,rs=prof(B,C,a,lo,hi,B*lo); print('   profile from r(lo)=B lo: margin',margin(B,C,a,zs,rs))
zs,rs=prof(0.9,0.3,0.3,0.1,1.0,-0.0628); print('2d. B=0.9,C=0.3,a=0.3,I=[0.1,1], r(lo)=-0.0628: r(hi)=%.6f, (IC, off-path margin)='%rs[-1],margin(0.9,0.3,0.3,zs,rs))
print('2a. second family (at or above the gap line) at B=1/2,C=0,a=4,I=[1,2]: start r(lo)=(1+C)lo+t')
for t in (0,0.1,0.5,1,2):
    p=prof(0.5,0,4,1,2,1+t)
    if p is None: print('   t=%g ODE fails'%t); continue
    zs,rs=p; d=np.gradient(rs,zs); print('   t=%g increasing %s backfires %s margin %+.3f'%(t,np.all(d>0),np.all(d<0.5),min(margin(0.5,0,4,zs,rs))))
print('3. q_M vs q* at s=1/2 (baseline beta=0.99,kappa=0.1,sigma=1); 40 digits')
mp.dps=40
for rho,a in [('0.3','1'),('0.85','0.00001'),('0.82','0.00001'),('0.85','0.01'),('0.5','1')]:
    D,q=qM(mpf('0.5'),mpf(rho),mpf(a)); qs=qstar(mpf('0.5'),mpf(rho)); print('   rho=%s a=%s: q_M=%s q*=%s'%(rho,a,mp.nstr(q,8),mp.nstr(qs,8)))
be,ka,si=mpf('0.99'),mpf('0.1'),mpf(1)
def crit(s,rho,a):
    E=si*ka*rho-(1-rho)*(1-be*rho); T=s*be*rho/(1-s); DM=1-rho*(1-s)
    upm=((2*(DM)+a)+mp.sqrt(a*(a+4*DM*(1-DM))))/(2*(1+a)); RM=(upm-DM)/(1-DM)
    fin=E+T/(1-rho)>0; return fin, (be*(1-rho)*(1-RM)*(E+T)<(1-be*rho)*T)
bad=0;tot=0
for _ in range(3000):
    s=mpf(rng.uniform(0.02,0.98)); rho=mpf(rng.uniform(0.01,0.99)); a=mpf(10**rng.uniform(-5,2))
    D,q=qM(s,rho,a); qs=qstar(s,rho); fin,lt=crit(s,rho,a)
    if fin!=(q!=mp.inf): bad+=1; continue
    if fin: tot+=1; bad+= (lt!=(q<qs))
print('   criterion vs closed forms, 3000 draws: %d disagreements (%d finite)'%(bad,tot))
print('4. expectation-trap example with U[-1,1] shocks: a=1,s=1/2,rho=0.8, D=1.1579,u_+=0.9585,psi=0.166,B=1.363,C=0.205')
a=1.;rho=0.8;be=0.99;ka=0.1;D=1.1579;u=0.9585;psi=0.166;C=0.2047;B=D+C;Pbar=rho/(1-rho)
print('   reachable priors |p|<%.1f'%Pbar)
for p in (0,0.05,0.2,1,2,3,3.9):
    dl=be*rho*psi*p/ka/(1-D); zs=np.linspace(-2,2,401)-dl; rs=(u+C)*zs
    ic,w=margin(B,C,a,zs,rs,nm=201); print('   p=%.2f: shifted interval [%.2f,%.2f], off-path margin %+.3f'%(p,zs[0],zs[-1],w))
