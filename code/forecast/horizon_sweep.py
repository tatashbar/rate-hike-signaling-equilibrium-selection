"""Forecast-horizon signs on the Theorem A3 branch (q in (0, min(q_M,1))), output side + robustness.
All structural parameters drawn at random (beta, kappa, sigma too). Every zero of G(q,.) on (s, D_M) is checked.
Per unit of nu in an unconstrained period (dm/dnu = 1 on path):
  dpi_t/kappa = D-u ; dx_t = -u ; dE x_t = s-u ; dE pi_{t+h} = s rho^h psi ; dE x_{t+h} = s rho^h chi, chi = psi(1-beta rho)/kappa
Claims tested: D-u<0, -1<-u<-D, s-u<D-u<0, psi>0, chi>0, and bounds psi < kappa(1-s)(1-rho)/(s beta rho)."""
import sys
from mpmath import mp, mpf, sqrt, findroot, inf
import random
mp.dps=40
random.seed(int(sys.argv[1]) if len(sys.argv)>1 else 0)
def uplus(D,a): return ((2*D+a)+sqrt(a*(a+4*D*(1-D))))/(2*(1+a))
def make(s,rho,a,be,ka,si):
    def psi(D): return ka*(D/s-1)/(be*rho)
    def G0(D):
        u=uplus(D,a); R=(D-u)/(D-1); return psi(D)*(1-be*rho*R)
    def G1(D): return psi(D)*((1-rho)*(1-be*rho)-si*ka*rho)-ka
    return psi,G0,G1
N=int(sys.argv[2]) if len(sys.argv)>2 else 3000
viol={}; stats=dict(cases=0,roots=0,multi=0,cum_pos=0,cum_neg=0); worst={}
def bad(k,info): viol[k]=viol.get(k,0)+1; worst.setdefault(k,info)
for it in range(N):
    s=mpf(random.uniform(0.02,0.98)); rho=mpf(random.uniform(0.02,0.99)); a=mpf(10**random.uniform(-3,2))
    be=mpf(random.uniform(0.9,0.9999)); ka=mpf(10**random.uniform(-2.5,0)); si=mpf(10**random.uniform(-1,1))
    psi,G0,G1=make(s,rho,a,be,ka,si)
    DM=1-rho*(1-s); g0,g1=G0(DM),G1(DM); qM=g0/(g0-g1) if g1<0 else inf
    qmax=min(qM,mpf(1)); q=qmax*mpf(random.uniform(0.001,0.999))
    f=lambda D:(1-q)*G0(D)+q*G1(D)
    K=600; xs=[s+(DM-s)*k/K for k in range(1,K+1)]; vs=[f(x) for x in xs]
    roots=[]
    if f(s+(DM-s)*mpf(10)**-12)*vs[0]<=0: roots.append(findroot(f,(s+(DM-s)*mpf(10)**-12,xs[0]),solver='bisect'))
    for k in range(K-1):
        if vs[k]*vs[k+1]<=0: roots.append(findroot(f,(xs[k],xs[k+1]),solver='bisect'))
    stats['cases']+=1
    if not roots: bad('no_root',(s,rho,a,q)); continue
    stats['roots']+=len(roots); stats['multi']+=len(roots)>1
    for D in roots:
        u=uplus(D,a); p=psi(D); chi=p*(1-be*rho)/ka
        info=tuple(float(x) for x in (s,rho,a,be,ka,si,q,D))
        if not (s<D<DM<1): bad('D_range',info)
        if not (D-u<0): bad('pi_t',info)
        if not (-1< -u < -D): bad('x_t',info)
        if not (s-u < D-u): bad('Ex_t_vs_pi',info)
        if not (p>0 and chi>0): bad('h>=1 sign',info)
        if not (p < ka*(1-s)*(1-rho)/(s*be*rho)): bad('psi_bound',info)
        cum=(s-u)+s*chi*rho/(1-rho)   # sum_{h>=0} dE x_{t+h}
        stats['cum_pos' if cum>0 else 'cum_neg']+=1
        if cum>0: worst.setdefault('cum_pos_example',info)
print(stats); print('violations',viol); print('examples',worst)
