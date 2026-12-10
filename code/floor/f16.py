# Dynamic model at rho=0 with a TRUE floor i >= i_l (computed model: z=e+nu in [-2,2] triangular, s=1/2,
# beta=0.99, kappa=0.1, sigma=1, a given). With rho=0 priors are 0 and continuation values are constants (pib, xb):
#   pi/kappa = s m + e - r,  x + nu = z - r,  r = sigma i - xb - sigma pib,  e = beta pib / kappa.
# Shift delta = e/(1-s): z'=z-delta, m'=m-delta, r'=r-delta gives G(s,0,a) with floor phi = sigma i_l - xb - sigma pib - delta.
# Stage play: floor-pool D1 equilibrium (family A, smallest root = least backfiring); fixed point in (pib, xb).
import numpy as np, sys
from scipy.optimize import brentq, fsolve
from f2 import up
beta,kappa,sigma,s=0.99,0.1,1.0,0.5
a=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
WHICH=sys.argv[2] if len(sys.argv)>2 else 'small'
B=s; c=up(B,a); K=a*(1-c)
zz=np.linspace(-2,2,80001); g=(2-np.abs(zz))/4; dz=zz[1]-zz[0]
Gc=np.cumsum(g)*dz; Mc=np.cumsum(zz*g)*dz
def stage(delta,phi):
    lo,hi=-2-delta,2-delta
    if not (lo<phi<0<hi): return None
    P=lambda zp: np.interp(zp+delta,zz,Gc); Mz=lambda zp: np.interp(zp+delta,zz,Mc)-delta*P(zp)
    mu=lambda zp: Mz(zp)/P(zp)
    Psi=lambda zp:(B*mu(zp)-phi)**2+a*(zp-phi)**2-K*zp*zp
    t=max(phi/c,lo+1e-6); xs=np.linspace(t,-1e-7,3000); v=Psi(xs)
    idx=np.where(np.diff(np.sign(v))!=0)[0]
    if v[0]==0: zl=t
    elif len(idx)==0: return None
    else:
        k=0 if WHICH=='small' else -1
        zl=brentq(Psi,xs[idx[k]],xs[idx[k]+1])   # smallest (or largest) root of Psi on [t,0)
    p0=P(zl); m0=mu(zl)
    Ez_up=(-delta)-Mz(zl)            # E[z'; z'>zl]
    Epi=p0*(B*m0-phi)+(B-c)*Ez_up    # E[B m' - r']
    Exg=p0*(m0-phi)+(1-c)*Ez_up      # E[z' - r']
    J=(B-c)*zl-(B*m0-phi)
    return Epi,Exg,zl,p0,J
def solve(il):
    def F(v):
        pib,xb=v; delta=beta*pib/kappa/(1-s); phi=sigma*il-xb-sigma*pib-delta
        out=stage(delta,phi)
        if out is None: return [1e3,1e3]
        return [pib-kappa*out[0], xb-out[1]]
    for g0 in ((0,0),(-0.01,-0.1),(-0.003,-0.05),(-0.02,-0.002),(-0.005,-0.0005)):
        sol,info,ier,msg=fsolve(F,g0,full_output=True)
        if ier==1 and max(abs(np.array(F(sol))))<1e-10: return sol
    return None
print(f"a={a} c={c:.4f} root={WHICH}")
for il in (-0.3,-0.5,-0.7,-0.9,-1.1,-1.3,-1.6,-2.0):
    sol=solve(il)
    if sol is None: print(f"i_l={il}: no fixed point with a floor-pool stage equilibrium"); continue
    pib,xb=sol; delta=beta*pib/kappa/(1-s); phi=sigma*il-xb-sigma*pib-delta
    Epi,Exg,zl,p0,J=stage(delta,phi)
    print(f"i_l={il:+.2f}: mean pi={pib:+.5f} mean x={xb:+.4f} shifted floor={phi:+.4f} pool share={p0:.3f} liftoff jump in pi={kappa*J:+.5f} ({'BACKFIRES' if J>0 else 'normal'})")
