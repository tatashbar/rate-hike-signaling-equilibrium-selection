# Round 11, Proposition T*: |T2| bound from TV(Pi') (BV hypothesis), both path kinds, jumps of D_l included.
# a = 1. Inputs: S, L from Proposition I (proved lambda range), Upsilon = TV(Pi') on [-Pbar, Pbar].
import numpy as np, sys, json
from fractions import Fraction as Fr
sys.path.insert(0,'.')
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from r10_cone import run
b,k=0.99,0.1
def lstar(D): return (1-2*D+np.sqrt(1+4*D-4*D*D))/(4*(1-D))     # closed form at a=1
def PhiD(l): return (1-l)/(2*l-1)+l
def dlstar(D):  # d lambda*/dD = Phi_D/|Phi_lambda| at (lambda*(D),D)
    l=lstar(D); w=2*l-1; return PhiD(l)/(D/w**2+1-D)
def bound(rho,S_psi,L_psi,Ups_psi):
    """Ups_psi = TV(Pi')/psi*. Returns (bound_through_zero, bound_anchored)."""
    psis=k/(b*rho); Pb=rho/(1-rho)
    Dmin,Dmax=0.5+L_psi/2,0.5+S_psi/2
    if not (0<Dmin and Dmax<1): return np.inf,np.inf
    lmin,lmax=lstar(Dmin),lstar(Dmax)
    Lp=max(dlstar(D) for D in np.linspace(Dmin,Dmax,201))*1.001
    TVD=1.5*Ups_psi; TVV=2*Ups_psi; Vmax=S_psi
    tz=k*(TVV*PhiD(lmin)+Vmax*Lp*TVD)
    # anchored
    da=max(S_psi*Pb/rho-1,0.0); x=da/(1-Dmin)
    wmin,wmax=2*lmin-1,2*lmax-1
    k1=Dmin/wmax**2; gam=(1/wmin**2-1)*Dmin+1; u0=lmin-0.5
    kk=k1/(1-Dmin)
    Eexp=quad(lambda y: 0.25*y*(1+y/x)**(-kk),0,4)[0] if x>0 else 0.0
    J1=u0*gam/(gam-k1)*Eexp if gam>k1 else np.inf
    TVl=u0+(lmax-lmin)+Lp*TVD
    sfD=max((2-abs(m))/4*(da+(1-Dmin)*(2-m)) for m in np.linspace(-2,2,4001))
    EPhiD=(sfD*TVl+lmax)/Dmin
    an=k*(TVV*EPhiD+Vmax*(J1+(lmax-lmin)+Lp*TVD))
    return tz,an
def closes(rho,f,Ups_psi):
    # find eps with max(bound(PropI(eps)))<=eps and Prop I passing
    lo_ok=None
    for eps in np.geomspace(1e-6,3e-2,60):
        r=run(rho,f,Fr(eps).limit_denominator(10**12))
        if r is None or r[0] is not True: break
        tz,an=bound(rho,r[1][0],r[1][1],Ups_psi)
        if max(tz,an)<=eps: return eps,(tz,an),r[1]
    return None
if __name__=='__main__':
    g=json.load(open('r6_gap_results.json'))
    print('measured TV(Pi\')/psi* at the computed fixed points (a=1):')
    for d in g:
        if d['a']!=1.0: continue
        rho=d['rho']; psis=k/(b*rho); Pi=CubicSpline(d['pg'],d['Pi']); xs=np.linspace(d['pg'][0],d['pg'][-1],4001)
        dP=Pi.derivative()(xs); print('  rho=%.1f f=%.2f TV=%.2e  osc=%.2e'%(rho,d['frac'],np.abs(np.diff(dP)).sum()/psis,(dP.max()-dP.min())/psis))
    for rho in (0.5,):
        for f in (0.1,0.2,0.3,0.4):
            r=run(rho,f,Fr(5,1000)); 
            for U in (1e-3,1e-2,3e-2):
                print('rho=%.1f f=%.1f Ups/psi*=%g  bound at Prop-I(5e-3) slopes: tz=%.2e anch=%.2e'%((rho,f,U)+bound(rho,r[1][0],r[1][1],U)))
            best=None
            for U in np.geomspace(1e-4,0.2,40):
                c=closes(rho,f,U)
                if c is None: break
                best=(U,c)
            print('   loop closes for Ups/psi* up to %s'%(None if best is None else '%.3g (eps=%.2e, bounds %.2e/%.2e)'%(best[0],best[1][0],*best[1][1])),flush=True)
