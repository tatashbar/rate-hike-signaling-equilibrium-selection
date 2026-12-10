# Full D1 check (exact payoffs, fine grids) of family-G candidates at given (B,a,r_l): up to 3 per floor.
import numpy as np, sys
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from f2 import up
B,a=float(sys.argv[1]),float(sys.argv[2]); lo,hi=-1.,1.; c=up(B,a); K=(B-c)**2+a*(1-c)**2
L=lambda r,m,z:(B*m-r)**2+a*(z-r)**2
ode=lambda z,r:[B*(r[0]-B*z)/((1+a)*r[0]-(B+a)*z)]
def roots(m,z,U):
    A=1+a; b=-2*(B*m+a*z); C=(B*m)**2+a*z*z-U; d=b*b-4*A*C
    return [] if d<0 else [(-b-np.sqrt(d))/(2*A),(-b+np.sqrt(d))/(2*A)]
for rl in map(float,sys.argv[3:]):
    ev=lambda z,r: r[0]-B*z-1e-9; ev.terminal=True
    s=solve_ivp(ode,(lo,0),[rl],events=ev,dense_output=True,rtol=1e-12,atol=1e-14,max_step=1e-4); zend=s.t[-1]
    cands=[]
    for za in np.linspace(lo+1e-3,zend-1e-6,40):
        r2=s.sol(za)[0]; U=L(r2,za,za)
        def r1of(z0):
            rs=[r for r in roots((za+z0)/2,za,U) if r>r2]; return rs[0] if rs else np.nan
        E=lambda z0: L(r1of(z0),(za+z0)/2,z0)-K*z0*z0
        zs=np.linspace(za+1e-4,-1e-6,300); v=np.array([E(z) for z in zs])
        for i in np.where(np.isfinite(v[:-1])&np.isfinite(v[1:])&(np.sign(v[:-1])!=np.sign(v[1:])))[0]:
            z0=brentq(E,zs[i],zs[i+1],xtol=1e-15); r1=r1of(z0); m1=(za+z0)/2
            if r1<=c*z0 and B*(za+m1)/2<=r1<=B*(z0+m1)/2: cands.append((za,z0,r1))
    for za,z0,r1 in [cands[i] for i in np.linspace(0,len(cands)-1,min(3,len(cands))).astype(int)] if cands else []:
        m1=(za+z0)/2; r2=s.sol(za)[0]
        types=np.concatenate([np.linspace(lo,hi,20001),[za,z0]])
        u=np.array([L(s.sol(z)[0],z,z) if z<=za else (L(r1,m1,z) if z<=z0 else K*z*z) for z in types])
        devs=[(s.sol(z)[0],z) for z in np.linspace(lo,za,3000)]+[(r1,m1)]+[(c*z,z) for z in np.linspace(z0,hi,3000)]
        for r in np.concatenate([np.linspace(r2,r1,400)[1:-1],np.linspace(r1,c*z0,400)[1:-1],np.linspace(c*hi,c*hi+2,200)[1:]]):
            devs.append((r,types[np.argmax(u-a*(types-r)**2)]))
        g=max((u-L(r,m,types)).max() for r,m in devs)
        print(f"B={B} a={a} rl={rl}: za={za:.4f} z0={z0:.4f} r1={r1:.4f} r(za)={r2:.4f} J={(B-c)*z0-(B*m1-r1):+.4f} maxgain={g:.1e}",flush=True)
