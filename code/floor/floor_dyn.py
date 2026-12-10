# Independent re-solve of the rho=0 hard-floor dynamic model (THEOREM_floor.md section 7)
import numpy as np
from scipy.optimize import brentq, fsolve
be,ka,si,s=0.99,0.1,1.0,0.5
zz=np.linspace(-2,2,400001); dz=zz[1]-zz[0]; f=(2-abs(zz))/4
Fc=np.cumsum(f)*dz; Mc=np.cumsum(f*zz)*dz
def c_of(a):
    return ((2*s+a)+np.sqrt(a*(a+4*s*(1-s))))/(2*(1+a))
def stage(pib,xb,a,il,pick='min'):
    e=be*pib/ka; d=e/(1-s); c=c_of(a); K=(s-c)**2+a*(1-c)**2
    phi=si*il-xb-si*pib-d
    # shifted type z' = z - d, z in [-2,2]
    mu=lambda zl: (np.interp(zl+d,zz,Mc)/max(np.interp(zl+d,zz,Fc),1e-300))-d
    Psi=lambda zl:(s*mu(zl)-phi)**2+a*(zl-phi)**2-K*zl*zl
    lo=-2-d; zmin=max(lo+1e-7,phi/c)
    if zmin>=0: return None
    g=np.linspace(zmin,-1e-9,3001); v=np.array([Psi(t) for t in g])
    roots=[brentq(Psi,g[i],g[i+1]) for i in range(len(g)-1) if v[i]*v[i+1]<0]
    if not roots: return None
    zl=min(roots) if pick=='min' else max(roots)
    # expectations over z
    zp=zz-d; pool=zp<=zl; m=np.where(pool,mu(zl),zp); r=np.where(pool,phi,c*zp)
    Epi=ka*np.sum(f*(s*m-r))*dz; Ex=np.sum(f*(zp-r))*dz
    P0=s*mu(zl)-phi; P1=(s-c)*zl
    return Epi,Ex,dict(phi=phi,zl=zl,frac=np.interp(zl+d,zz,Fc),jump=ka*(P1-P0),roots=roots)
def solve(a,il,guess=(-0.005,0.0)):
    def F(v):
        out=stage(v[0],v[1],a,il)
        if out is None: return [1e3,1e3]
        return [out[0]-v[0],out[1]-v[1]]
    v=fsolve(F,guess,xtol=1e-13); res=stage(v[0],v[1],a,il); return v,res,F(v)
for a,il in [(1,-0.9),(1,-1.1),(1,-1.3),(4,-1.1),(4,-1.3),(4,-1.6)]:
    v,res,fv=solve(a,il)
    if res is None: print(a,il,'no solution'); continue
    print(f"a={a} il={il}: pib={v[0]:.4f} eff floor phi={res[2]['phi']:.3f} frac={res[2]['frac']:.3f} jump pi={res[2]['jump']:+.4f} resid={max(map(abs,fv)):.1e} nroots={len(res[2]['roots'])}")
