# Stage game G(B,0,a) with hard floor r>=rl. Candidate: pool [lo,zb] at rl, r=c z on (zb,hi].
# Check PBE with D1 off-path beliefs on a fine grid of rates; report liftoff inflation jump.
import numpy as np
from scipy.optimize import brentq
def up(D,a): return ((2*D+a)+np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a))
def setup(dens):
    if dens=='unif': lo,hi=-1.,1.; g=lambda z: np.ones_like(z)/2
    else: lo,hi=-2.,2.; g=lambda z:(2-np.abs(z))/4
    zz=np.linspace(lo,hi,40001); G=np.cumsum(g(zz))*(zz[1]-zz[0]); M=np.cumsum(zz*g(zz))*(zz[1]-zz[0])
    mu=lambda z: np.interp(z,zz,M)/np.maximum(np.interp(z,zz,G),1e-300)
    return lo,hi,mu
def analyze(B,a,rl,dens='unif',verbose=False):
    lo,hi,mu=setup(dens); c=up(B,a); K=(B-c)**2+a*(1-c)**2
    L=lambda r,m,z:(B*m-r)**2+a*(z-r)**2
    Psi=lambda z: L(rl,mu(z),z)-K*z*z
    zs=np.linspace(max(rl/c,lo+1e-6),0,4001); v=Psi(zs)
    roots=[brentq(Psi,zs[i],zs[i+1]) for i in np.where(np.diff(np.sign(v))!=0)[0]]
    out=[]
    for zb in roots:
        m_p=mu(zb)
        U=lambda z: np.where(z<=zb,L(rl,m_p,z),K*z*z)
        types=np.linspace(lo,hi,2001); Ut=U(types)
        rates=np.concatenate([np.linspace(rl,c*hi+2,6001)])
        worst=0.0
        for r in rates:
            if r==rl: m=m_p
            elif c*zb<r<=c*hi: m=r/c
            else:
                slack=Ut-a*(types-r)**2
                m=types[np.argmax(slack)]   # D1 belief (nested sets by slack)
            gain=Ut-L(r,m,types)          # positive = profitable deviation
            worst=max(worst,gain.max())
        P0=B*m_p-rl; P1=(B-c)*zb
        out.append(dict(zb=zb,rhat=c*zb,maxgain=worst,P0=P0,P1=P1,jump=P1-P0))
    return c,out
if __name__=='__main__':
    for dens in ('unif','tri'):
      for B in (0.3,0.5,0.8):
        for a in (0.25,1,4):
          for rl in (-0.3,-0.6,-0.9) if dens=='unif' else (-0.6,-1.2,-1.8):
            c,out=analyze(B,a,rl,dens)
            s=' | '.join(f"zb={o['zb']:.3f} maxgain={o['maxgain']:.1e} jump={o['jump']:+.4f}" for o in out) or 'no candidate'
            print(f"{dens} B={B} a={a} rl={rl} c={c:.3f}: {s}",flush=True)
