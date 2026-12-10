# Lemma O check: branches through (m0, r0 +/- eps) are increasing, can satisfy global IC, backfire on one side, and fail D1 at an end.
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
rng=np.random.default_rng(7); lo,hi=-1.0,1.0; stats=dict(n=0,incr=0,ic=0,backfire=0,d1fail=0,sideok=0)
for trial in range(300):
    B=rng.uniform(0.3,0.95); C=rng.uniform(0,0.4)*B; a=10**rng.uniform(-1,1)
    A1,A2,w1,w2=rng.uniform(-0.03,0.03,4).tolist()+[]; w1,w2=rng.uniform(1,4,2)
    H=lambda m:B*m+A1*np.sin(w1*m); Hd=lambda m:B+A1*w1*np.cos(w1*m)
    G=lambda m:C*m+A2*(1-np.cos(w2*m))/w2**2*w2; Gd=lambda m:C+A2*np.sin(w2*m)
    Dl=lambda m:Hd(m)-Gd(m); mm=np.linspace(lo,hi,2001)
    if not (Gd(mm).min()>=0 and Dl(mm).min()>0 and Dl(mm).max()<1): continue
    Delta=lambda m:m+G(m)-H(m); m0=brentq(Delta,lo,hi); r0=H(m0)
    for sgn in (+1,-1):
        eps=0.02*sgn; stats['n']+=1
        f=lambda m,r:[(Hd(m)*(H(m)-r[0])+a*Gd(m)*(m+G(m)-r[0]))/((H(m)-r[0])+a*(m+G(m)-r[0]))]
        R=solve_ivp(f,[m0,hi],[r0+eps],rtol=1e-10,atol=1e-12,dense_output=True); L=solve_ivp(f,[m0,lo],[r0+eps],rtol=1e-10,atol=1e-12,dense_output=True)
        if R.status!=0 or L.status!=0: continue
        ms=np.linspace(lo,hi,4001); r=np.where(ms>=m0,R.sol(np.maximum(ms,m0))[0],L.sol(np.minimum(ms,m0))[0])
        rp=np.gradient(r,ms)
        stats['incr']+=rp.min()>0; stats['ic']+=(rp-Gd(ms)).min()>=-1e-6; stats['backfire']+=(rp-Hd(ms)).min()<0
        rFI=lambda m:(H(m)+a*(m+G(m)))/(1+a)
        # lemma O: eps>0 -> r>H on [lo,m0] and r(lo)>rFI(lo); eps<0 -> r<H on [m0,hi] and r(hi)<rFI(hi)
        if sgn>0: ok=(r[ms<=m0]-H(ms[ms<=m0])).min()>0 and r[0]>rFI(lo)
        else: ok=(r[ms>=m0]-H(ms[ms>=m0])).max()<0 and r[-1]<rFI(hi)
        stats['sideok']+=ok
        # D1 failure: end type gains by moving rate toward its FI rate with its own belief
        if sgn>0: z=lo; rr=r[0]; alt=rFI(lo)
        else: z=hi; rr=r[-1]; alt=rFI(hi)
        Lz=lambda x:(H(z)-x)**2+a*(z+G(z)-x)**2
        stats['d1fail']+=Lz(alt)<Lz(rr)
print(stats)
