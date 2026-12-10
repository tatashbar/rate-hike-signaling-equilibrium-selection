# Existence map over floors r_l (uniform [-1,1]): family A (floor pool + linear), family B (bottom pool above floor + linear).
import numpy as np
from scipy.optimize import brentq
from f2 import up
lo=-1.
def famA(B,a,rl):
    c=up(B,a); K=a*(1-c); L=lambda r,m,z:(B*m-r)**2+a*(z-r)**2
    t=rl/c; Psi=lambda z: L(rl,(lo+z)/2,z)-K*z*z
    zs=np.linspace(max(t,lo+1e-9),-1e-9,4001); v=Psi(zs)
    out=[]
    if abs(v[0])<1e-14: out.append(zs[0])
    for i in np.where(np.diff(np.sign(v))!=0)[0]:
        z=brentq(Psi,zs[i],zs[i+1]); out.append(z)
    return [((B-c)*z-(B*(lo+z)/2-rl),z) for z in out]
def famB(B,a,rl):
    c=up(B,a); K=a*(1-c); L=lambda r,m,z:(B*m-r)**2+a*(z-r)**2
    FIlo=(B+a)*lo/(1+a)
    if FIlo>rl: return []
    def roots(z1):
        m=(lo+z1)/2; A2=1+a; A1=-2*(B*m+a*z1); A0=(B*m)**2+a*z1**2-K*z1**2; d=A1*A1-4*A2*A0
        return [] if d<0 else [(-A1-np.sqrt(d))/(2*A2),(-A1+np.sqrt(d))/(2*A2)]
    out=[]
    zz=np.linspace(lo+1e-4,-1e-4,4000)
    for z1 in zz:
        m=(lo+z1)/2
        for rp in roots(z1):
            if rl<rp<=c*z1 and rp>=B*(lo+m)/2 and L(rl,lo,lo)>=L(rp,m,lo):
                out.append(((B-c)*z1-(B*m-rp),z1))
    return out
for B,a in ((0.3,1),(0.5,0.25),(0.5,1),(0.5,4),(0.8,1)):
    c=up(B,a); print(f"\nB={B} a={a} c={c:.3f} FI(lo)={(B+a)*lo/(1+a):.3f}  [floor r_l : #A (J) | B-family z1-range (J-range)]")
    for rl in np.round(np.linspace(-0.95*c,-0.05,12),3):
        A=famA(B,a,rl); Bf=famB(B,a,rl)
        sA=', '.join(f"J={j:+.3f}" for j,_ in A) or '-'
        sB=(f"z1 in [{min(z for _,z in Bf):.3f},{max(z for _,z in Bf):.3f}] J in [{min(j for j,_ in Bf):+.3f},{max(j for j,_ in Bf):+.3f}]") if Bf else '-'
        print(f"  r_l={rl:+.3f}: A: {len(A)} ({sA}) | B: {sB}")
