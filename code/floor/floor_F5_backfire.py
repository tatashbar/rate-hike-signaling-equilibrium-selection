"""Where do Theorem F5 separating D1 profiles backfire? Backfire for C=0 separating play iff r'(z) < B."""
import numpy as np
from scipy.integrate import solve_ivp
def cc(B,a): return ((2*B+a)+np.sqrt((2*B+a)**2-4*(1+a)*B*B))/(2*(1+a))
for B,a in [(0.5,1),(0.3,1),(0.8,1),(0.5,4)]:
    c=cc(B,a); um=B*B/((1+a)*c); FI=lambda z:(B+a)*z/(1+a); lo,hi=-1,1
    f=lambda z,r:[B*(r[0]-B*z)/((1+a)*(r[0]-FI(z)))]
    for rl in [um*lo*0.9999, -0.5*abs(um*lo), 0.0]:
        s=solve_ivp(f,(lo,hi),[rl],rtol=1e-12,atol=1e-14,dense_output=True)
        Z=np.linspace(lo,hi,20001); R=s.sol(Z)[0]; Rp=np.array([f(z,[r])[0] for z,r in zip(Z,R)])
        bf=Rp<B; zs=Z[bf]
        resp=(B-Rp)/Rp  # d(pi/kappa)/dr along the profile
        print(f'B={B} a={a} r_l={rl:+.3f}: backfire share {bf.mean():.2f}, backfire set z in [{zs.min():+.3f},{zs.max():+.3f}], max response per unit rate {resp.max():+.2f} (conventional {(B-c)/c:+.2f})')
