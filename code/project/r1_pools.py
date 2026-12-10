# Search for D1-surviving equilibria with an interior pool on the positive side, C=0, uniform prior on [-1,1].
# Structure: L- linear on [0,z1], pool [z1,z2] at rate rp, separating ODE branch on [z2,1] starting at (r2,z2).
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
def run(B,a,z1,z2,verbose=False):
    km=((2*B+a)-np.sqrt(a*a+4*a*B*(1-B)))/(2*B)
    L=lambda r,m,z:(B*m-r)**2+a*(z-r)**2
    FI=lambda z:(B+a)*z/(1+a)
    mp=(z1+z2)/2; r1=B*z1/km; U1=L(r1,z1,z1)
    g=lambda rp:L(rp,mp,z1)-U1
    # rp>r1 with indifference of z1
    grid=np.linspace(r1+1e-9,r1+5,20001); vals=g(grid)
    idx=np.where(np.sign(vals[:-1])!=np.sign(vals[1:]))[0]
    out=[]
    for i in idx:
        rp=brentq(g,grid[i],grid[i+1]); U2=L(rp,mp,z2)
        h=lambda r:L(r,z2,z2)-U2
        g2=np.linspace(rp+1e-9,rp+5,20001); v2=h(g2)
        j2=np.where(np.sign(v2[:-1])!=np.sign(v2[1:]))[0]
        for j in j2:
            r2=brentq(h,g2[j],g2[j+1])
            if r2>FI(z2)+1e-12: continue        # D1 gap condition at z2
            # ODE dZ/dr = (1/B)(1 + a (Z-r)/(B Z - r)) from (r2,z2) up to Z=1
            f=lambda r,Z:[(1/B)*(1+a*(Z[0]-r)/(B*Z[0]-r))]
            ev=lambda r,Z:Z[0]-1; ev.terminal=True
            sing=lambda r,Z:B*Z[0]-r; sing.terminal=True
            sol=solve_ivp(f,[r2,r2+50],[z2],events=[ev,sing],max_step=1e-3,rtol=1e-10,atol=1e-12)
            if len(sol.t_events[0])==0: continue
            rhi=sol.t_events[0][0]
            top_ok = rhi>=FI(1)-1e-9
            # pool-interior deviations into gaps with D1 beliefs
            zs=np.linspace(z1,z2,201); ok=True
            for z in zs:
                Up=L(rp,mp,z)
                for rr in np.linspace(r1,rp,200):
                    if L(rr,z1,z)<Up-1e-10: ok=False
                for rr in np.linspace(rp,r2,200):
                    if L(rr,z2,z)<Up-1e-10: ok=False
            out.append((rp,r2,rhi,top_ok,ok))
    return km,out
for B,a in [(0.5,1.0),(0.5,0.2),(0.8,1.0),(0.3,3.0)]:
    found=0
    for z1 in np.linspace(0.05,0.8,16):
        for z2 in np.linspace(z1+0.02,0.98,16):
            km,out=run(B,a,z1,z2)
            for o in out:
                if o[3] and o[4]: found+=1; ex=(z1,z2,o)
    print(f"B={B} a={a}: candidate pooled equilibria passing local D1 checks: {found}", ("example "+str(ex)) if found else "")
