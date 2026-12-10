"""G2: interval certificate (mpmath.iv, outward rounding) that d/dD G(q_M, D_M) > 0 at the
paper's parameter points. By the concavity proposition this is equivalent to: the unique zero
D(q) in (s, D_M) tends to D_M as q -> q_M, and q(D) is strictly increasing on (s, D_M).
Also a float scan of the sign over the baseline grid.  Run: python3 -I r16_g2_cert.py"""
from mpmath import iv, mpf
import numpy as np
iv.prec=200
def enc(s,rho,a,beta=iv.mpf('0.99'),kap=iv.mpf('0.1'),sig=iv.mpf(1)):
    s,rho,a=iv.mpf(s),iv.mpf(rho),iv.mpf(a)
    x=beta*rho; DM=1-rho*(1-s); y=1-DM
    S=iv.sqrt(a*a+4*a*y*(1-y)); E=2*y+a+S
    phi=2*y/E; dphi=2*a/(S*E)
    W=1-x+x*phi; psi=kap*(DM-s)/(s*x); dpsi=kap/(s*x)
    K1=(1-rho)*(1-x)-sig*kap*rho
    G0=psi*W; G1=psi*K1-kap
    dG0=dpsi*W-psi*x*dphi          # d/dD of psi*W, W'(D)=-x*phi'(1-D)
    dG1=dpsi*K1
    return G0,G1,dG0,dG1
pts=[('0.5','0.5','1'),('0.5','0.5','10'),('0.8','0.5','1'),('0.8','0.5','10'),('0.5','0.8','1'),('0.5','0.8','10'),
     ('0.8','0.8','1'),('0.8','0.8','10'),('0.95','0.5','1'),('0.95','0.5','10')]
pts+= [('0.5',r,a) for r in ('0.5','0.7','0.9') for a in ('0.5','1','4')]
pts+= [('0.1','0.9','0.1'),('0.5','0.8','5'),('0.2','0.8','1')]
allok=True
for s,r,a in pts:
    G0,G1,dG0,dG1=enc(s,r,a)
    if G1.b<0:
        qM=G0/(G0-G1); d=(1-qM)*dG0+qM*dG1
        ok=d.a>0; allok&=ok
        print(f's={s:4} rho={r:4} a={a:4}  q_M in [{float(qM.a):.6f},{float(qM.b):.6f}]  dG/dD(q_M,D_M) in [{float(d.a):.6e},{float(d.b):.6e}]  certified>0: {ok}')
    else:
        print(f's={s:4} rho={r:4} a={a:4}  G(1,D_M)>=0 not certified negative (q_M=inf or undecided): G1 in [{float(G1.a):.4e},{float(G1.b):.4e}]')
print('all certified:',allok)
# float scan, baseline
bad=0;tot=0;worst=None
for rho in np.linspace(0.02,0.98,97):
  for s in np.linspace(0.02,0.98,97):
    for a in 10**np.linspace(-3,3,25):
      x=0.99*rho; DM=1-rho*(1-s); y=1-DM; S=np.sqrt(a*a+4*a*y*(1-y)); E=2*y+a+S
      W=1-x+x*2*y/E; psi=0.1*(DM-s)/(s*x); dpsi=0.1/(s*x); K1=(1-rho)*(1-x)-0.1*rho
      G0=psi*W; G1=psi*K1-0.1
      if G1<0:
        tot+=1; qM=G0/(G0-G1); d=(1-qM)*(dpsi*W-psi*x*2*a/(S*E))+qM*dpsi*K1
        if d<=0: bad+=1; worst=(rho,s,a,d)
print('baseline float grid: cases with q_M<inf',tot,'with dG/dD(q_M,D_M)<=0:',bad,worst)
