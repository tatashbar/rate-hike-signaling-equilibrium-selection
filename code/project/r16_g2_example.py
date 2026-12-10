"""G2: an example (beta=0.99, sigma*kappa=2) where dG/dD(q_M,D_M)<0: q(D) exceeds q_M inside (s,D_M).
Run: python3 -I r16_g2_example.py"""
from mpmath import mp, mpf, sqrt, findroot
mp.dps=30
def setup(s,rho,a,b=mpf('0.99'),k=mpf('0.1'),sg=mpf(20)):
    x=b*rho; K1=(1-rho)*(1-x)-sg*k*rho
    def W(D):
        y=1-D; S=sqrt(a*a+4*a*y*(1-y)); return 1-x+x*2*y/(2*y+a+S)
    psi=lambda D: k*(D-s)/(s*x)
    G=lambda q,D: (1-q)*psi(D)*W(D)+q*(psi(D)*K1-k)
    qof=lambda D: W(D)/(W(D)+x*s/(D-s)-K1)
    return G,qof
s,rho,a=mpf('0.1'),mpf('0.5'),mpf(1)
G,qof=setup(s,rho,a); DM=1-rho*(1-s)
qM=qof(DM)
print('s=1/10 rho=1/2 a=1 beta=0.99 sigma=20 kappa=0.1: D_M=',DM,' q_M=',qM)
Ds=[s+(DM-s)*mpf(i)/200 for i in range(1,201)]
qs=[qof(D) for D in Ds]; i=max(range(200),key=lambda j:qs[j])
print('max of q(D) on (s,D_M):',qs[i],'at D=',Ds[i])
dG=mp.diff(lambda D:G(qM,D),DM); print('dG/dD(q_M,D_M)=',dG)
D1=findroot(lambda D:G(qM,D),(s+mpf('1e-4'),Ds[i]),solver='bisect'); print('other zero of G(q_M,.) in (s,D_M):',D1)
for qq in [qM*mpf('0.999'),qM*mpf('1.001')]:
    zs=[]
    grid=[s+(DM-s)*mpf(j)/4000 for j in range(1,4001)]
    v=[G(qq,D) for D in grid]
    for j in range(len(v)-1):
        if v[j]*v[j+1]<0: zs.append(findroot(lambda D:G(qq,D),(grid[j],grid[j+1]),solver='bisect'))
    print('q=',qq,' zeros in (s,D_M):',[float(z) for z in zs])
