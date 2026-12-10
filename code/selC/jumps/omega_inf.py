# Infimum of Omega(D,a) over D in (0,1): compares a fine interior grid with the two end limits
# D->0: 2(1+sqrt(1+a))/(1+a);  D->1: sqrt(a)/(sqrt(a)-1)^2.  Omega as in Prop. jumpsJ.
from mpmath import mp, mpf, sqrt
mp.dps=30
def u0(D,a): return (D+a)/(1+a)
def eta(D,a):
    A=a/(1+a); Bq=2*(u0(D,a)-D); Cq=-(1+a)*u0(D,a)**2
    return (-Bq+sqrt(Bq*Bq-4*A*Cq))/(2*A)
def Om(D,a):
    e=eta(D,a); return mp.inf if e<=2*D else (2*u0(D,a)-D)/(e-2*D)
Ds=[mpf(10)**(-6+5.9*i/600) for i in range(601)]+[1-mpf(10)**(-6+5.9*i/600) for i in range(601)]
for a in ['0.5','1','2','4','10']:
    a=mpf(a); e0=2*(1+sqrt(1+a))/(1+a); e1=sqrt(a)/(sqrt(a)-1)**2 if a!=1 else mp.inf
    m=min(Om(D,a) for D in Ds)
    print(f"a={float(a):5}: grid min {float(m):.4f}  limit D->0 {float(e0):.4f}  limit D->1 {float(e1):.4f}  inf={float(min(e0,e1)):.4f}")
