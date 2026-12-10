"""G2: baseline facts quoted in FIXES.tex: the rho at which K1=(1-rho)(1-beta rho)-sigma kappa rho
changes sign, and an example of a zero of G(q,.) with D<s on the Gaussian branch (q>q_ell).
Run: python3 -I r16_g2_baseline_facts.py"""
from mpmath import mp, mpf, sqrt, findroot
mp.dps=30
b,k,sg=mpf('0.99'),mpf('0.1'),mpf(1)
K1=lambda r:(1-r)*(1-b*r)-sg*k*r
print('K1=0 at rho =',findroot(K1,(mpf('0.5'),mpf('0.9')),solver='bisect'))
def G(q,D,s,rho,a):
    x=b*rho; disc=a*(a+4*D*(1-D))
    u=((2*D+a)+sqrt(disc))/(2*(1+a)); R=(D-u)/(D-1)
    psi=k*(D/s-1)/x; return (1-q)*psi*(1-x*R)+q*(psi*K1(rho)-k)
for s,rho,a in [(mpf('0.5'),mpf('0.9'),mpf(1)),(mpf('0.5'),mpf('0.8'),mpf(1)),(mpf('0.8'),mpf('0.9'),mpf(1))]:
    ql=(1-b*rho)/(rho*(1-b*rho+sg*k)); qs=(1-s)*(1-b*rho)/(rho*(s*b+(1-s)*(1-b*rho+sg*k)))
    Dlo=(1-sqrt(1+a))/2
    found=None
    for i in range(1,200):
        q=ql+(1-ql)*mpf(i)/200
        grid=[Dlo+(s-Dlo)*mpf(j)/2000 for j in range(1,2000)]
        v=[G(q,D,s,rho,a) for D in grid]
        for j in range(len(v)-1):
            if v[j]*v[j+1]<0:
                found=(q,findroot(lambda D:G(q,D,s,rho,a),(grid[j],grid[j+1]),solver='bisect')); break
        if found: break
    print(f's={s} rho={rho} a={a}: q*={float(qs):.4f} q_ell={float(ql):.4f}; first q on a 1/200 grid above q_ell with a zero D<s:',
          None if not found else (float(found[0]),float(found[1])))
