"""G2: symbolic identities behind the concavity proof of the fixed-point function.
Run: python3 -I r16_g2_symbolic.py"""
import sympy as sp
D,a,y,s,b,rho,k,sg,q,tau=sp.symbols('D a y s beta rho kappa sigma q tau',positive=True)
S=sp.sqrt(a**2+4*a*y*(1-y))
E=2*y+a+S
# (1) conventional root and 1-R
uplus=((2*D+a)+sp.sqrt(a*(a+4*D*(1-D))))/(2*(1+a))
print('(1) root check (1+a)u^2-(2D+a)u+D^2 at u_+ :', sp.simplify(sp.expand((1+a)*uplus**2-(2*D+a)*uplus+D**2)))
Sd=sp.sqrt(a*(a+4*D*(1-D)))
lhs=1-uplus; rhs=2*(1-D)**2/(2*(1-D)+a+Sd)
print('(1) 1-u_+ - 2(1-D)^2/(2(1-D)+a+S) =', sp.simplify(sp.radsimp(lhs-rhs)))
# numeric spot check of the same identity
import random
random.seed(16)  # fixed seed, so that the spot checks are reproducible
for _ in range(5):
    Dv=random.uniform(-0.3,1.0); av=random.uniform(0.01,20)
    if av*(av+4*Dv*(1-Dv))<0: continue
    print('    num:', float((lhs-rhs).subs({D:Dv,a:av})))
phi=2*y/E
# (2) phi'
p1=sp.diff(phi,y)
print('(2) phi\' - 2a/(S E) =', sp.simplify(p1-2*a/(S*E)))
# (3) key identity
p2=sp.diff(phi,y,2)
Z=E*(2*a**2+2*a*(1-y)*(1+2*y))+2*(1-y)*S*(S+a*(1-2*y))
print('(3) 2phi\'-(1-y)phi\'\' - 2a Z/(S^3 E^2) =', sp.simplify(2*p1-(1-y)*p2-2*a*Z/(S**3*E**2)))
# (4) second derivative of G0 = psi*(1-beta*rho*R) with R = 1-phi(1-D)
psi=k*(D-s)/(s*b*rho)
phiD=phi.subs(y,1-D)
G0=psi*(1-b*rho*(1-phiD))
G0pp=sp.diff(G0,D,2)
target=(k/s)*((D-s)*sp.diff(phi,y,2)-2*sp.diff(phi,y)).subs(y,1-D)
print('(4) G0\'\' - (kappa/s)[(D-s)phi\'\'-2phi\'] =', sp.simplify(G0pp-target))
# (5) q_low algebra: (1-q)(1-x)+q K1 >=0  <=>  q <= (1-x)/(rho(1-x+sigma kappa))
x=b*rho; K1=(1-rho)*(1-x)-sg*k*rho
print('(5) 1-x-K1 - rho(1-x+sigma kappa) =', sp.simplify(1-x-K1-rho*(1-x+sg*k)))
qstar=(1-s)*(1-x)/(rho*(s*b+(1-s)*(1-x+sg*k)))
qlow=(1-x)/(rho*(1-x+sg*k))
print('(5) 1/q* - 1/q_low =', sp.simplify(1/qstar-1/qlow), '(positive, so q* < q_low)')
# (6) G(q,1) closed form and q*
G1=psi*((1-rho)*(1-x)-sg*k*rho)-k
Gq1=((1-q)*G0+q*G1).subs(D,1).subs(y,0)
Gq1=sp.simplify(((1-q)*G0+q*G1).subs(D,1))
ps=k*(1-s)/(s*b*rho)
print('(6) G(q,1) - [psi*(1-x)(1-q rho)-q kappa(1+sigma rho psi*)] =', sp.simplify(Gq1-(ps*(1-x)*(1-q*rho)-q*k*(1+sg*rho*ps))))
print('(6) G(q*,1) =', sp.simplify(Gq1.subs(q,qstar)))
