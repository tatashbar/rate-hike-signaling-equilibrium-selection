# Symbolic checks of lem:bfband, eq:rhoODE, the three Q facts, vertex, N(cFI), and the kappa closed form.
import sympy as sp, mpmath as mp, random
B,C,a,z,r,rho=sp.symbols('B C a z r rho',real=True)
D=B-C; s=1+C; cFI=(B+a*(1+C))/(1+a)
P=B*z-r; Q=(1+C)*z-r
rp=(B*P+a*C*Q)/(P+a*Q)        # local IC at m=z
print('[1] P+aQ - (1+a)(cFI z - r) =',sp.simplify(P+a*Q-(1+a)*(cFI*z-r)))
lhs=(rp-B).subs(r,rho*z); rhs=-a*D*(1+C-rho)/((1+a)*(cFI-rho))
print('[2] lem:bfband identity:',sp.simplify(lhs-rhs))
print('[3] cFI-(1+C)-(D-1)/(1+a) =',sp.simplify(cFI-s-(D-1)/(1+a)))
Qp=(1+a)*rho**2-(2*B+2*a*C+a)*rho+B**2+a*C*(1+C)
print('[4] z drho/dz identity:',sp.simplify((rp.subs(r,rho*z)-rho)-Qp/((1+a)*(cFI-rho))))
print('[5] Q(s)-(D-1)^2 =',sp.simplify(Qp.subs(rho,s)-(D-1)**2))
print('[6] Q(cFI)-aD(D-1)/(1+a) =',sp.simplify(Qp.subs(rho,cFI)-a*D*(D-1)/(1+a)))
print('[7] disc-a(a-4D(D-1)) =',sp.simplify(sp.discriminant(Qp,rho)-a*(a-4*D*(D-1))))
vert=(2*B+2*a*C+a)/(2*(1+a)); print('[8] vertex - s - (2(D-1)-a)/(2(1+a)) =',sp.simplify(vert-s-(2*(D-1)-a)/(2*(1+a))))
N=B**2+a*C*(1+C)-(B+a*C)*rho
print('[9] r\' = N/((1+a)(cFI-rho)):',sp.simplify(rp.subs(r,rho*z)-N/((1+a)*(cFI-rho))))
print('[10] N(cFI)-aD(D-1)/(1+a) =',sp.simplify(N.subs(rho,cFI)-a*D*(D-1)/(1+a)))
# root of N vs B: N(B)
print('[11] N(B) =',sp.factor(sp.simplify(N.subs(rho,B))))
# min over r of L at belief m
m=sp.symbols('m'); L=(B*m-r)**2+a*(z+C*m-r)**2
rs=sp.solve(sp.diff(L,r),r)[0]; print('[12] min_r L(r,m,z) - a(Dm-z)^2/(1+a) =',sp.simplify(L.subs(r,rs)-a*(D*m-z)**2/(1+a)))
# kappa closed form vs integral, mpmath, independent
mp.mp.dps=30
def kap_int(Bv,Cv,av):
    Dv=Bv-Cv; cf=(Bv+av*(1+Cv))/(1+av); sv=1+Cv
    q=lambda x:(1+av)*x**2-(2*Bv+2*av*Cv+av)*x+Bv**2+av*Cv*(1+Cv)
    I=mp.quad(lambda x:(1+av)*(cf-x)/q(x),[sv,cf]); return mp.e**(-I)
def kap_cf(Bv,Cv,av):
    Dv=Bv-Cv; pre=mp.sqrt(av*Dv/((1+av)*(Dv-1))); d=4*Dv*(Dv-1)-av
    if d>0:
        mu=mp.sqrt(av*d); E=(av/mu)*(mp.atan(av/mu)+mp.atan((2*(Dv-1)-av)/mu))
    else:
        nu=mp.sqrt(av*(av-4*Dv*(Dv-1))); E=av/(2*nu)*mp.log(abs((av-nu)*(av-2*(Dv-1)+nu)/((av+nu)*(av-2*(Dv-1)-nu))))
    return pre*mp.e**(-E)
random.seed(7); mx=0; worst=None
for i in range(3000):
    Dv=1+10**random.uniform(-3,1); Cv=random.uniform(0,3); av=10**random.uniform(-3,3); Bv=Dv+Cv
    k1=kap_int(Bv,Cv,av); k2=kap_cf(Bv,Cv,av); e=abs(k1-k2)/k1
    assert 0<k1<1
    if e>mx: mx=e; worst=(Bv,Cv,av,k1,k2)
print('[13] kappa closed form vs mpmath integral, 3000 draws (D-1 in [1e-3,10], a in [1e-3,1e3]): max rel err',mx,'at',worst)
# near-degenerate a=4D(D-1)
for Dv in (1.2,2.0,3.5):
    av0=4*Dv*(Dv-1)
    for eps in (1e-6,-1e-6):
        av=av0*(1+eps); print('   a=4D(D-1)(1%+.0e) D=%.2f: int %.12f  closed %.12f'%(eps,Dv,float(kap_int(Dv+.2,.2,av)),float(kap_cf(Dv+.2,.2,av))))
# kappa independent of C?
print('[14] kappa at D=1.5,a=1 for C=0,0.5,2:',[float(kap_int(1.5+c,c,1.0)) for c in (0,.5,2)])
