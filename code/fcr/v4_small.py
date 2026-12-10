"""Checks of several smaller claims. Exact sympy where possible."""
import sympy as sp
D,u,s,a,B,C,psi,beta,rho,kappa,sigma,p,z,m,r,lo,w,eps,lam = sp.symbols('D u s a B C psi beta rho kappa sigma p z m r lo w epsilon lambda', real=True)
ok=lambda e: sp.simplify(e)==0
# --- Finding 11, Prop reduction: unconstrained outcomes
A=sp.Symbol('A'); delta=sp.Symbol('delta')
e_=(1-D)*delta
pi_k = (D-u)*(z-delta)    # claimed scaled inflation on path
r_ = (u+C)*(z-delta)+(1+C)*delta
Bm = (C+D)  # B = C + D
print('F11 reduction pi/kappa:', ok(Bm*z+e_-r_-pi_k))
print('F11 reduction x+nu:', ok(z+C*z-r_-(1-u)*(z-delta)))
R=(D-u)/(D-1)
print('F11 R-1=(1-u)/(D-1):', ok(R-1-(1-u)/(D-1)))
# Lemma C: psi_u = beta rho psi + kappa chi_u
chi_u=(1-u)*beta*rho*psi/(kappa*(D-1))
print('F11 Lemma C psi_u identity:', ok(beta*rho*psi*R-(beta*rho*psi+kappa*chi_u)))
# Thm A3: D_M from (D-s) rho <= (1-D)(1-rho)
print('F11 D_M:', sp.solve(sp.Eq((D-s)*rho,(1-D)*(1-rho)),D))
# delta = e/(1-D) with beta rho psi/kappa = D/s-1
print('F11 shift:', ok(((D/s-1)*p)/(1-D)-(D-s)*p/(s*(1-D))))
# --- Lemma U weight
t=sp.Symbol('t'); F=sp.Function('F'); y=sp.Symbol('y')
expr=sp.integrate(sp.diff(y-1+(2-y)*t,y)*1,(t,0,1))   # derivative of argument integrates to weight of F'
print('F11 Lemma U total weight:', sp.integrate(1-t,(t,0,1)))
# --- Prop Lambda derivatives
Phi=a*D*(1-lam)/((1+a)*lam-a)-lam*(1-D)
print('F11 Phi_lambda:', ok(sp.diff(Phi,lam)-(-a*D/((1+a)*lam-a)**2-(1-D))))
print('F11 Phi_D:', ok(sp.diff(Phi,D)-(a*(1-lam)/((1+a)*lam-a)+lam)))
# --- Finding 17: |Delta| grows at rate 1-D <= 1/2 iff D >= 1/2 (trivial); check lemma N Phi_lambda at a=1
Phi1=Phi.subs(a,1)
print('F17 a=1 Phi_lambda:', sp.simplify(sp.diff(Phi1,lam)))
# --- Finding 18: sign of Lemma G domination
rr=sp.Function('rr')
# loss excess G_z = L(r,m,z)-U(z); difference G_z - G_lo = 2a int_lo^z [C(m-w) + r(w) - r] dw
Lz=lambda zz:(B*m-r)**2+a*(zz+C*m-r)**2
dL=sp.expand(Lz(z)-Lz(lo)); claim=sp.integrate(2*a*(w+C*m-r),(w,lo,z))
print('F18 L(z)-L(lo) = 2a int (w+Cm-r):', ok(dL-claim))
print('F18 => (L-U)_z-(L-U)_lo = 2a int [C(m-w)+r(w)-r] dw  (U\'=2a((1+C)w-r(w))); the paper writes the same quantity as L-U, the loss difference')
# --- Finding 20: E-stability limit at D=1 along u_+
Dv=sp.Symbol('Dv',positive=True)
uplus=((2*Dv+a)+sp.sqrt(a*(a+4*Dv*(1-Dv))))/(2*(1+a))
expr=(C+uplus)*(2*Dv*uplus-Dv-uplus)/(uplus*(uplus-Dv))
for av in [sp.Rational(1,2),1,4]:
    lim=sp.limit(expr.subs(a,av),Dv,1,'-')
    print('F20 a=%s limit at D->1-:'%av, sp.simplify(lim))
# --- Finding 19 arithmetic
from fractions import Fraction as Fr
KN=Fr('16.79'); KB=KN/(1-KN*Fr('0.01')); th=Fr('0.015')*(1+KB*Fr('1.2'))
print('F19 K_B=%.5f theta=%.6f ratio 2.9e-3/4.9e-4=%.4f'%(KB,th,2.9e-3/4.9e-4))
# --- Finding 13: R=(u-D)/(1-D) <= 1 for D<1 since u<=1
print('F13 R=(D-u)/(D-1)=(u-D)/(1-D):', ok(R-(u-D)/(1-D)))
# --- 1.58 figure: largest eps at float alpha, eta, Z2=10 divided by h/2=1/63
def close(eps,eta,alpha,Z2,KN=Fr('16.79'),delta=Fr('4.75e-6')):
    KB=KN/(1-KN*eta); t_=1+KB*alpha; th=eps*t_
    if th>=1: return False
    Kc=t_/(1-th); return (1-th)**2-2*Kc*Z2*Kc*delta>0
def largest(eta,alpha,Z2,**k):
    lo_,hi_=0.0,0.1
    for _ in range(50):
        mid=(lo_+hi_)/2
        if close(Fr(mid),Fr(eta),Fr(alpha),Fr(Z2),**k): lo_=mid
        else: hi_=mid
    return lo_
for args in [('0.01','1.2','20'),('0.007','1.124','10'),('0.01','1.2','10')]:
    e_max=largest(*args); print('largest eps eta,alpha,Z2=%s: %.4f -> Lip needed on 64 nodes (h/2=1/63): %.3f, on 128 nodes (h/2=1/127): %.3f'%(args,e_max,e_max*63,e_max*127))
