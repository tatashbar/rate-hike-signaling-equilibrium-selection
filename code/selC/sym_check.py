# Symbolic checks (sympy) for Lemmas S1, S2 and the gap-belief formula (Lemma S4).
import sympy as sp
r,m,z,B,C,a,u,y,x,w,zp,wp=sp.symbols('r m z B C a u y x w zp wp',real=True)
D=B-C
L=(B*m-r)**2+a*(z+C*m-r)**2
# S1: in w=r-Cm, L=(Dm-w)^2+a(z-w)^2
print("S1 coords:",sp.simplify(L.subs(r,w+C*m)-((D*m-w)**2+a*(z-w)**2)))
# S2: L = k2 (m-cz)^2 + a(Dr-Bz)^2/k2
k2=B**2+a*C**2; cz=((B+a*C)*r-a*C*z)/k2
print("S2 parabola:",sp.simplify(sp.expand(L-(k2*(m-cz)**2+a*(D*r-B*z)**2/k2))))
# Gap formula. Root: (1+a)u^2-(2D+a)u+D^2=0 ; c=C+u ; K=a(1-u) ; b=(1+a)u-D-a
c=C+u; K=a*(1-u); b=(1+a)*u-D-a
root=(1+a)*u**2-(2*D+a)*u+D**2
gain=K*z**2-L.subs({r:c*y,m:y+x})
# maximiser in z
zs=sp.solve(sp.diff(gain,z),z)[0]
print("argmax z:",sp.simplify(zs-(y-C*x/u)), "(should be 0 modulo nothing)")
G=sp.simplify(gain.subs(z,zs))
Gclaim=2*b*c*(y+x)*x-c**2*x**2*((1+a)*u-a)/u
diff=sp.together(sp.expand(G-Gclaim))
num=sp.numer(diff)
print("G - Gclaim reduces to 0 mod root:",sp.simplify(sp.rem(sp.expand(num),sp.expand(root),u)))
# second-order: coefficient of z^2 in gain is -a u (negative) after using root? check d2 gain/dz2
print("d2gain/dz2:",sp.simplify(sp.diff(gain,z,2)))
# denominator identity: c((1+a)u-a)-2bu = D^2 + C((1+a)u-a) mod root
den=c*((1+a)*u-a)-2*b*u-(D**2+C*((1+a)*u-a))
print("denominator identity mod root:",sp.simplify(sp.rem(sp.expand(den),sp.expand(root),u)))
# zR/y = D^2 c/(u (D^2+C((1+a)u-a)))
xbar=2*b*u*y/(D**2+C*((1+a)*u-a))
zR=y-C*xbar/u
e=sp.together(zR-y*D**2*c/(u*(D**2+C*((1+a)*u-a))))
print("zR closed form mod root:",sp.simplify(sp.rem(sp.expand(sp.numer(e)),sp.expand(root),u)))
# G(xbar)=0
print("G(xbar)=0 mod root:",sp.simplify(sp.rem(sp.expand(sp.numer(sp.together(Gclaim.subs(x,xbar)))),sp.expand(root),u)))
# S3 identity: g_hi - g_z with U(z)=Ut(z)+a z^2 ; L - a z^2 = phi(wt,m)-2 a z wt
wt=r-C*m
print("S3 L-az^2 linear in z:",sp.simplify(sp.expand(L-a*z**2-((D*m-wt)**2+a*wt**2-2*a*z*wt))))
