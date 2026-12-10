# Symbolic checks for the all-C pooling theorem.
import sympy as sp
D,a,u,C,y,e,z,m,r=sp.symbols('D a u C y e z m r',real=True)
B=D+C; c=C+u; K=a*(1-u)
root=(1+a)*u**2-(2*D+a)*u+D**2
L=lambda r,m,z:(B*m-r)**2+a*(z+C*m-r)**2
# 1. a*u*(1-u) - (u-D)^2 is -root
print("1:",sp.simplify(a*u*(1-u)-(u-D)**2+root))
# 2. pool: w_p=u*y, indifference at z1,z2 reduces to (D m - u y)^2 = a u ((1-u) y^2 - e^2)
wp=u*y; rp=wp+C*m
for zz in (y-e,y+e):
    expr=sp.expand(L(rp,m,zz)-K*zz**2-((D*m-u*y)**2-a*u*((1-u)*y**2-e**2)))
    print("2:",sp.simplify(expr))
# 3. H(z)=L(rp,m,z)-K z^2 has leading coefficient a*u in z
H=sp.expand(L(rp,m,z)-K*z**2); print("3:",sp.Poly(H,z).LC())
# 4. conventional IC: L(c z',z',z) - K z^2 = (quadratic in z') ; at z'=z equals root*z^2
zp=sp.symbols('zp'); E=sp.expand(L(c*zp,zp,z)-K*z**2)
print("4: value at z'=z minus root*z^2:",sp.simplify(E.subs(zp,z)+root*z**2*0 - sp.expand((C*z+u*z-B*z)**2+a*(z-u*z)**2-K*z**2)))
print("4b: d/dz' at z'=z  =",sp.factor(sp.diff(E,zp).subs(zp,z)))
print("4c: second derivative in z' =",sp.simplify(sp.diff(E,zp,2)))
# 5. witness margin: Gamma(x)=c x[2 b y - x(ck-2b)] at x=-(1-zeta) y
