# Round 3: exact identities behind Lemma BF (belief-free deterrence) and Lemma TD (top domination).
import sympy as sp
B,C,a,u,z,m,r,D,eps,hi=sp.symbols('B C a u z m r D epsilon hi',real=True)
c=u+C; Bv=D+C
L=(Bv*m-r)**2+a*(z+C*m-r)**2
root=(D-u)**2-a*u*(1-u)                    # linear-equilibrium condition
K=a*(1-u)
t=r-c*m; d=z-m; beta1=(D-u)+a*(1-u)
E=a*u*d**2+(1+a)*t**2-2*t*(a*d+beta1*m)
diff=sp.expand(L-K*z**2-E)
# diff must vanish modulo root: diff = lambda*root for some polynomial lambda
q,rem=sp.div(sp.Poly(diff,u),sp.Poly(sp.expand(root),u))
print("L-Kz^2-E reduced mod root eq (should be 0):",sp.simplify(rem.as_expr()))
print("U*(z)=L(cz,z,z) equals K z^2 mod root:",sp.simplify(sp.div(sp.Poly(sp.expand(L.subs({r:c*z,m:z})-K*z**2),u),sp.Poly(sp.expand(root),u))[1].as_expr()))
# Conventional root is at least u0=(D+a)/(1+a) when 0<=D<=1: G(u0)=aD(D-1)/(1+a)
G=(1+a)*u**2-(2*D+a)*u+D**2
u0=(D+a)/(1+a)
print("G(u0) =",sp.factor(G.subs(u,u0)))
# PSD condition (a+b)^2 <= a u (1+a), b=-beta1, equals u(1+a) <= a+2D after using root
bb=-beta1
expr=sp.expand(a*u*(1+a)-(a+bb)**2)
print("au(1+a)-(a+b)^2 mod root:",sp.factor(sp.div(sp.Poly(expr,u),sp.Poly(sp.expand(root),u))[1].as_expr()))
print("check equals a*(a+2D-(1+a)u):",sp.simplify(sp.div(sp.Poly(expr,u),sp.Poly(sp.expand(root),u))[1].as_expr()-a*(a+2*D-(1+a)*u))==0)
# Top domination: E_hi(m)-E_z(m) at r=c*hi+eps
zz=sp.symbols('zz')
Ehi=E.subs({z:hi,r:c*hi+eps}); Ez=E.subs({z:zz,r:c*hi+eps})
print("E_hi-E_z =",sp.factor(sp.expand(Ehi-Ez)))
