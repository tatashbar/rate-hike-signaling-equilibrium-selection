import sympy as sp
B,C,a,z,m,r,u,y,rp,mp,zb=sp.symbols('B C a z m r u y r_p m_p zbar',real=True)
D=B-C
L=lambda r,m,z:(B*m-r)**2+a*(z+C*m-r)**2
cFI=(B+a*(1+C))/(1+a); u0=cFI-C
eu=(D+a)-(1+a)*u
# separating point (r,zbar) with r=(C+u)zbar
P=B*zb-(C+u)*zb; e=zb+C*zb-(C+u)*zb
print('[1] P-(D-u)zbar =',sp.simplify(P-(D-u)*zb))
print('[2] e-(1-u)zbar =',sp.simplify(e-(1-u)*zb))
print('[3] P+a e - e(u) zbar =',sp.simplify(P+a*e-eu*zb))
print('[4] u0 = (D+a)/(1+a):',sp.simplify(u0-(D+a)/(1+a)))
# Delta P - Delta e = D (m1-m0) for a fixed type
r0,m0,r1,m1=sp.symbols('r0 m0 r1 m1',real=True)
Pf=lambda r,m:B*m-r; ef=lambda r,m:zb+C*m-r
print('[5] dP-de - D dm =',sp.simplify((Pf(r1,m1)-Pf(r0,m0))-(ef(r1,m1)-ef(r0,m0))-D*(m1-m0)))
# Jacobian of (r,m)->(P,e)
J=sp.Matrix([[sp.diff(Pf(r,m),r),sp.diff(Pf(r,m),m)],[sp.diff(ef(r,m),r),sp.diff(ef(r,m),m)]])
print('[6] det =',sp.simplify(J.det()))
# gain difference: L(r,m,z)-L(r,m,y) = a[(z-v)^2-(y-v)^2], v=r-Cm
v=r-C*m
print('[7] gain-diff identity:',sp.simplify(L(r,m,z)-L(r,m,y)-a*((z-v)**2-(y-v)**2)))
# U(t)-a t^2 for an option (r,mu): affine in t with slope -2a(r-C mu)
t,mu=sp.symbols('t mu',real=True)
print('[8] d/dt[L(r,mu,t)-a t^2] + 2a(r-C mu) =',sp.simplify(sp.diff(L(r,mu,t)-a*t**2,t)+2*a*(r-C*mu)))
# loss at full information rate with own belief
print('[9] L(cFI z,z,z) - a(D-1)^2 z^2/(1+a) =',sp.simplify(L(cFI*z,z,z)-a*(D-1)**2*z**2/(1+a)))
# L(r,z,z) = L(cFI z,z,z) + (1+a)(r-cFI z)^2
print('[10] quadratic in r:',sp.simplify(L(r,z,z)-L(cFI*z,z,z)-(1+a)*(r-cFI*z)**2))
# On the continuation with u>u0: e(u)<0 and 1-u<0 since u0>1 for D>1
print('[11] u0-1 =',sp.factor(u0-1))
# Riley tail edge in band: u<=1 gives e1=(1-u)z>=0 and P1+a e1=e(u)z>0 iff u<u0
