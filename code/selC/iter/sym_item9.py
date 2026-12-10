"""Exact checks for the item-9 proposition.  Run: python3 -I sym_item9.py > sym_item9.out
(1) pool loss minus conventional loss of type z equals a u ((z-y)^2 - eps^2), using the root equation;
(2) the gain of a pooled type at (r,m) is affine in z (curvature cancels);
(3) the maximizer over z of the conventional gain at r=c y', m=y'+x is y' - (C/u) x."""
import sympy as sp
D, C, a, u, y, e, z, r, m, yp, x = sp.symbols('D C a u y epsilon z r m yp x', real=True)
B = D + C; c = u + C; K = a*(1-u)
root = sp.Eq((1+a)*u**2 - (2*D+a)*u + D**2, 0)
Lam = (u-D)*y; mp = y + (Lam - sp.sqrt(Lam**2 - a*u*e**2))/D; rp = u*y + C*mp
L = lambda r_, m_, z_: (B*m_ - r_)**2 + a*(z_ + C*m_ - r_)**2
pool = L(rp, mp, z); conv = L(c*z, z, z)
diff = sp.expand(pool - conv - a*u*((z-y)**2 - e**2))
# reduce with the root equation: a = (u-D)^2/(u(1-u))
asub = sp.solve(root, a)[0]
print('(1) pool - conv - a u ((z-y)^2-eps^2) =', sp.simplify(diff.subs(a, asub)))
print('    conv loss = K z^2:', sp.simplify((conv - K*z**2).subs(a, asub)))
Ustar_pool = K*z**2 + a*u*((z-y)**2 - e**2)
gpool = sp.expand(Ustar_pool - L(r, m, z))
print('(2) d^2/dz^2 of pooled gain =', sp.simplify(sp.diff(gpool, z, 2)))
gconv = K*z**2 - L(c*yp, yp + x, z)
zs = sp.solve(sp.diff(gconv, z), z)[0]
print('(3) argmax_z conventional gain =', sp.simplify(zs - (yp - C/u*x)), '(0 means y\' - (C/u)x)')
print('    d^2/dz^2 conventional gain =', sp.simplify(sp.diff(gconv, z, 2)), ' (= -2au)')
# (A): L(r,z2,z2) < L(c z2, z2, z2) iff r in ((2cFI - c) z2, c z2); cFI=(B+a(1+C))/(1+a); c > cFI iff b>0
cFI = (B + a*(1+C))/(1+a)
q = sp.expand(L(r, z, z) - L(c*z, z, z))
print('(A) L(r,z,z)-L(cz,z,z) factorization:', sp.factor(q))
print('    (1+a)(c - cFI) - b =', sp.simplify((1+a)*(c - cFI) - ((1+a)*u - D - a)))
