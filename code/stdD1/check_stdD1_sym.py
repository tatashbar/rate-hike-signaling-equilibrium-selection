"""Exact checks for STDD1.tex (Theorem B under standard D1 and the two examples).

C = 0, L(r,m,z) = (B m - r)^2 + a (z - r)^2.
Run: cd /tmp && python3 -I <this file>
"""
import sympy as sp

B, a, c, z, zp, r, m, zb = sp.symbols('B a c z zp r m z_b', real=True)
x, t, d = sp.symbols('x t delta', positive=True)
L = lambda r_, m_, z_: (B*m_ - r_)**2 + a*(z_ - r_)**2

ok = True
def check(name, expr):
    global ok
    e = sp.simplify(expr)
    good = (e == 0)
    ok &= good
    print(f"[{'ok' if good else 'FAIL'}] {name}: {e}")

# Linear roots for C=0: (B-c)^2 = a c (1-c)  <=>  (1+a)c^2-(2B+a)c+B^2=0
root_poly = (1 + a)*c**2 - (2*B + a)*c + B**2
check("root identity", sp.expand((B - c)**2 - a*c*(1 - c) - root_poly))
# Equilibrium loss on a root: L(cz,z,z) = a(1-c) z^2 (uses the root)
Kexpr = sp.expand(L(c*z, z, z) - a*(1 - c)*z**2)
check("U = a(1-c) z^2 modulo root", sp.rem(sp.Poly(Kexpr, c), sp.Poly(root_poly, c)).as_expr())
# Utilde = U - a z^2 = -a c z^2 on a root
# Full information rate and loss
FI = (B + a)/(1 + a)
check("argmin_r L(r,z,z) = FI z", sp.solve(sp.diff(L(r, z, z), r), r)[0] - FI*z)
check("min loss = a(1-B)^2 z^2/(1+a)", L(FI*z, z, z) - a*(1 - B)**2*z**2/(1 + a))

# Envelope identity used in both examples: if V(z') = Ut(z') + 2 a z' r', then
# L(r', m', z) - U(z) = Ut(z') - Ut(z) + 2a(z'-z) r'
Ut_zp, Ut_z = sp.symbols('Ut_zp Ut_z')
V = Ut_zp + 2*a*zp*r
check("L - U as supergradient gap", (V - 2*a*z*r + a*z**2) - (Ut_z + a*z**2) - (Ut_zp - Ut_z + 2*a*(zp - z)*r))

# ---------------- Example X1 (beliefs unrestricted after single-type rates) ----------
# r*(z) = c d sqrt(z/d) on [0,d], Ut(z) = Ut0 - 2a int_0^z r*, Ut0 = a c d^2/3
s = sp.symbols('s', positive=True)
rstar = c*d*sp.sqrt(s/d)
Ut0 = a*c*d**2/3
Ut = Ut0 - 2*a*sp.integrate(c*d*sp.sqrt(t/d), (t, 0, s))
check("X1: Ut(d) = conventional -a c d^2", sp.simplify(Ut.subs(s, d) + a*c*d**2))
J = Ut + 2*a*s*rstar - a*rstar**2
jx = sp.simplify((J/(a*c*d**2)).subs(s, x*d))
print("X1: J/(a c d^2) as function of x=z/d:", sp.simplify(jx))
check("X1: j(x) = 1/3 + (2/3)x^(3/2) - c x", jx - (sp.Rational(1, 3) + sp.Rational(2, 3)*x**sp.Rational(3, 2) - c*x))
# minimum of j on [0,1] at x=c^2: value (1-c^3)/3
jmin = (sp.Rational(1, 3) + sp.Rational(2, 3)*x**sp.Rational(3, 2) - c*x).subs(x, c**2)
check("X1: j(c^2) = (1-c^3)/3 (c>0)", sp.simplify(jmin.subs(c, sp.Symbol('cc', positive=True)) - (1 - sp.Symbol('cc', positive=True)**3)/3))
# j(1) = 1 - c, and conventional inflation^2/(a c d^2) at z=d is (B-c)^2/(a c) = 1-c on the root
check("X1: j(1) = 1-c", jx.subs(x, 1) - (1 - c))

# ---------------- Example X2 (support reading of 'chosen', a mixing type fills a gap) ----
# backfiring root c_-; z_b>0; r_a = c_- z_b; r_b = 2 FI z_b - r_a; U(z_b) = a(1-c_-) z_b^2
cm = sp.symbols('c_m', positive=True)
ra = cm*zb
rb = 2*FI*zb - ra
check("X2: z_b indifferent between r_a and r_b", sp.expand(L(ra, zb, zb) - L(rb, zb, zb)))
Uzb = a*(1 - cm)*zb**2  # valid on the root c_m
Jgap = Uzb - a*(zb - r)**2  # required squared inflation at a gap rate r
# On the gap, L(r,z_b,z_b) <= U(z_b) so Jgap >= (B z_b - r)^2: L(r,zb,zb) is convex with equal values at r_a, r_b
diff_gap = sp.expand(Jgap - (B*zb - r)**2)  # = U(z_b) - L(r,z_b,z_b)
# it is a concave quadratic in r with roots r_a, r_b (modulo the root equation)
lead = sp.Poly(diff_gap, r).LC()
check("X2: U(zb)-L(r,zb,zb) has leading coeff -(1+a)", lead + (1 + a))
val_ra = sp.expand(diff_gap.subs(r, ra))
check("X2: U(zb)-L(ra,zb,zb)=0 on the root", sp.rem(sp.Poly(val_ra, cm), sp.Poly(root_poly.subs(c, cm), cm)).as_expr())
# belief at a gap rate: m = (r - sqrt(Jgap))/B gives (B m - r)^2 = Jgap, and m <= z_b
# lower bound m >= z_b (c_m - sqrt(a(1-c_m)))/B since r >= c_m z_b and Jgap <= a(1-c_m) z_b^2
print("ALL EXACT CHECKS PASSED" if ok else "SOME CHECK FAILED")
