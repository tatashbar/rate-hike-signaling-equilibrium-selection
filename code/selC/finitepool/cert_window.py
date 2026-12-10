"""Interval-arithmetic certificate (mpmath.iv, outward rounding) that Prop noselCall applies, with a
backfiring lower jump, at the paper point rho=1/2, a=4, D=17/24 (s=1/2, beta=99/100, kappa=1/10, sigma=1),
for three of the 29 numerical cases: eps/y = 0.3 * Lambda/(y sqrt(a u)) (grid fraction 0.3), y in {0.05, 0.1, 0.2},
and for the instance y = 1/5, eps = 1/125.  Every input is an exact rational; u_+ is enclosed by its closed form.
Checked: 0<D<1, C>0, a>0; lo=-1<=0<y; (1+xi) y < hi; eps below each of the four bounds of Prop noselCall;
and eps/y > 2(1-u)/(2-u), so the lower jump raises inflation.  Prints PASS only if every comparison is decided."""
from mpmath import iv, mpf
iv.dps = 50
F = lambda p, q=1: iv.mpf(p) / iv.mpf(q)
s, beta, kappa, sigma, rho, a = F(1, 2), F(99, 100), F(1, 10), F(1), F(1, 2), F(4)
D = F(17, 24)
psi = kappa * (D / s - 1) / (beta * rho); chi = psi * (1 - beta * rho) / kappa; C = s * rho * (chi + sigma * psi)
B = D + C
u = ((2 * D + a) + iv.sqrt(a * (a + 4 * D * (1 - D)))) / (2 * (1 + a)); c = u + C
den = D**2 + C * ((1 + a) * u - a); th = D**2 * c / (u * den); bq = (1 + a) * u - D - a; xi = 2 * bq * u / den   # b = (1+a)u - D - a, as in the paper
thr = 2 * (1 - u) / (2 - u)
lo, hi = F(-1), F(1)
def lt(x, y): return (x.b < y.a)            # certified x < y
ok_all = True
def chk(name, cond):
    global ok_all
    ok_all &= bool(cond); print(f'  {name:40s} {"ok" if cond else "NOT DECIDED/FAILS"}')
print('C =', C, '\nu+ =', u, '\nthreshold 2(1-u)/(2-u) =', thr)
chk('0 < D < 1', lt(F(0), D) and lt(D, F(1))); chk('C > 0', lt(F(0), C)); chk('b > 0', lt(F(0), bq))
# root check: (1+a)u^2-(2D+a)u+D^2 encloses 0
q = (1 + a) * u**2 - (2 * D + a) * u + D**2; chk('u_+ solves the root equation (0 in enclosure)', q.a <= 0 <= q.b)
cases = [('grid y=0.05', F(1, 20), None), ('grid y=0.1', F(1, 10), None), ('grid y=0.2', F(1, 5), None), ('instance', F(1, 5), F(1, 125))]
for name, y, eps in cases:
    Lam = (u - D) * y
    if eps is None:
        eps = F(3, 10) * Lam / iv.sqrt(a * u)    # the scan's eps (fraction 0.3 of the existence bound)
    print(name, 'eps/y =', eps / y)
    b1 = (1 - th) / (1 + th) * y; b2 = D * Lam / (a * u); b3 = Lam / iv.sqrt(a * u); b4 = hi / (1 + xi) - y
    chk(' lo <= 0 < y', lt(F(0), y)); chk(' (1+xi) y < hi', lt((1 + xi) * y, hi))
    chk(' eps < (1-theta)/(1+theta) y', lt(eps, b1)); chk(' eps < D Lambda/(a u)', lt(eps, b2))
    chk(' eps < Lambda/sqrt(a u)', lt(eps, b3)); chk(' eps < hi/(1+xi) - y', lt(eps, b4))
    chk(' eps/y > 2(1-u)/(2-u)  (backfire)', lt(thr, eps / y))
    mp_ = y + (Lam - iv.sqrt(Lam**2 - a * u * eps**2)) / D; rp = u * y + C * mp_
    dP = (D * mp_ - u * y) - (D - u) * (y - eps); dr = rp - c * (y - eps)
    print('   m_p', mp_, ' r_p', rp, '\n   inflation rise at z1', dP, ' rate rise', dr)
    chk(' inflation rise > 0', lt(F(0), dP))
print('PASS' if ok_all else 'FAIL')
