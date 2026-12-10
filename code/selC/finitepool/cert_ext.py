"""Interval certificate (mpmath.iv, outward rounding) for a one-pool D1/D2 equilibrium past Prop noselCall's first
epsilon bound, at the paper point rho=1/2, a=4, D=17/24, with y=1/5 and eps=0.01376 (eps/y=0.0688, one of the 29
numerical cases), whose lower jump raises inflation.

Argument (extends the proof of Prop noselCall; only the gap rates change).  For a gap rate r=c y', y' in (z1,z2):
 (a) if theta y' < z1, the original argument applies verbatim (witness theta y', outside the pool);
 (b) otherwise, let e(z) be the right end of the conventional weak-gain interval of type z at r (U=Kz^2).  The set
     {(z,m): Kz^2 - L(r,m,z) >= 0} is an ellipse (the quadratic part is negative definite, checked below), so e is
     concave on its domain, with maximum (1+xi)y' at z=theta y' < y'; hence e is non-increasing on [y',inf).
     Every type's actual interval lies inside its conventional one (U <= Kz^2), so every type z >= y' has right end
     <= e(y').  Type z1 is conventional, so its right end is exactly e(z1).  If e(z1) > e(y'), the type z_R with the
     largest right end R satisfies z_R < y', and R <= (1+xi) y' <= (1+xi) z2 < hi.  By Lemma witness the point mass on
     z_R is allowed by D1 and D2, and at the belief z_R < y' Lemma gapbelief gives g_z <= Gamma_{y'}(z_R-y') < 0 for
     all z: the rate is deterred.
 So it suffices to certify: m_p real and in (z1,z2); (1+xi) z2 < hi; negative definiteness; and
 phi(y') = e(z1) - e(y') > 0 for every y' in [max(z1, z1/theta), z2] (branch and bound on y').
 IC on path and rates beyond the range are as in the proof of Prop noselCall (no bound on eps used there beyond
 m_p real).  Backfire at the lower jump: eps/y > 2(1-u)/(2-u)."""
from mpmath import iv
iv.dps = 40
F = lambda p, q=1: iv.mpf(p) / iv.mpf(q)
s, beta, kappa, sigma, rho, a = F(1, 2), F(99, 100), F(1, 10), F(1), F(1, 2), F(4)
D = F(17, 24)
psi = kappa * (D / s - 1) / (beta * rho); chi = psi * (1 - beta * rho) / kappa; C = s * rho * (chi + sigma * psi)
B = D + C
u = ((2 * D + a) + iv.sqrt(a * (a + 4 * D * (1 - D)))) / (2 * (1 + a)); c = u + C; K = a * (1 - u)
kap = B * B + a * C * C
den = D**2 + C * ((1 + a) * u - a); th = D**2 * c / (u * den); bq = (1 + a) * u - D - a; xi = 2 * bq * u / den   # b = (1+a)u - D - a, as in the paper
y, eps = F(1, 5), F(172, 12500); z1, z2 = y - eps, y + eps; hi = F(1)
lt = lambda x, yv: x.b < yv.a
ok = True
def chk(name, cond):
    global ok
    ok &= bool(cond); print(f'  {name:50s} {"ok" if cond else "NOT DECIDED/FAILS"}')
Lam = (u - D) * y; disc = Lam**2 - a * u * eps**2
chk('m_p real (Lambda^2 - a u eps^2 > 0)', lt(F(0), disc))
mp_ = y + (Lam - iv.sqrt(disc)) / D
chk('z1 < m_p < z2', lt(z1, mp_) and lt(mp_, z2))
chk('(1+xi) z2 < hi', lt((1 + xi) * z2, hi))
# quadratic part of Kz^2 - L in (z,m): [[K-a, -aC],[-aC, -kap]] negative definite
chk('negative definite: K-a<0 and (a-K) kap - a^2 C^2 > 0', lt(K - a, F(0)) and lt(F(0), (a - K) * kap - a * a * C * C))
thr = 2 * (1 - u) / (2 - u)
chk('backfire: eps/y > 2(1-u)/(2-u)', lt(thr, eps / y))
P_jump = (D * mp_ - u * y) - (D - u) * z1; r_jump = (u * y + C * mp_) - c * z1
print('  inflation rise at z1:', P_jump, '\n  rate rise at z1:', r_jump)
chk('inflation rise > 0', lt(F(0), P_jump))
def e(z, yp, upper):
    r = c * yp
    mu = ((B + a * C) * r - a * C * z) / kap
    q = (K * z * z - a * (D * r - B * z)**2 / kap) / kap
    if upper:                       # upper enclosure of mu + sqrt(max(q,0))
        if q.b < 0: return mu
        return mu + iv.sqrt(iv.mpf([max(q.a, 0), q.b]))
    assert q.a > 0, 'type z1 interval not certified nonempty'
    return mu + iv.sqrt(q)
lo_y = max((z1 / th).a, z1.a); hi_y = z2.b
print('  pool-witness range of y\':', lo_y, hi_y)
stack = [(iv.mpf(lo_y), iv.mpf(hi_y))]; nbox = 0; minphi = None
while stack:
    l, h = stack.pop(); Y = iv.mpf([l.a, h.b]); nbox += 1
    phi = e(z1, Y, False) - e(Y, Y, True)
    if phi.a > 0:
        minphi = phi.a if minphi is None or phi.a < minphi else minphi; continue
    if nbox > 200000: chk('phi > 0 on the range (box limit hit)', False); break
    mid = (l + h) / 2; stack += [(l, mid), (mid, h)]
else:
    chk(f'phi > 0 on the range ({nbox} boxes, min lower bound {float(minphi):.3e})', True)
print('PASS' if ok else 'FAIL')
