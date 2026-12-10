"""Interval-arithmetic certificate (mpmath.iv, outward rounding) for Proposition prop:jumps of
the supplement (subsection app:jumps): at B=4/5, C=19/25, a=1/4, z1=-2/5, z2=2/5, I=[-1,1], the
backfiring-core profile is a PBE satisfying (one-round) D1.

Certified here (upper gap; the lower gap follows by the symmetry L(-r,-m,-z)=L(r,m,z) of the
game and the oddness of the profile, and is also checked directly):
 (S) for every r in [r_a2, r_b2], the jump type z1 is not deleted: the left endpoint al(r) of its
     weak-gain interval satisfies lo < al < hi and al in Mx(z1)=[(r-w_a1)/C,(r-w_b1)/C]   (Lemma J2(b)),
     or the right endpoint be(r) satisfies be<hi and be in Mx(z1).
     (gam>0 on the whole interval, so al<be and g(z1,al)=g(z1,be)=0.)
 (T) for every (r,z) in [r_a2,r_b2] x [lo,hi]:  L(r,z1,z) - UB(z) > 0, with
     UB = exact U on the core [z1,z2]; UB = U(z_j) + a(1-k)(z^2-z_j^2) on the outer branches
     (an upper bound for U there, Lemma J8(ii)).
 Also certified: 0 < u_- < D (core increasing and backfiring), w_a2 < k z2 < w_b2.
"""
from mpmath import iv, mpf
iv.dps = 30

B = iv.mpf(4) / 5; C = iv.mpf(19) / 25; a = iv.mpf(1) / 4
z1 = -iv.mpf(2) / 5; z2 = iv.mpf(2) / 5; lo = iv.mpf(-1); hi = iv.mpf(1)
D = B - C
um = ((2 * D + a) - iv.sqrt(a * (a + 4 * D * (1 - D)))) / (2 * (1 + a))
k = (D + a) / (1 + a)
wa1, wb1 = um * z1, 2 * k * z1 - um * z1
wa2, wb2 = um * z2, 2 * k * z2 - um * z2
k2 = B * B + a * C * C
print("D =", D, " u- =", um, " k =", k)
assert um.a > 0 and um.b < D.a, "need 0<u_-<D"
assert wa2.b < (k * z2).a < wb2.a, "jump ordering"
ra2, rb2 = wa2 + C * z2, wb2 + C * z2
print("upper gap  [", ra2, ",", rb2, "]")


def Lf(r, m, z):
    return (B * m - r) ** 2 + a * (z + C * m - r) ** 2


def certify_gap(zs, w_below, w_above, r_lo, r_hi, N=4000, Nz=60):
    # zs: surviving jump type; Mx(zs)=[(r-w_above)/C,(r-w_below)/C]
    Us = (D * zs - w_above) ** 2 + a * (zs - w_above) ** 2
    rl, rh = r_lo.a, r_hi.b
    okS = okT = True
    minS = mpf('inf'); minT = mpf('inf')
    U1 = (D * z1 - wa1) ** 2 + a * (z1 - wa1) ** 2
    U2 = (D * z2 - wa2) ** 2 + a * (z2 - wa2) ** 2
    for i in range(N):
        r = iv.mpf([rl + (rh - rl) * i / N, rl + (rh - rl) * (i + 1) / N])
        cen = ((B + a * C) * r - a * C * zs) / k2
        gam = Us - a * (B * zs - D * r) ** 2 / k2
        if not gam.a > 0:
            okS = False; print("gam not positive at", r); break
        rad = iv.sqrt(gam / k2)
        al, be = cen - rad, cen + rad
        mlo, mhi = (r - w_above) / C, (r - w_below) / C
        cA = min((al - lo).a, (hi - al).a, (al - mlo).a, (mhi - al).a)
        cB = min((hi - be).a, (be - mlo).a, (mhi - be).a)
        c = max(cA, cB)
        minS = min(minS, c)
        if not c > 0:
            okS = False; print("S fails on", r); break
        # (T): z in [lo,hi], split into the three pieces
        if i % 20 == 0:
            rr = iv.mpf([rl + (rh - rl) * i / N, rl + (rh - rl) * min(i + 20, N) / N])
            for (za, zb, kind) in ((lo, z1, 'b'), (z1, z2, 'c'), (z2, hi, 't')):
                for j in range(Nz):
                    zz = iv.mpf([(za + (zb - za) * j / Nz).a, (za + (zb - za) * (j + 1) / Nz).b])
                    if kind == 'c':
                        UB = (D - um) ** 2 * zz ** 2 + a * (1 - um) ** 2 * zz ** 2
                    elif kind == 't':
                        UB = U2 + a * (1 - k) * (zz ** 2 - z2 ** 2)
                    else:
                        UB = U1 + a * (1 - k) * (zz ** 2 - z1 ** 2)
                    val = Lf(rr, zs, zz) - UB
                    minT = min(minT, val.a)
                    if not val.a > 0:
                        okT = False
    return okS, okT, minS, minT


okS, okT, mS, mT = certify_gap(z1, wb1, wa1, ra2, rb2)
print("upper gap: (S) certified:", okS, " min margin", mS, ";  (T) certified:", okT, " min lower bound", mT)
rb1, ra1 = wb1 + C * z1, wa1 + C * z1
okS2, okT2, mS2, mT2 = certify_gap(z2, wa2, wb2, rb1, ra1)
print("lower gap: (S) certified:", okS2, " min margin", mS2, ";  (T) certified:", okT2, " min lower bound", mT2)
