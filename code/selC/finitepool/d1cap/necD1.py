"""Necessary D1 condition at the gap above the pool in family A (conventional c_+ ray below, pool [z1,z2] with
belief y, local-IC branch above from the upper root w_b).  At a gap rate r in (r_p, r_b), Lemma J3 deletes every
separated type except conventional types z in (0,z1) with (u_+ - D) z >= D (r - c z)/(2C), i.e. z >= zeta(r) =
D r/(2C(u_+-D)+Dc); the ends lo, hi are deleted (Lemma J4(c)); so cl S(r) lies in [min(zeta(r), z1), z2] and the
deterring belief must lie there.  L(r,.,z2) is convex, so D1 needs L(r,m,z2) >= U(z2) at m = min(zeta,z1) or m = z2.
Everything is homogeneous of degree one in (z, r, y): we set y = 1.  Float scan in s; mp check at the bound."""
import numpy as np, mpmath as mp, sys, json
mp.mp.dps = 40
def setup(D, C, a):
    D, C, a = mp.mpf(D), mp.mpf(C), mp.mpf(a)
    B = D + C; S = mp.sqrt(a * (a + 4 * D * (1 - D)))
    um, up = ((2 * D + a) - S) / (2 * (1 + a)), ((2 * D + a) + S) / (2 * (1 + a))
    return dict(D=D, C=C, a=a, B=B, um=um, up=up, u0=(D + a) / (1 + a), c=up + C, K=a * (1 - up))
def L(p, r, m, z): return (p['B'] * m - r)**2 + p['a'] * (z + p['C'] * m - r)**2
def family(p, s, y=1):
    D, C, a, B, u0, c, K = p['D'], p['C'], p['a'], p['B'], p['u0'], p['c'], p['K']
    s = mp.mpf(s); z1, z2 = y * (1 - s), y * (1 + s)
    A1 = -2 * (B * y + a * (z1 + C * y)); A0 = (B * y)**2 + a * (z1 + C * y)**2 - K * z1**2
    disc = A1 * A1 - 4 * (1 + a) * A0
    rp = (-A1 + mp.sqrt(disc)) / (2 * (1 + a))
    U2 = L(p, rp, y, z2)
    g = U2 - ((D - u0) * z2)**2 - a * ((1 - u0) * z2)**2
    wb = u0 * z2 + mp.sqrt(g / (1 + a))
    rb = wb + C * z2; wp = rp - C * y
    vb = wb / z2
    delta = B - (D * (D * z2 - wb) / ((D * z2 - wb) + a * (z2 - wb)) + C)
    return dict(z1=z1, z2=z2, y=y, rp=rp, rb=rb, wp=wp, wb=wb, U2=U2, vb=vb, delta=delta,
                ok_ic=(wp > p['up'] * z1) and (wb > wp))
def zeta(p, r):
    D, C, up, c = p['D'], p['C'], p['up'], p['c']
    return D * r / (2 * C * (up - D) + D * c)
def margin(p, s, n=400):
    """min over gap-2 rates of max_{m in {mlo, z2}} [L(r,m,z2) - U(z2)]; negative => D1 fails somewhere."""
    f = family(p, s); worst = mp.inf; arg = None
    for k in range(1, n):
        r = f['rp'] + (f['rb'] - f['rp']) * mp.mpf(k) / n
        mlo = min(zeta(p, r), f['z1'])
        val = max(L(p, r, mlo, f['z2']), L(p, r, f['z2'], f['z2'])) - f['U2']
        # nonempty S needs some belief with a gain; check g_{z2}(z2) > 0 or g_{z2}(y) > 0
        gpos = (f['U2'] - L(p, r, f['z2'], f['z2']) > 0) or (f['U2'] - L(p, r, f['y'], f['z2']) > 0)
        if gpos and val < worst: worst, arg = val, r
    return worst, arg, f
if __name__ == '__main__':
    p = setup(mp.mpf(17) / 24, mp.mpf(55) / 432, 4)
    for s in ['0.03', '0.045', '0.0489', '0.05', '0.0512', '0.0514', '0.052', '0.055', '0.06', '0.08']:
        w, r, f = margin(p, s, n=200)
        print(s, 'margin', mp.nstr(w, 6), 'vb-1', mp.nstr(f['vb'] - 1, 6), 'delta', mp.nstr(f['delta'], 6), 'ic', f['ok_ic'])
