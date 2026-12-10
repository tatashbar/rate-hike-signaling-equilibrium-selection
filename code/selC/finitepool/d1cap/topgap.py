import sys as _s, os as _o; _s.path[:0] = [_o.path.dirname(_o.path.abspath(__file__)), _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..')]  # own folder and code/selC/finitepool
"""Top-of-gap D1 failure in family A (conventional c_+ ray up to z1, pool [z1,z2] with belief y, branch from w_b).
At a rate r in (r_p, r_b):
  pool types (one option, net rate w_p) survive only if |D m* - w_p| <= |D y - w_p|, m* = (r - w_p)/C   [J2(a)]
      -> all deleted for r > rbar = w_p + C*max(y, (2 w_p - D y)/D)      (y if D y >= w_p)
  conventional types z in (0, z1) survive only if z >= zeta(r) = D r / (2C(u_+-D) + D c)                 [J3]
      -> all deleted for r > rhat = z1 (2C(u_+-D) + D c)/D
  z1 (net rates u_+ z1 and w_p) is deleted if g_{z1} < 0 on Mx(z1) = {m: u_+ z1 <= r - C m <= w_p}       [J2(a)]
  branch types above z2 and the end types are deleted (J3, J4(c)); negative conventional types too (J3).
If all of these are deleted at some r < r_b with r - C z2 > 2 u0 z2 - w_b, then S(r) = {z2} (z2 survives by J2(b):
g_{z2}(z2) > 0 and g_{z2}(m*) = (Dy-w_p)^2 - (Dm*-w_p)^2 < 0 on Mx(z2)), the only allowed belief is z2, and z2 gains:
D1 fails.  So D1 needs  r_b <= r_* := max(rbar, rhat, r_{z1}).  Everything is homogeneous: y = 1."""
import mpmath as mp, sys
from necD1 import setup, L
mp.mp.dps = 40
def fam(p, x1, x2, y=1):
    """pool [x1, x2] with belief y (x1 < y < x2), all in units of y."""
    D, C, a, B, u0, up, K = [p[k] for k in ('D', 'C', 'a', 'B', 'u0', 'up', 'K')]
    z1, z2 = mp.mpf(x1), mp.mpf(x2)
    A1 = -2 * (B * y + a * (z1 + C * y)); A0 = (B * y)**2 + a * (z1 + C * y)**2 - K * z1**2
    disc = A1 * A1 - 4 * (1 + a) * A0
    if disc < 0: return None
    rp = (-A1 + mp.sqrt(disc)) / (2 * (1 + a)); wp = rp - C * y
    U2 = L(p, rp, y, z2); g = U2 - ((D - u0) * z2)**2 - a * ((1 - u0) * z2)**2
    if g < 0: return None
    wb = u0 * z2 + mp.sqrt(g / (1 + a))
    if not (wp > up * z1 and wb > wp): return None
    return dict(z1=z1, z2=z2, y=mp.mpf(y), rp=rp, wp=wp, wb=wb, rb=wb + C * z2, U2=U2, vb=wb / z2)
def z1_deleted(p, f, r):
    D, C, a, up, K = [p[k] for k in ('D', 'C', 'a', 'up', 'K')]
    z1 = f['z1']; U1 = K * z1**2
    mlo, mhi = (r - f['wp']) / C, (r - up * z1) / C
    # g_{z1}(m) = U1 - (B m - r)^2 - a(z1 + C m - r)^2 is concave in m: maximize on [mlo, mhi]
    B = p['B']; mstar = ((B + a * C) * r - a * C * z1) / (B * B + a * C * C)
    m = min(max(mstar, mlo), mhi)
    return U1 - L(p, r, m, z1) < 0
def rstar(p, f):
    D, C, up, c = p['D'], p['C'], p['up'], p['c']
    wp, y = f['wp'], f['y']
    rbar = wp + C * (y if D * y >= wp else (2 * wp - D * y) / D)
    rhat = f['z1'] * (2 * C * (up - D) + D * c) / D
    # r_{z1}: smallest r beyond which z1 stays deleted (bisection on the monotone tail, checked on a grid)
    lo, hi = f['rp'], f['rb']
    if not z1_deleted(p, f, hi): return max(rbar, rhat, hi), (rbar, rhat, hi)
    for _ in range(100):
        mid = (lo + hi) / 2
        if z1_deleted(p, f, mid): hi = mid
        else: lo = mid
    return max(rbar, rhat, hi), (rbar, rhat, hi)
def fails(p, f):
    rs, parts = rstar(p, f)
    lowest = max(rs, f['rb'] - (f['wb'] - (2 * p['u0'] * f['z2'] - f['wb'])))
    return rs < f['rb'], rs, parts
if __name__ == '__main__':
    p = setup(mp.mpf(17) / 24, mp.mpf(55) / 432, 4)
    for s in ['0.045', '0.0489', '0.05', '0.0512', '0.0514', '0.0515', '0.0516', '0.052', '0.055']:
        s_ = mp.mpf(s); f = fam(p, 1 - s_, 1 + s_)
        fl, rs, (rbar, rhat, rz1) = fails(p, f)
        print(s, 'D1 fails (top of gap 2):', fl, ' (r_b - r_*)/(r_b-r_p) =', mp.nstr((f['rb'] - rs) / (f['rb'] - f['rp']), 5),
              ' parts rel:', [mp.nstr((x - f['rp']) / (f['rb'] - f['rp']), 4) for x in (rbar, rhat, rz1)], 'vb-1', mp.nstr(f['vb'] - 1, 5))
