"""Uniform prior, family A (conventional below, pool [y(1-s), y(1+s)] with mean y, local-IC branch above) at
rho=1/2, a=4, D=17/24.  Closed form in s (everything is homogeneous in y): r_p from z1's indifference (larger root),
the branch start w_b from z2's indifference (root above r_p), and r'(z2+) from the ODE.  Finds
 s_u: lower jump raises inflation iff s > s_u (jump lemma),
 s_b: the branch backfires at z2+ (0 < r' < B) iff s > s_b,
 s_D1: largest s at which the profile passes the fine D1 check (bisection, y = 0.35)."""
import numpy as np, mpmath as mp
from fp_build import Builder, Density
from d1lib import check_profile
from noselC_scan import paper_params
mp.mp.dps = 30
_, a, D, C = [p for p in paper_params() if p[0] == 0.5 and p[1] == 4.0 and abs(p[2] - 17/24) < 1e-9][0]
B = D + C; bd = Builder(B, C, a, Density('uniform', -1.0, 1.0)); u = bd.up; c = u + C; K = a * (1 - u); u0 = bd.u0
def start_slope(s, y=1.0):
    z1, z2 = y * (1 - s), y * (1 + s); m = y
    A1 = -2 * (B * m + a * (z1 + C * m)); A0 = (B * m)**2 + a * (z1 + C * m)**2 - K * z1**2
    rp = (-A1 + np.sqrt(A1 * A1 - 4 * (1 + a) * A0)) / (2 * (1 + a))
    U2 = (B * m - rp)**2 + a * (z2 + C * m - rp)**2
    g = U2 - ((D - u0) * z2)**2 - a * ((1 - u0) * z2)**2
    cands = sorted([u0 * z2 + sg * np.sqrt(g / (1 + a)) for sg in (1, -1) if True])
    wb = [w for w in cands if w + C * z2 > rp][0]
    P, Q = D * z2 - wb, z2 - wb
    return D * P / (P + a * Q) + C
su = 2 * (1 - u) / (D + 2 * (1 - u))
f = lambda s: start_slope(s) - B
lo_, hi_ = 0.03, 0.06
for _ in range(60):
    mid = (lo_ + hi_) / 2
    if f(mid) > 0: lo_ = mid
    else: hi_ = mid
sb = (lo_ + hi_) / 2
print(f's_u (lower-jump backfire) = {su:.6f}; s_b (branch backfires at the pool) = {sb:.6f}; r\'(z2+) at s=0.0505: {start_slope(0.0505):.5f} vs B={B:.5f}')
def d1ok(s, y=0.35, n=8001, ng=400):
    eps = s * y; z1, z2 = y - eps, y + eps
    o = bd.build((('ray', u, -1.0, z1), [('pool', z2, 0), ('ode', None, 0)], []), n=n)
    if o is None: return None, None
    z, r, m, pcs = o
    rp = [p for p in pcs if p[2] == 'pool'][0][3][0]
    ode = [p for p in pcs if p[2] == 'fun' and abs(p[0] - z2) < 1e-12][0][3]
    rb = float(np.asarray(ode(np.array([z2])))[0]) + C * z2
    span = r.max() - r.min()
    rates = list(np.linspace(c * z1, rp, ng + 2)[1:-1]) + list(np.linspace(rp, rb, ng + 2)[1:-1])
    rates += list(np.linspace(r.min() - 30 * span, r.min(), 200, endpoint=False)) + list(np.linspace(r.max(), r.max() + 30 * span, 201)[1:])
    rates += list(r.min() - np.logspace(-9, 0, 60)) + list(r.max() + np.logspace(-9, 0, 60))
    rates += list(c * z1 + np.logspace(-10, -4, 20)) + list(rp - np.logspace(-10, -4, 20)) + list(rp + np.logspace(-10, -4, 20)) + list(rb - np.logspace(-10, -4, 20))
    res = check_profile(B, C, a, z, r, m, -1.0, 1.0, np.array(rates))
    return (res['ic'] < 1e-8 and not res['pbe_fail'] and not res['d1_fail']), res
lo_, hi_ = 0.045, 0.056
for _ in range(14):
    mid = (lo_ + hi_) / 2; ok, _ = d1ok(mid)
    if ok: lo_ = mid
    else: hi_ = mid
print(f's_D1 (largest passing s, y=0.35, n=8001) in [{lo_:.6f}, {hi_:.6f}]')
for s in np.linspace(sb, lo_, 5)[1:-1]:
    ok, res = d1ok(s, n=16001, ng=800)
    print(f'  s={s:.6f}: fine D1 (16001 types, 800 rates/gap) pass={ok}, IC {res["ic"]:.1e}, D1 fails {len(res["d1_fail"])}; branch r\'(z2+)={start_slope(s):.5f}, lower-jump backfire {s > su}')
