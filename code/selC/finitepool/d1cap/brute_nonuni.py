"""Brute-force grid D1 check of the gap above the pool for a pool whose belief is not its midpoint (any prior):
conventional c_+ ray on [-1, z1], pool [z1, z2] with belief y, local-IC branch from the upper root.  Compares with
the necessary condition r_b <= r_* of capscan.py."""
import sys, os, numpy as np, mpmath as mp
sys.dont_write_bytecode = True
import sys as _s, os as _o; _s.path[:0] = [_o.path.dirname(_o.path.abspath(__file__)), _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..')]  # own folder and code/selC/finitepool
from fp_build import Builder, Density
from d1lib import check_profile
from noselC_scan import paper_params
from necD1 import setup
from topgap import fam
from capscan import parts
_, a, D, C = [p for p in paper_params() if p[0] == 0.5 and p[1] == 4.0 and abs(p[2] - 17/24) < 1e-9][0]
B = D + C; bd = Builder(B, C, a, Density('uniform', -1.0, 1.0)); u = bd.up; c = u + C
pm = setup(mp.mpf(17) / 24, mp.mpf(55) / 432, 4)
y = 0.2
for x1, x2 in [(0.999, 1.058), (0.999, 1.062), (0.999, 1.0645), (0.999, 1.07), (0.97, 1.055), (0.97, 1.06)]:
    f = fam(pm, x1, x2); nec = f['rb'] <= max(parts(pm, f))
    z1, z2 = x1 * y, x2 * y; wp = float(f['wp']) * y; wb = float(f['wb']) * y; rp = float(f['rp']) * y
    n = 12001; z = np.linspace(-1, 1, n); r = np.empty(n); m = np.empty(n)
    sel = z <= z1; r[sel] = c * z[sel]; m[sel] = z[sel]
    sel = (z > z1) & (z <= z2); r[sel] = rp; m[sel] = y
    sol = bd.ode(z2, wb, 1.0); sel = z > z2; r[sel] = np.asarray(sol(z[sel]))[0] + C * z[sel]; m[sel] = z[sel]
    # make sure the jump types are on the grid
    z = np.r_[z, z1, z2]; r = np.r_[r, rp, rp]; m = np.r_[m, y, y]
    rb = wb + C * z2
    rates = np.linspace(rp, rb, 402)[1:-1]
    res = check_profile(B, C, a, z, r, m, -1.0, 1.0, rates)
    print(f'x1={x1} x2={x2}: necessary condition {"holds" if nec else "FAILS"};  grid D1 fails at {len(res["d1_fail"])}/400 gap rates, IC {res["ic"]:.1e}', flush=True)
