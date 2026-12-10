"""Candidate D1 equilibrium for C>0 that is NOT conventional:
   w = u_- z on [z1,z2] (backfiring linear core, z1<0<z2),
   jumps at z1 and z2 (indifference: w_a + w_b = 2 FI_w),
   local-IC (Riley-type) branches on [z2,hi] and [lo,z1].
Grid check of global IC, PBE deterrence and D1 at off-path rates (exact gain intervals).
usage: python3 backfire_core.py B C a z1 z2 [lo hi n]"""
import sys
import numpy as np
from scipy.integrate import solve_ivp
from d1lib import roots_u, check_profile, offpath_rates


def build_core(B, C, a, lo, hi, z1, z2, n=1201):
    D = B - C
    um, up = roots_u(D, a)
    FIw = (D + a) / (1 + a)
    f = lambda t, y: [D * (D * t - y[0]) / ((D * t - y[0]) + a * (t - y[0]))]
    wb2 = 2 * FIw * z2 - um * z2
    wb1 = 2 * FIw * z1 - um * z1
    top = solve_ivp(f, [z2, hi], [wb2], dense_output=True, rtol=1e-12, atol=1e-14)
    bot = solve_ivp(f, [z1, lo], [wb1], dense_output=True, rtol=1e-12, atol=1e-14)
    if top.status != 0 or bot.status != 0:
        return None
    z = np.linspace(lo, hi, n)
    w = um * z
    it = z > z2; ib = z < z1
    w[it] = top.sol(z[it])[0]; w[ib] = bot.sol(z[ib])[0]
    return z, w, dict(um=um, up=up, FIw=FIw, wa2=um * z2, wb2=wb2, wa1=um * z1, wb1=wb1)


if __name__ == "__main__":
    B, C, a, z1, z2 = [float(x) for x in sys.argv[1:6]]
    lo, hi = (float(sys.argv[6]), float(sys.argv[7])) if len(sys.argv) > 7 else (-1.0, 1.0)
    n = int(sys.argv[8]) if len(sys.argv) > 8 else 1201
    D = B - C
    out = build_core(B, C, a, lo, hi, z1, z2, n)
    z, w, info = out
    m = z.copy(); r = w + C * z
    print(f"D={D:.4f} u-={info['um']:.4f} u+={info['up']:.4f} w monotone: {np.all(np.diff(w) >= -1e-13)}"
          f"  r monotone: {np.all(np.diff(r) >= -1e-13)}")
    print(f"w(hi)={w[-1]:.4f} >= FI_w(hi)={info['FIw']*hi:.4f}? w(lo)={w[0]:.4f} <= FI_w(lo)={info['FIw']*lo:.4f}?")
    rates, gaps = offpath_rates(r, lo_pad=4 * (hi - lo), hi_pad=4 * (hi - lo), n_out=60, n_gap=60)
    res = check_profile(B, C, a, z, r, m, lo, hi, rates)
    print("gaps:", [(round(x, 5), round(y, 5)) for x, y in gaps])
    print(f"global IC violation {res['ic']:.2e}; PBE failures {len(res['pbe_fail'])}; D1 failures {len(res['d1_fail'])}")
    if res['d1_fail']: print("  D1 fails at", np.round(res['d1_fail'][:10], 5))
    if res['pbe_fail']: print("  PBE fails at", np.round(res['pbe_fail'][:10], 5))
