"""Item 1: a profile with an interior SPLIT w-class.  J=[-zh,zh] has w=0; types in [0,zh] send
r_+=C m_+ (belief m_+=E[z|0<=z<=zh]), types in [-zh,0) send r_-=-C m_+ (belief -m_+); P=+-D m_+.
Outside J: local-IC branches started at the jump w_b with indifference U(zh)=delta^2+a zh^2.
Uniform prior on [-1,1].  Grid PBE + D1 check (d1lib).
usage: python3 split_core.py B C a zh"""
import sys
import numpy as np
from scipy.integrate import solve_ivp
from d1lib import check_profile, offpath_rates, Lfun


def build_split(B, C, a, zh, lo=-1.0, hi=1.0, n=1201):
    D = B - C
    mp = zh / 2.0                      # uniform prior
    delta = D * mp
    Uh = delta ** 2 + a * zh ** 2
    # (D zh - x)^2 + a (zh - x)^2 = Uh, larger root
    A2 = 1 + a; A1 = -2 * (D * zh + a * zh); A0 = (D * zh) ** 2 + a * zh ** 2 - Uh
    wb = (-A1 + np.sqrt(A1 * A1 - 4 * A2 * A0)) / (2 * A2)
    f = lambda t, y: [D * (D * t - y[0]) / ((D * t - y[0]) + a * (t - y[0]))]
    top = solve_ivp(f, [zh, hi], [wb], dense_output=True, rtol=1e-12, atol=1e-14)
    z = np.linspace(lo, hi, n)
    w = np.zeros(n); m = np.zeros(n)
    it = z > zh; ib = z < -zh; jp = (z >= 0) & ~it; jm = (z < 0) & ~ib
    w[it] = top.sol(z[it])[0]; m[it] = z[it]
    w[ib] = -top.sol(-z[ib])[0]; m[ib] = z[ib]
    m[jp] = mp; m[jm] = -mp
    return z, w + C * m, m, dict(wb=wb, mp=mp, delta=delta)


if __name__ == "__main__":
    B, C, a, zh = [float(x) for x in sys.argv[1:5]]
    z, r, m, info = build_split(B, C, a, zh)
    rates, gaps = offpath_rates(r, lo_pad=6, hi_pad=6, n_out=60, n_gap=80)
    res = check_profile(B, C, a, z, r, m, -1.0, 1.0, rates)
    print(f"B={B} C={C} a={a} zh={zh} r_+={C*info['mp']:.4f} wb={info['wb']:.4f} IC={res['ic']:.2e} "
          f"PBEfail={len(res['pbe_fail'])} D1fail={len(res['d1_fail'])}")
    if res['d1_fail']: print("   D1 fails at", np.round(res['d1_fail'][:8], 4))
