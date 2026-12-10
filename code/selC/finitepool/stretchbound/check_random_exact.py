"""Random stretches with the exact closed form at 40 digits (no ODE error): z* from the closed form at v = 1,
dP = (D-1) z* - (D - v_b) z_b, versus the two-sided bound of Theorem S."""
import numpy as np
from mpmath import mp, mpf, sqrt, exp, log
mp.dps = 40
rng = np.random.default_rng(7); n = viol = 0; mn, mx, loose = mpf(10), mpf(0), mpf(0); tight_small = mpf(0)
for _ in range(20000):
    D = mpf(rng.uniform(0.02, 0.98)); a = exp(mpf(rng.uniform(np.log(0.05), np.log(30)))); zb = mpf(rng.uniform(0.01, 0.9))
    vb = 1 + exp(mpf(rng.uniform(np.log(1e-6), np.log(0.5))))
    sq = sqrt(a*(a+4*D*(1-D))); um = ((2*D+a)-sq)/(2*(1+a)); up = ((2*D+a)+sq)/(2*(1+a))
    al = ((D+a)-(1+a)*um)/((1+a)*(um-up)); be = ((D+a)-(1+a)*up)/((1+a)*(up-um))
    zs = zb*exp(al*log((1-um)/(vb-um)) + be*log((1-up)/(vb-up)))
    dP = (D-1)*zs - (D-vb)*zb; k = a*D/(1+a)
    lo = k*zb*(vb-1)**2/(2*(vb-um)*(vb-up)); hi = k*zs*(vb-1)**2/(2*(1-um)*(1-up))
    n += 1; viol += not (lo <= dP <= hi); mn = min(mn, dP/lo); mx = max(mx, dP/hi); loose = max(loose, hi/dP)
    if vb-1 < 0.01: tight_small = max(tight_small, hi/dP)
print(f'{n} stretches, violations {viol}; min dP/lower {float(mn):.6f} (>= 1), max dP/upper {float(mx):.6f} (<= 1);'
      f' max upper/dP {float(loose):.3g} overall, {float(tight_small):.4f} when v_b - 1 < 0.01')

# refined bound: integrate (v-1)/(v-u+) exactly, bound only z and 1/(v-u-)
rng = np.random.default_rng(7); viol = 0; mn, mx, loose, ts = mpf(10), mpf(0), mpf(0), mpf(0); worst_par = None
for _ in range(20000):
    D = mpf(rng.uniform(0.02, 0.98)); a = exp(mpf(rng.uniform(np.log(0.05), np.log(30)))); zb = mpf(rng.uniform(0.01, 0.9))
    vb = 1 + exp(mpf(rng.uniform(np.log(1e-6), np.log(0.5))))
    sq = sqrt(a*(a+4*D*(1-D))); um = ((2*D+a)-sq)/(2*(1+a)); up = ((2*D+a)+sq)/(2*(1+a))
    al = ((D+a)-(1+a)*um)/((1+a)*(um-up)); be = ((D+a)-(1+a)*up)/((1+a)*(up-um))
    zs = zb*exp(al*log((1-um)/(vb-um)) + be*log((1-up)/(vb-up)))
    dP = (D-1)*zs - (D-vb)*zb; k = a*D/(1+a)
    J = (vb-1) - (1-up)*log((vb-up)/(1-up))
    lo = k*zb*J/(vb-um); hi = k*zs*J/(1-um)
    viol += not (lo <= dP <= hi); mn = min(mn, dP/lo); mx = max(mx, dP/hi)
    if hi/dP > loose: loose = hi/dP; worst_par = (float(D), float(a), float(vb-1), float(zs/zb))
    if vb-1 < 0.01: ts = max(ts, hi/dP)
print(f'refined: violations {viol}; min dP/lower {float(mn):.6f}, max dP/upper {float(mx):.6f}; max upper/dP {float(loose):.4g} '
      f'(at D, a, v_b-1, z*/z_b = {worst_par}), {float(ts):.4f} when v_b - 1 < 0.01')
