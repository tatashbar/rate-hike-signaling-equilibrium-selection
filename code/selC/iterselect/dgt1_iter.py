"""D>1: iterated D1 on (a) Prop 4.5 central pool + Riley-top tails (a<4D(D-1)), (b) double-Riley (a>=4D(D-1), continuous:
only beyond-range rates), checked at a just above 4D(D-1)."""
import sys, numpy as np, warnings; warnings.filterwarnings('ignore')
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..')]
from dgt1_partial import roots_rho, tail, build
from common import Game, onpath_ic
from iterd1 import iterate, best_deterrence
pts = [(1.6, 0.1, 1.0), (1.6, 0.1, 0.3), (1.3, 0.1, 0.3), (2.5, 0.05, 1.5), (2.5, 0.3, 3.0),
       (1.8, 0.5, 0.5), (2.2, 0.1, 2.0), (1.4, 0.2, 0.2), (3.0, 0.5, 4.0), (1.15, 0.05, 0.2)]
# add points with a just below 4D(D-1)
for (B, C) in [(1.6, 0.1), (1.3, 0.1), (2.2, 0.1), (1.15, 0.05)]:
    D = B - C; pts.append((B, C, 0.97*4*D*(D - 1)))
nz = 8001
for (B, C, a) in pts:
    g = Game(B, C, a); rr = roots_rho(g); rho = [x for x in rr if x < g.cFI]
    if not rho: print(B, C, a, 'no type (ii) root'); continue
    rho = rho[0]; sol = tail(g, 1.0, rho)
    if not len(sol.t_events[1]): print(B, C, a, 'no Riley point'); continue
    z2 = 1/sol.y_events[1][0][1]
    if z2 >= 1: print(B, C, a, 'z2>=1'); continue
    r_t, m_t, _ = build(g, 1.0, rho, 'ii')
    zs = np.unique(np.r_[np.linspace(-1, 1, nz), z2 + np.geomspace(1e-9, 1e-2, 200), -z2 - np.geomspace(1e-9, 1e-2, 200), z2, -z2])
    rz = np.zeros_like(zs); mz = np.zeros_like(zs); up = zs >= z2; dn = zs <= -z2
    rz[up] = np.interp(zs[up], m_t, r_t); mz[up] = zs[up]; rz[dn] = -np.interp(-zs[dn], m_t, r_t); mz[dn] = zs[dn]
    viol, U = onpath_ic(g, zs, rz, mz)
    r2 = np.interp(z2, m_t, r_t)
    fails = 0; first = None; k = 30
    for rp in r2*np.r_[np.geomspace(1e-6, 0.5, k//2), 1 - np.geomspace(1e-6, 0.5, k//2)]:
        M, H = iterate(B, C, a, rp, zs, U, -1.0, 1.0); gg, mm = best_deterrence(B, C, a, rp, zs, U, M, nm=300)
        if gg > 1e-10:
            fails += 1
            if first is None: first = (rp/r2, M, len(H), gg)
    print(f"B={B} C={C} a={a:.4g} D={B-C:.3g} a/4D(D-1)={a/(4*(B-C)*(B-C-1)):.3f} z2={z2:.4f} viol={viol:.1e}: iterated D1 fails at {fails}/{k} gap rates",
          '' if first is None else f"e.g. r/r(z2)={first[0]:.3g} hull [{first[1][0]:.4f},{first[1][1]:.4f}] rounds {first[2]} gain {first[3]:.2e}", flush=True)
