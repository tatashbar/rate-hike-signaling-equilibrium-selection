"""Jumps very close to m0 in the computed through-zero stage games (prior p = 0): does condition (T) of
Proposition S7 rescue the jumps that Corollary S10 does not cover (gap width 2d below ell_plus(b))?
K and G are interpolated by cubic splines from the solver's grid and refined near m0; the hull is that of c(I) on
the whole interval.  For b = m0 + x with 2a Delta(b)/(1+a) = f ell_plus(m0) and the narrowest jump d = (1+th) a Delta(b)/(1+a),
we solve the Up branch above b from local IC and scan eps in (0, 2d): T+ = {t > b : r - w(t) >= gamma_lo(K(t))} and
(T): G(t) < r - w_L and g_b(c(t)) > 0 on cl T+.  Numerical check only.
Run: cd /tmp && python3 -I <path>/nearm0_T.py"""
import sys, os, json, glob, numpy as np
from scipy.interpolate import CubicSpline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nl_stage import Game
from d1engine import lower_hull
OUT = os.path.dirname(os.path.abspath(__file__))
files = sorted(f for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gap_calib', 'out', 'nl_*.json')) if 'grid' not in f)
res = []
for f in files:
    g = Game(f); a = g.a
    S = g.stage_at(g.NP//2); z, H, G = S['z'], S['H'], S['G']; K = H - G; Dl = z - K
    cK = CubicSpline(z, K); cG = CubicSpline(z, G); cKp = cK.derivative()
    m0 = float(np.interp(0, Dl, z))
    zf = np.unique(np.concatenate([z, np.linspace(m0 - 0.02, m0 + 0.05, 70001)]))
    Kf = cK(zf); Gf = cG(zf)
    glo = lower_hull(Kf, Gf); ellf = Gf - glo
    ell0 = float(np.interp(m0, zf, ellf))
    for fr in (0.2, 0.5, 0.9, 1.5, 3.0):
        for th in (0.0, 0.5):
            Delta_b = fr*ell0*(1+a)/(2*a)
            from scipy.optimize import brentq
            b = brentq(lambda x: x - cK(x) - Delta_b, m0, m0 + 0.05)
            Kb = float(cK(b)); Gb = float(cG(b)); wfi = (Kb + a*b)/(1+a); d = (1+th)*a*Delta_b/(1+a)
            wR, wL = wfi + d, wfi - d
            # Up branch above b, RK4 on a fine grid (w' blows up at b when th = 0: start a hair above)
            ts = np.linspace(b, b + 0.01, 20001); w = np.empty_like(ts); w[0] = wR
            fun = lambda t, x: cKp(t)*(x - cK(t))/((1+a)*(x - (cK(t) + a*t)/(1+a)))
            if th == 0.0:
                w[0] = wR + 1e-12
            for i in range(len(ts)-1):
                h = ts[i+1]-ts[i]; x = w[i]; t = ts[i]
                k1 = fun(t, x); k2 = fun(t+h/2, x+h*k1/2); k3 = fun(t+h/2, x+h*k2/2); k4 = fun(t+h, x+h*k3)
                w[i+1] = x + h*(k1+2*k2+2*k3+k4)/6
            Kt = cK(ts); Gt = cG(ts); gl = np.interp(Kt, Kf, glo)
            U = (Kb - wR)**2 + a*(b - wR)**2
            ok_any = False; best = None; scan = []
            for e in np.linspace(0, 2*d, 41)[1:-1]:
                r = Gb + wR - e
                surv = (r - w[1:]) >= gl[1:]
                Tp = ts[1:][surv]; GT = Gt[1:][surv]; KT = Kt[1:][surv]
                v = r - GT; gbT = U - ((KT - v)**2 + a*(b - v)**2)
                T1 = bool(np.all(GT < r - wL)); T2 = bool(np.all(gbT > 0))
                tbar = float(Tp.max() - b) if len(Tp) else 0.0
                scan.append((float(e/(2*d)), int(surv.sum()), tbar, T1, T2))
                if T1 and T2:
                    ok_any = True
            row = dict(src=g.src, a=a, m0=m0, ell0=ell0, frac=fr, theta=th, b_minus_m0=float(b - m0), width=float(2*d),
                       width_over_ell=float(2*d/ell0), T_holds_for_some_eps=ok_any, eps_ok_frac=[s[0] for s in scan if s[3] and s[4]],
                       first_T1_fail=[s for s in scan if not s[3]][:1], first_T2_fail=[s for s in scan if not s[4]][:1])
            res.append(row)
            print(g.src, 'a=%.3g frac=%.1f th=%.1f width/ell=%.2f T-some-eps=%s okfr=%s' % (a, fr, th, row['width_over_ell'], ok_any,
                  [round(x, 3) for x in row['eps_ok_frac']][:3] + (['...'] if len(row['eps_ok_frac']) > 3 else [])), flush=True)
json.dump(res, open(os.path.join(OUT, 'nearm0_T.json'), 'w'), indent=1)
