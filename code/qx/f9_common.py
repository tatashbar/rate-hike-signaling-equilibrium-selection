"""f9_common: shared helpers of the f9_* chain (F95.md).  Imported, never run; writes nothing.

1. Model(f) for every gap position f (Nh = 41: l4_b1_core; Nh = 81, refined spline, stored as 'Nh' in
   f9_psi_<f>.json or F9_NH: f9_b1_core, identical except for the knot spacing): l4_b1_core.Model reads its float solution vector from r1_solutions.npz; for
   f not stored there we read f9_solutions.npz (written by f9_solve.py, same solver and settings).  The vector only
   selects the exact rational spline Pihat; every bound is computed from that spline.
2. The base slope psi_hat(f) of the linear reference Pi_L = psi_hat p is a FREE exact rational (BOUND2 certifies
   at whatever psi_hat it is given).  F95.md section 3 centres it on the slopes that the switch-layer priors see
   (window centring); the choice is stored in f9_psi_<f>.json so that every script uses the same value.
   l4_b2_core.PSI / QN are extended in place (the l4 modules look them up by f).
3. E0(Y): sup_{|y| <= Y} |Pihat'(y) - psi_hat| EXACTLY (paper units for y; slopes are unit free), from the
   quadratic pieces of Pihat' (endpoints and interior vertices), as a Fraction.
"""
import os, sys, json
import numpy as np
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import l4_b1_core as B1
import f9_b1_core as B1f
import l4_b2_core as B2
from l4_b1_core import peval

_R1 = os.path.join(HERE, 'r1_solutions.npz'); _F9 = os.path.join(HERE, 'f9_solutions.npz')
def PSIJ(f):
    return os.path.join(HERE, 'f9_psi_%s.json' % f)


def get_nh(f):
    if os.path.exists(PSIJ(f)):
        return int(json.load(open(PSIJ(f))).get('Nh', 41))
    return int(os.environ.get('F9_NH', '41'))


def solution(f, key_fmt='0.8_0.5_1.0_%s_5'):
    nh = get_nh(f)
    key = key_fmt % f + ('' if nh == 41 else '_Nh%d' % nh)
    d = np.load(_R1)
    if key in d.files:
        return d[key]
    return np.load(_F9)[key]


def _model_init(s, f, key_fmt='0.8_0.5_1.0_%s_5'):
    # identical to l4_b1_core.Model.__init__ except for the source of the float vector
    s.f = f
    import gapmodel as GM
    sol = solution(f, key_fmt)
    qm = GM.qM(0.8, 0.5, 1.0); qb, _ = GM.qbar(0.8, 0.5, 1.0)
    s.q_float = qm + float(f) * (qb - qm)
    s.q = Fr(qm + float(f) * (qb - qm)).limit_denominator(10 ** 9)
    s.vh = sol
    s._spline(sol)
    s._dens()
    s.gx, s.gw = B1.gl4()
    s._consts()


def _model_init_f9(s, f, key_fmt='0.8_0.5_1.0_%s_5'):
    s.f = f
    import gapmodel as GM
    sol = solution(f, key_fmt)
    qm = GM.qM(0.8, 0.5, 1.0); qb, _ = GM.qbar(0.8, 0.5, 1.0)
    s.q_float = qm + float(f) * (qb - qm)
    s.q = Fr(qm + float(f) * (qb - qm)).limit_denominator(10 ** 9)
    s.vh = sol
    s._spline(sol)
    s._dens()
    s.gx, s.gw = B1f.gl4()
    s._consts()


B1.Model.__init__ = _model_init
B1f.Model.__init__ = _model_init_f9
_MODELS = {}


def model(f):
    if f not in _MODELS:
        _MODELS[f] = B1f.Model(f) if get_nh(f) != 41 else B1.Model(f)
    return _MODELS[f]


def slope_pieces(M):
    """list of (y_a, y_b, quadratic coeffs in local t) of Pihat' (paper units)."""
    out = []
    for i, c in enumerate(M.Pi1.c):
        out.append((M.Pi.knot(i), M.Pi.knot(i) + M.Pi.hs, c))
    return out


def slope_range(M, Y):
    """exact (min, max) of Pihat' on [-Y, Y] (paper units), Y a Fraction; Pihat' is even, so [0, Y] suffices."""
    Y = Fr(Y); lo = hi = None
    for (ya, yb, c) in slope_pieces(M):
        a, b = max(ya, Fr(0)), min(yb, Y)
        if a > b: continue
        x0 = ya
        cand = [peval(c, a - x0), peval(c, b - x0)]
        c = list(c) + [Fr(0)] * (3 - len(c))
        if c[2] != 0:
            tv = -c[1] / (2 * c[2])
            if a - x0 < tv < b - x0: cand.append(peval(c, tv))
        mn, mx = min(cand), max(cand)
        lo = mn if lo is None else min(lo, mn); hi = mx if hi is None else max(hi, mx)
    return lo, hi


def E0(M, psi, Y):
    lo, hi = slope_range(M, Y)
    return max(hi - Fr(psi), Fr(psi) - lo)


def get_psi(f):
    if os.path.exists(PSIJ(f)):
        return Fr(json.load(open(PSIJ(f)))['psi'])
    return None


def register(f, psi=None):
    """extend l4_b2_core.PSI/QN for f (psi: Fraction; default the stored f9 choice, else the Model midpoint)."""
    M = model(f)
    if psi is None:
        psi = get_psi(f)
    if psi is None:
        psi = M.psi
    B2.PSI[f] = Fr(psi); B2.QN[f] = M.q
    return M, Fr(psi)


def pk_grid(spec):
    """piecewise-uniform prior grid on [0, 8/5] (paper units) from 'y1:n1,y2:n2,...' (f9_wrap, F9_PK)."""
    pts = [np.array([0.0])]; y0 = 0.0
    for item in spec.split(','):
        y, n = item.split(':'); y = float(y); n = int(n)
        assert y > y0 and n >= 1
        pts.append(np.linspace(y0, y, n + 1)[1:]); y0 = y
    assert y0 == 1.6
    pk = np.concatenate(pts); pk[-1] = 1.6
    assert np.all(np.diff(pk) > 0)
    return pk
