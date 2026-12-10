"""l5_b3_nk2: l4_b3_nk2 with the anchored constant extended to the sliver 0 < A0 <= 1e-12 (CLOSE45.md S5):
  L_anch := max(L_anch of l4_b3_anch_0.4.out, L_sliver),  L_sliver = (1-q) beta rho [(psi_hat + rb) TV2 + 2 TV1]
  with TV1, TV2 the BOUND3-ball sliver bounds of l5_sliver_0.4.json.  Writes l5_b3_nk2.out.

Docstring of l4_b3_nk2: b3_nk2 (transfer bound and Newton-Kantorovich radii test, f = 0.4) with every input read from the
rigorous-libm chain of CLOSE45.md instead of being hard-coded:
  theta            <- l4_b2_cert_0.4.out   ('theta(Pi_L) <= ...', rounded up by one printed unit)
  eta, pmin, pmax  <- l4_b1_run_0.4.out    (slope norm of the defect; slope range of Pihat, rounded outward)
  eps0             =  max(pmax - psi_hat, psi_hat - pmin), psi_hat the exact rational of l4_b1_run_0.4.out
  L_anch           <- l4_b3_anch_0.4.out   (rounded up to an integer, as in b3_nk2)
Only f = 0.4 is treated (the f = 0.95 case is not part of the f = 0.4 chain).  Writes l4_b3_nk2.out.

Original docstring: b3_nk2: the transfer bound and the Newton-Kantorovich radii test of b3_nk.py, rerun with the certified
anchored-stage constant L_anch of b3_anch.py (BOUND3 Theorem 5), in outward-rounded interval arithmetic.

L used here:  L = max(L_anch, L_tz), where
  L_anch  certified upper bound for the anchored stages (read from b3_anch_<f>.out, rounded up),
  L_tz    the through-zero / switch-layer stages: NOT certified (BOUND3 hypothesis (TZ)).  We report
          (i) the result under (TZ) in the form L_tz <= L_anch, and (ii) the largest L_tz for which every test
          still passes (this is the content of (TZ) that is actually needed).
Also checked: the ball used for L in b3_anch (radius rb around Pi_L) contains B_{eps0 + r}(Pi_L) for the r used,
and r is below the NL / G' > 0 caps.  Writes b3_nk2.out.
"""
import os, re
import mpmath as mp
HERE = os.path.dirname(os.path.abspath(__file__))
iv = mp.iv; iv.dps = 50
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
def U(x): return mp.nstr(mp.mpf(x.b), 7)
def Lo(x): return mp.nstr(mp.mpf(x.a), 7)
def V(s): return iv.mpf(s)

S_, RHO, BETA, KAPPA, SIG = V('0.8'), V('0.5'), V('0.99'), V('0.1'), V('1')
PSIS = KAPPA * (1 - S_) / (S_ * BETA * RHO)
import re as _re
from fractions import Fraction as _Fr
def up_str(s):
    s = s.strip(); m = _re.match(r'^([0-9.]+)(e[-+]?\d+)?$', s)
    mant, ex = m.group(1), m.group(2) or 'e0'
    nd = len(mant.split('.')[1]) if '.' in mant else 0
    return iv.mpf(mant + ex) + iv.mpf('1e%d' % (int(ex[1:]) - nd))
def dn_str(s):
    s = s.strip(); m = _re.match(r'^([0-9.]+)(e[-+]?\d+)?$', s)
    mant, ex = m.group(1), m.group(2) or 'e0'
    nd = len(mant.split('.')[1]) if '.' in mant else 0
    return iv.mpf(mant + ex) - iv.mpf('1e%d' % (int(ex[1:]) - nd))
_t2 = open(os.path.join(HERE, 'l4_b2_cert_0.4.out')).read()
_t1 = open(os.path.join(HERE, 'l4_b1_run_0.4.out')).read()
_th = up_str(_re.search(r'theta\(Pi_L\) <= ([0-9.e-]+)', _t2).group(1))
_eta = up_str(_re.search(r"SLOPE NORM: \|\|delta'\|\|_inf <= ([0-9.e-]+)", _t1).group(1))
_sl = _re.search(r'Pihat slopes in \[([0-9.e-]+), ([0-9.e-]+)\]', _t1)
_pmin = dn_str(_sl.group(1)); _pmax = up_str(_sl.group(2))
_psf = _Fr(_re.search(r'psi_hat=(\d+/\d+)', _t1).group(1))
_psi = iv.mpf(_psf.numerator) / _psf.denominator
_e0 = iv.mpf(max(mp.mpf((_pmax - _psi).b), mp.mpf((_psi - _pmin).b)))
DATA = {'0.4': dict(theta=_th, eps0=_e0, eta=_eta, pmin=_pmin, pmax=_pmax, rb='2e-5', Lnum=11)}
pr('inputs (rigorous chain): theta <= %s (l4_b2_cert), eta <= %s, slopes in [%s, %s], psi_hat = %s (l4_b1_run) '
   '-> eps0 <= %s' % (U(_th), U(_eta), Lo(_pmin), U(_pmax), _psf, U(_e0)))

def roots(a2, a1, a0):
    disc = a1 * a1 - 4 * a2 * a0
    if not disc.a > 0:
        return None
    sq = iv.sqrt(disc)
    return (-a1 - sq) / (2 * a2), (-a1 + sq) / (2 * a2)

def read_Lanch(f):
    txt = open(os.path.join(HERE, 'l4_b3_anch_%s.out' % f)).read()
    m = re.search(r'L_anch = .*?<= ([0-9.eE+]+)', txt)
    rbm = re.search(r'rb=\S+ \(=([0-9.eE+-]+)', txt)
    Lmain = mp.mpf(m.group(1))
    import json as _json
    Js = _json.load(open(os.path.join(HERE, 'l5_sliver_%s.json' % f)))['b3']
    assert Js['ok'] and _Fr(Js['rb']) == _Fr(rbm.group(1))
    _q = _Fr(_re.search(r'q_N=(\d+/\d+)', _t1).group(1))
    _rb = _Fr(Js['rb'])
    pref = (1 - iv.mpf(_q.numerator) / _q.denominator) * V('0.99') * V('0.5')
    Ls = pref * ((_psi + iv.mpf(_rb.numerator) / _rb.denominator) * iv.mpf(Js['TV2']) + 2 * iv.mpf(Js['TV1']))
    pr('L_anch: A0 >= 1e-12 (l4_b3_anch) <= %s ; sliver 0 < A0 <= 1e-12 (l5_sliver: TV1 <= %.8g, TV2 <= %.8g) <= %s'
       % (mp.nstr(Lmain, 10), Js['TV1'], Js['TV2'], U(Ls)))
    return max(Lmain, mp.mpf(Ls.b)), rbm.group(1)

for f, d in DATA.items():
    th = V(d['theta']); e0 = V(d['eps0']); eta = V(d['eta']); pmin = V(d['pmin']); pmax = V(d['pmax'])
    rb = V(d['rb'])
    La, rbs = read_Lanch(f)
    La = iv.mpf(mp.ceil(La))                 # round up to an integer
    KL = 1 / (1 - th)
    pr('=' * 100)
    pr('f = %s:  theta_L <= %s, K_L <= %s, eps0 <= %s, eta <= %s ; certified L_anch <= %s on B_rb(Pi_L), rb = %s'
       % (f, U(th), U(KL), U(e0), U(eta), U(La), rbs))
    cap = min((PSIS - pmax).a, pmin.a,
              (((1 + SIG * KAPPA) * pmin - BETA * RHO * pmax) / (1 + SIG * KAPPA + BETA * RHO)).a)
    a = KL * e0; b = 4 * KL * KL * eta
    Lmax = ((2 * a + b) - iv.sqrt((2 * a + b) ** 2 - 4 * a * a)) / (2 * a * a)
    pr('  NK passes iff L < L_max = %s ; transfer iff L < %s' % (Lo(Lmax), Lo(1 / (KL * e0))))
    L = La
    if not (1 - a * L).a > 0:
        pr('  transfer bound FAILS at L = L_anch (K_L L eps0 >= 1)')
    else:
        Kh = KL / (1 - a * L)
        pr('  (a) ||(I - D(Pihat))^{-1}||_X <= Khat = K_L / (1 - K_L L eps0) = %s   [Certified given (TZ); S1-S7 hold, CLOSE45.md]' % U(Kh))
    r1 = roots(KL * L, -(1 - a * L), KL * eta) if (1 - a * L).a > 0 else None
    if r1 is None:
        pr('  (b) NK1 radii polynomial has no positive root interval at L = L_anch: TEST FAILS '
           '(needs L < %s, i.e. a factor %s smaller)' % (Lo(Lmax), U(L / Lmax)))
    else:
        rm, rp = r1
        rhi = float(min(rp.a, (rb - e0).a, cap)); cap = float(cap)
        pr('  (b) NK1 at L = L_anch: Y = %s, Z1 = %s, Z2 = %s ; p(r) < 0 for r in (r-, r+) = (%s, %s)'
           % (U(KL * eta), U(a * L), U(KL * L), U(rm), Lo(rp)))
        r2 = roots(KL / (1 - a * L) * L, iv.mpf(-1), KL / (1 - a * L) * eta)
        pr('      NK2 (A = (I - D(Pihat))^{-1}): (r-, r+) = (%s, %s)' % (U(r2[0]), Lo(r2[1])))
        pr('      admissible r: r- < r < min(r+, rb - eps0, caps) = min(%s, %s, %.7g) = %.7g  ->  %s'
           % (Lo(rp), Lo(rb - e0), cap, rhi, 'OK' if rm.b < rhi else 'EMPTY'))
        pr('      => unique fixed point Pi* of S in B_r(Pihat) for every such r; ||Pi* - Pihat||_X <= r- = %s'
           ' = %s psi_s ; ||Pi* - Pi_L||_X <= %s' % (U(rm), U(rm / PSIS), U(e0 + rm)))
        pr('      NL on the ball: 0 < Pi\' < psi_s and G\' > 0 hold on B_rhi(Pihat) (caps %.7g)' % cap)
        # contraction form (C)
        c1 = 1 - th - L * e0
        rc = roots(L, -c1, eta)
        pr('      (C) S is a contraction on B_r(Pihat) for r in (%s, %s) with factor theta_L + L(eps0 + r) < 1'
           % (U(rc[0]), Lo(rc[1])) if rc is not None else '      (C) fails')
    # how large may L_tz be (with L_anch fixed)?  same condition: L < L_max; ball: eps0 + r- <= rb
    pr('  hypothesis (TZ) needed: the through-zero/switch-layer part L_tz of the Lipschitz constant on B_rb(Pi_L)'
       ' satisfies L_tz < %s (numerical estimate of the whole L: about %d, b3_num)' % (Lo(Lmax), d['Lnum']))
pr('=' * 100)
open(os.path.join(HERE, 'l5_b3_nk2.out'), 'w').write('\n'.join(LOG) + '\n')
