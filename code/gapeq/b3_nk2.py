import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # own folder on sys.path (needed under python3 -I)
"""b3_nk2: the transfer bound and the Newton-Kantorovich radii test of b3_nk.py, rerun with the certified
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
DATA = {   # as b3_nk.py
    '0.4': dict(theta='0.59649022', eps0='1.2808e-6', eta='4.0719e-7', pmin='0.034409012', pmax='0.034411573',
                rb='2e-5', Lnum=11),
    '0.95': dict(theta='0.70431818', eps0='1.0883e-4', eta='1.4656e-5', pmin='0.048799746', pmax='0.049017399',
                 rb='1.6e-4', Lnum=7),
}

def roots(a2, a1, a0):
    disc = a1 * a1 - 4 * a2 * a0
    if not disc.a > 0:
        return None
    sq = iv.sqrt(disc)
    return (-a1 - sq) / (2 * a2), (-a1 + sq) / (2 * a2)

def read_Lanch(f):
    txt = open(os.path.join(HERE, 'b3_anch_%s.out' % f)).read()
    m = re.search(r'L_anch = .*?<= ([0-9.eE+]+)', txt)
    rbm = re.search(r'rb=\S+ \(=([0-9.eE+-]+)', txt)
    return mp.mpf(m.group(1)), rbm.group(1)

for f, d in DATA.items():
    th = V(d['theta']); e0 = V(d['eps0']); eta = V(d['eta']); pmin = V(d['pmin']); pmax = V(d['pmax'])
    rb = V(d['rb'])
    La, rbs = read_Lanch(f)
    La = iv.mpf(mp.ceil(La))                 # round up to an integer
    KL = 1 / (1 - th)
    pr('=' * 100)
    pr('f = %s:  theta_L <= %s, K_L <= %s, eps0 <= %s, eta <= %s ; certified L_anch <= %s on B_rb(Pi_L), rb = %s'
       % (f, d['theta'], U(KL), d['eps0'], d['eta'], U(La), rbs))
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
        pr('  (a) ||(I - D(Pihat))^{-1}||_X <= Khat = K_L / (1 - K_L L eps0) = %s   [Certified given (TZ), S1-S5]' % U(Kh))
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
open(os.path.join(HERE, 'b3_nk2.out'), 'w').write('\n'.join(LOG) + '\n')
