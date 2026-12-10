"""qm_anch <r> <M1,M2,...> [ratio]: the anchored engine on the ball B_M(r, M) = {||P - Pi_M||_X <= r, ||P''|| <= M}
around the base point Pi_M = psi_M p (psi_M = 5/198, D_M = 9/10) of RESULT Thm 7 (QM.md section 2).

Set-up (QM.md Lemmas B, AN).  Every P in B_M(r, M) has fields with Dl in [D_M - b r, D_M + b r] (RESULT Lemma 2(c)),
and every anchored prior of P has anchor value A0 in (0, a r] (hp_qm (d)).  The rigorous engine of BOUND3 Prop. 4
(l4_b3_core.anchored_cell, UNCHANGED) and the sliver of CLOSE45 Prop. S (qm_core.qm_sliver_cell = l5_sliver.sliver_cell
with l* a parameter, Lemma L(b) holds for every l* in (1/2, lambda*(D-))) run on qm_core.QBall.around(D_M, r).
Cells: the sliver (0, 1e-12] (Y = 1e-6) and geometric cells [1e-12, A0max], A0max >= a r (rounded up).
Envelopes: std (a, b) -> TV0, TV1 ; mix2 (1, b/a) -> TV2 (Lemma REF with the virtual reference, |H| <= a r, |H'| <= b r)
           gt (eps_g, b M), eps_g = (beta/kappa) r -> TV1, one run per M in the list.
Output: qm_anch_<r>.json / .out (sups over all cells, and per cell).  Runs with python3 -I from any folder.
"""
import os, sys, time, json
import warnings; warnings.filterwarnings('ignore')
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(1, os.path.join(HERE, '..', 'gapeq'))
sys.dont_write_bytecode = True
import qm_core as Q
from l4_b3_core import Envelope, anchored_cell, u_
from l4_b2_core import BETA, KAPPA

rfr = Fr(sys.argv[1]); Ms = [Fr(x) for x in sys.argv[2].split(',')]
RAT = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
tag = sys.argv[1]
OUT = os.path.join(HERE, 'qm_anch_%s' % tag)
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
t0 = time.time()
A0MIN = 1e-12; YL = 1e-6
B = Q.QBall.around(Q.DMFR, rfr)
E = Envelope(B, B.SC)
ls = Q.best_lstar(B)
a, b = B.a, B.b
A0max = u_(Q.fup(Q.AFR * rfr) * (1 + 1e-12))
eps_g = Q.fup(BETA / KAPPA * rfr)
pr('qm_anch r = %s, M in %s: band Dl in [%.12f, %.12f] (D_M -+ b r), SC = %.6f, l* = %.6f (lambda*(D-) = %.10f), A0 in (0, %.6e]'
   % (rfr, [str(m) for m in Ms], B.Dm, B.Dp, B.SC, ls, float(B.Cm.R.lo), A0max))
env = dict(std=(a, b), mix2=(1.0, u_(b / a * (1 + 1e-15))))
for m in Ms:
    env['gt_%s' % m] = (eps_g, Q.fup(Q.BFR * m))
edges = [A0MIN]
while edges[-1] < A0max:
    edges.append(min(edges[-1] * RAT, A0max))


def run_cell(kind, A0a, A0b):
    res = {}
    for kname, (A, Bv) in env.items():
        B.a, B.b = A, Bv
        if kind == 'sliver':
            rr = Q.qm_sliver_cell(B, E, A0b, YL, B.SC, ls)
        else:
            rr = anchored_cell(B, E, A0a, A0b, SC=B.SC)
        res[kname] = dict(TV0=float(rr['TV0']), TV1=float(rr['TV1']), TV2=float(rr['TV2']), ok=bool(rr['ok']))
    B.a, B.b = a, b
    return dict(kind=kind, A0a=A0a, A0b=A0b, res=res, ok=all(v['ok'] for v in res.values()))


cells = [run_cell('sliver', 0.0, A0MIN)]
for i in range(len(edges) - 1):
    cells.append(run_cell('cell', edges[i], u_(edges[i + 1])))
ok = all(c['ok'] for c in cells)
assert cells[-1]['A0b'] >= A0max
sup = {}
for kname in env:
    sup[kname] = dict(TV0=max(c['res'][kname]['TV0'] for c in cells), TV1=max(c['res'][kname]['TV1'] for c in cells),
                      TV2=max(c['res'][kname]['TV2'] for c in cells))
pr('  cells: sliver + %d geometric (ratio %.3g) on [%.0e, %.6e]; all ok: %s ; %.0fs' % (len(cells) - 1, RAT, A0MIN, A0max, ok, time.time() - t0))
pr('  %-26s %-10s %-12s %-12s %s' % ('A0 cell', 'TV0 std', 'TV1 std', 'TV2 mix2', 'TV1 gt (per M)'))
for c in cells[::max(1, len(cells) // 20)] + [cells[-1]]:
    pr('  [%.3e, %.3e] %.6f %.6g %.6g %s' % (c['A0a'], c['A0b'], c['res']['std']['TV0'], c['res']['std']['TV1'],
       c['res']['mix2']['TV2'], ' '.join('%.6g' % c['res']['gt_%s' % m]['TV1'] for m in Ms)))
pr('  SUP over (0, A0max]: TV0 std %.9g, TV1 std %.9g, TV2 mix2 %.9g ; TV1 gt: %s'
   % (sup['std']['TV0'], sup['std']['TV1'], sup['mix2']['TV2'], ', '.join('M=%s: %.9g' % (m, sup['gt_%s' % m]['TV1']) for m in Ms)))
pr('[verdict] engine rows on B_M(r=%s): %s [Certified if ok] ; %.0fs' % (rfr, 'ok' if ok else 'FAILED', time.time() - t0))
json.dump(dict(r=str(rfr), Ms=[str(m) for m in Ms], ratio=RAT, lstar=ls, Dm=B.Dm, Dp=B.Dp, A0max=A0max, eps_g=eps_g,
               env={k: list(v) for k, v in env.items()}, ok=ok, sup=sup, cells=cells), open(OUT + '.json', 'w'), indent=0)
open(OUT + '.out', 'w').write('\n'.join(LOG) + '\n')
