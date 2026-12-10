"""f9_anch <f> <r> <M> [ratio]: the anchored engine of BOUND3 Prop. 4 (l4_b3_core.anchored_cell, rigorous
elementary functions, unchanged) and the sliver of CLOSE45 Prop. S (l5_sliver.sliver_cell, unchanged), run with a
PRIOR-LOCAL ball radius (F95.md, Lemma LOC).

Set-up.  B = {P odd : ||P - Pihat||_X <= r, ||P''|| <= M}, Pi_L = psi_hat p with psi_hat = f9_psi_<f>.json.
For a prior p >= 0 the fields Delta_p, Dl_p depend on P' only on the window |y| <= Y(p) = p + 4/5 (paper units;
scaled p), so every P in B satisfies, at p,
    sup_window |P' - psi_hat| <= delta(p) := E0(Y(p)) + r,   E0(Y) = sup_{|y|<=Y} |Pihat' - psi_hat|  (exact).
A field with anchor value A0 in a cell [A0a, A0b] arises only at priors with c_L d0(p) in [A0a - a dG, A0b + a dG]
(d0 = k p - 1, |A0_P - c_L d0| <= a delta(p) <= a dG, dG = E0(8/5) + r); on those priors delta(p) <= delta_cell :=
E0(Y(p_hi)) + r, p_hi = (1 + (A0b + a dG)/c_L)/k.  The engine at that cell is run on Ball(f, delta_cell).
Envelopes per cell: std (a, b) -> TV0, TV1;  mix2 (1, b/a) -> TV2 (REF with |H_delta| <= a delta: H/(a delta) and
the constant 1 both lie in (1, b/a));  gt (eps_g, b M), eps_g = (beta/kappa) delta_cell -> TV1.
Cells: the sliver (0, 1e-12] (Lemma L + engine with A0a = 0, Y = 1e-6) and geometric cells [1e-12, A0max].
Through-zero priors: p <= p_tz = (1 + a dG/c_L)/k, delta_tz = E0(Y(p_tz)) + r.
All Fractions exact; floats passed to the engine are rounded outward.  Writes f9_anch_<f>.json/.out.
"""
import os, sys, time, math, json
import warnings; warnings.filterwarnings('ignore')
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import f9_common as F
f = sys.argv[1]; r = Fr(sys.argv[2]); Mfr = Fr(sys.argv[3])
RAT = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5
Mo, psi = F.register(f)
assert F.get_psi(f) is not None, 'run f9_psi.py first'
from l4_b2_core import from_fr, BETA, KAPPA, PBAR, S_, RHO
from l4_b3_core import Ball, Envelope, anchored_cell, u_
from l5_sliver import sliver_cell
OUT = os.path.join(HERE, 'f9_anch_%s' % f)
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
def fup(x):
    return float(from_fr(Fr(x)).hi)
t0 = time.time()
A0MIN = 1e-12; YL = 1e-6
B0 = Ball(f, Fr(0)); C = B0.CL
assert C.psi == psi
cL = 1 - C.Dfr; kk = C.kfr
afr = BETA / KAPPA * PBAR; bfr = BETA / KAPPA * S_ * RHO
a = fup(afr); b = fup(bfr)
E0g = F.E0(Mo, psi, Fr(8, 5)); dG = E0g + r
SC = 19.70451767 / float(C.gam.hi)
def Ypap(p):
    return min(p + Fr(4, 5), Fr(8, 5))
def rup(x):
    """x rounded UP to a multiple of 1e-15 (exact)."""
    x = Fr(x); return Fr(-((-x.numerator * 10 ** 15) // x.denominator), 10 ** 15)
def delta_for_A0hi(A0b):
    """delta_cell for anchor values <= A0b (A0b a float, converted exactly), rounded up."""
    ph = (1 + (Fr(A0b) + afr * dG) / cL) / kk
    return rup(F.E0(Mo, psi, Ypap(ph)) + r), ph
ptz = (1 + afr * dG / cL) / kk
dtz = rup(F.E0(Mo, psi, Ypap(ptz)) + r)
A0max = u_(fup(cL * (kk * PBAR - 1) + afr * dG))
pr('f9_anch f=%s psi_hat=%s (%.13f) q=%s r=%s M=%s; c_L=%.10g k=%.10g p_s=%.8g (scaled)'
   % (f, psi, float(psi), Mo.q, r, Mfr, float(cL), float(kk), float(1 / kk)))
pr('  E0 global = %.6e -> dG = %.6e ; through-zero priors p <= %.8g : delta_tz = %.6e' % (float(E0g), float(dG), float(ptz), float(dtz)))
edges = [A0MIN]
while edges[-1] < A0max:
    edges.append(min(edges[-1] * RAT, A0max))
cells = []
okall = True
def run_cell(kind, A0a, A0b, dl):
    B = Ball(f, dl); E = Envelope(B, SC)
    eps_g = fup(BETA / KAPPA * dl); bM = fup(bfr * Mfr)
    env = dict(std=(a, b), mix2=(1.0, u_(b / a * (1 + 1e-15))), gt=(eps_g, bM))
    res = {}
    for kname, (A, Bv) in env.items():
        B.a, B.b = A, Bv
        rr = sliver_cell(B, E, A0b, YL, SC) if kind == 'sliver' else anchored_cell(B, E, A0a, A0b, SC=SC)
        res[kname] = dict(TV0=rr['TV0'], TV1=rr['TV1'], TV2=rr['TV2'], ok=rr['ok'])
    return dict(kind=kind, A0a=A0a, A0b=A0b, delta=str(dl), delta_f=fup(dl), eps_g=eps_g, bM=bM, env=env,
                Dm=B.Dm, Dp=B.Dp, res=res, ok=all(v['ok'] for v in res.values()))
dl0, _ = delta_for_A0hi(A0MIN)
cells.append(run_cell('sliver', 0.0, A0MIN, dl0))
for i in range(len(edges) - 1):
    a0, a1 = edges[i], u_(edges[i + 1])
    dl, ph = delta_for_A0hi(a1)
    cells.append(run_cell('cell', a0, a1, dl))
okall = all(c['ok'] for c in cells)
pr('  cells: sliver + %d geometric (ratio %.3g) on [%.0e, %.6g]; all ok: %s ; %.0fs' % (len(cells) - 1, RAT, A0MIN, A0max, okall, time.time() - t0))
pr('  %-24s %-11s %-9s %-9s %-11s %-11s %-11s' % ('A0 cell', 'delta', 'TV0', 'TV1 std', 'TV2 mix2', 'TV1 gt', 'Dl band'))
for c in cells[::max(1, len(cells) // 25)] + [cells[-1]]:
    pr('  [%.3e, %.3e] %.4e %.6f %.6g %.6g %.6g [%.8f, %.8f]' % (c['A0a'], c['A0b'], c['delta_f'], c['res']['std']['TV0'],
       c['res']['std']['TV1'], c['res']['mix2']['TV2'], c['res']['gt']['TV1'], c['Dm'], c['Dp']))
pr('  total %.0fs' % (time.time() - t0))
json.dump(dict(f=f, psi=str(psi), q=str(Mo.q), r=str(r), M=str(Mfr), dG=str(dG), E0g=str(E0g), ptz=str(ptz),
               dtz=str(dtz), A0max=A0max, a=a, b=b, ok=okall, cells=cells), open(OUT + '.json', 'w'), indent=0)
open(OUT + '.out', 'w').write('\n'.join(LOG) + '\n')
