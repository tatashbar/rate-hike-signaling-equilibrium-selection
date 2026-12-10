"""First-order bound in place of (H4) at f = 0.1: the max over prior cells of L1 + |dTp| + |dTm| is compared with the budget
4 s/(1-q), where s is the largest value of sup ||DT(xi) - J_0||_w that the closing inequality allows at r = 6e-4 with the defect
of budget.py, item 3 (the argument without (H3)).  The budget is computed below in exact fractions and rounded down (0.6097).
Reads cells/final.jsonl (e-cells + end strips; masses for anchored cells), cells/swstrip.jsonl (switch-side strips + masses),
checks that the cells cover p in [0, 1] (negative priors by the mirror lemma) and prints the worst cell."""
import json, sys, math, numpy as np
import glob, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as F
from r13_solve import qof
KN, eps, eta, alpha, r = F('3.622'), F('0.05'), F('0.01'), F('1.2'), F('6e-4')
KB = KN/(1 - KN*eta); t = 1 + KB*alpha; theta = eps*t; Kc = t/(1 - theta)
dw = max(F('1.882e-6') + F('1e-4')*F('0.0171')/2, (F('1.882e-5') + F('1e-3')*F('0.0171')/2)/4)   # budget.py, item 3
budget = float(4*((1 - theta)*r - Kc*dw)/(Kc*r)/(1 - qof(0.5, 0.1)))*(1 - 1e-12)                   # 0.60972, rounded down
def up4(v): return '%.4f' % (math.ceil(v*1e4)/1e4)        # upper bounds are printed rounded up
cells = {}
for fn in sorted(glob.glob('cells/*_*.json')):           # per-cell files (final.jsonl can lose appends on the shared folder)
    b = os.path.basename(fn)
    if b.startswith('swstrip'): continue
    d = json.load(open(fn)); d.pop('U', None); d.pop('N', None)
    if d.get('pc', -1) < 0 or 'bound_total' not in d: continue
    d['kind'] = d.get('kind') if not b.startswith('n0') else 'near0'
    cells[(round(d['pc'], 4), d['h'])] = d
for fn in sorted(glob.glob('cells/swstrip_*.json')):
    d = json.load(open(fn)); d.pop('jobs', None); k = (round(d['pc'], 4), d['h'])
    if 'bound_total' in d: cells[k] = dict(cells.get(k, {}), **d, kind='switch')
iv = sorted((pc - h, pc + h, pc, cells[(pc, h)]) for (pc, h) in cells)
# finer cells first; a coarser cell is used only where finer cells leave a gap
U_ = []
def covered(a, b):
    x = a
    for (c, e) in sorted(U_):
        if c <= x + 1e-12 and e > x: x = e
    return x >= b - 1e-12
used = []
for a, b, pc, d in sorted(iv, key=lambda t: t[1] - t[0]):
    if not covered(a, b): used.append((a, b, pc, d)); U_.append((a, b))
used.sort(key=lambda t: t[0])
cov = 0.0; gaps = []
for a, b, pc, d in used:
    if a > cov + 1e-12: gaps.append((cov, a))
    cov = max(cov, b)
if cov < 1.0 - 1e-12: gaps.append((cov, 1.0))
worst = max(used, key=lambda t: t[3].get('bound_total', np.inf))
for a, b, pc, d in used:
    mass = d.get('dTp', 0.0 if d.get('kind') in ('tz', 'near0') else None)
    print('%7.4f [%6.4f, %6.4f] %-7s total %-9s e-cells %.4f  strips %.2e %.2e  dTp %s' % (pc, a, b, d.get('kind'), up4(d['bound_total']) if np.isfinite(d.get('bound_total', np.inf)) else 'inf',
          d.get('bound', np.nan), d.get('strip_plus', np.nan), d.get('strip_minus', np.nan), mass))
print('budget %.4f (rounded down); worst cell %s (rounded up) at %.4f; all cells below the budget: %s; gaps %s' % (math.floor(budget*1e4)/1e4, up4(worst[3].get('bound_total', np.inf)), worst[2],
      all(d.get('bound_total', np.inf) < budget for a, b, pc, d in used), gaps))
