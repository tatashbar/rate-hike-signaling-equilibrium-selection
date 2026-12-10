"""f9_solve [--Nh <Nh> <Nm>] <f1> <f2> ...: float (Anderson) solutions of the continuous model at calibration B = (0.8, 0.5, 1),
n = 5 (n1, n2) = (4, 1), Nh = 41 half-grid values (default; Nh = 81 for the refined spline of F95.md), q = qM + f (qbar - qM): exactly the solver and the settings of
r1_gap_eq.py (gapmodel.GapModel.solve, tol 1e-11).  The solution vector only SELECTS the exact rational spline
Pihat of l4_b1_core.Model (its floats play no role in any bound).  Keys as in r1_solutions.npz.
Writes f9_solutions.npz (merged with any existing entries) and f9_solve.out.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import gapmodel as GM
NPZ = os.path.join(HERE, 'f9_solutions.npz'); OUT = os.path.join(HERE, 'f9_solve.out')
sols = dict(np.load(NPZ)) if os.path.exists(NPZ) else {}
log = open(OUT).read().splitlines() if os.path.exists(OUT) else []
qm = GM.qM(0.8, 0.5, 1.0); qb, _ = GM.qbar(0.8, 0.5, 1.0)
args = sys.argv[1:]
NH = 41; NM = 801
if args and args[0] == '--Nh':
    NH = int(args[1]); NM = int(args[2]); args = args[3:]
for f in args:
    t0 = time.time()
    q = qm + float(f) * (qb - qm)
    G = GM.GapModel(0.8, 0.5, 1.0, q, 4, 1, Nh=NH, Nm=NM)
    v, res = G.solve(v0=None, tol=1e-11, maxit=400)
    pm = 0.5 * (G.ph[1:] + G.ph[:-1]); sp = G.spline(v)
    rmid = np.abs(G.S(v, pm) - sp(pm)).max()
    key = '0.8_0.5_1.0_%s_5' % f + ('' if NH == 41 else '_Nh%d' % NH)
    sols[key] = v
    s = 'Nh=%d Nm=%d f=%s q=%.15f iters=%d res(nodes)=%.2e res(mid)=%.2e  (%.0fs)' % (NH, NM, f, q, len(res), res[-1], rmid, time.time() - t0)
    print(s, flush=True); log.append(s)
np.savez(NPZ, **sols)
open(OUT, 'w').write('\n'.join(log) + '\n')
