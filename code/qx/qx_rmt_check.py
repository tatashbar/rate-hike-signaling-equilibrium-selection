"""qx_rmt_check: check that qx_core.rmt_only(D, d0max) equals the RmT column of qm_b2.b2_data (max over the cells
meeting [0, d0max], cells default_edges(d0max, 40)) bitwise, at test values of D.  Writes qx_rmt_check.out."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
from fractions import Fraction as Fr
import qm_b2, qx_core, qm_core as Q
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
ok = True
for D in [Fr(1149339, 1250000), Fr(117, 125), Fr(47, 50)]:
    d0m = float(Fr(4, 5) * Q.k_of_D(D) - 1)
    A = qm_b2.rows_upto(qm_b2.b2_data(D, qm_b2.default_edges(d0m, 40), 2e-3, lambda *x: None), d0m)['RmT']
    B = qx_core.rmt_only(D, d0m)
    ok = ok and (A == B)
    pr('D = %s, d0max = %.6f: qm_b2 RmT = %.17g, rmt_only = %.17g, identical: %s' % (D, d0m, A, B, A == B))
pr('[verdict] rmt_only == qm_b2 RmT bitwise: %s' % ok)
open(os.path.join(HERE, 'qx_rmt_check.out'), 'w').write('\n'.join(LOG) + '\n')
