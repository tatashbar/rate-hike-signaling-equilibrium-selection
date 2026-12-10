"""qx_b2_check: bitwise check that qx_b2.b2_data equals qm_b2.b2_data (same rows, same B*) at test values of D.
Writes qx_b2_check.out.  Run without python -I."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
from fractions import Fraction as Fr
import qm_b2, qx_b2
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
ok = True
for D, top in [(Fr(1149339, 1250000), 0.50), (Fr(117, 125), 1.14)]:
    e = qm_b2.default_edges(top, 40)
    t = time.time(); A = qm_b2.b2_data(D, e, 2e-3, lambda *x: None); ta = time.time() - t
    t = time.time(); B = qx_b2.b2_data(D, e, 2e-3, lambda *x: None); tb = time.time() - t
    same = A['rows'] == B['rows'] and A['Bstar'] == B['Bstar']
    ok = ok and same
    pr('D = %s, d0top = %g: rows and B* bitwise identical: %s ; qm_b2 %.1fs, qx_b2 %.1fs' % (D, top, same, ta, tb))
pr('[verdict] qx_b2 == qm_b2 bitwise: %s' % ok)
open(os.path.join(HERE, 'qx_b2_check.out'), 'w').write('\n'.join(LOG) + '\n')
