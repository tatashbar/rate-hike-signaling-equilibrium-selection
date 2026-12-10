# q_M at rho=0.8 (calibration) as the output weight a varies, and the largest a at which q=0.265 < q_M, for s=0.07, 0.2, 1/3.
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'project'))
from r3_qM import qM
from scipy.optimize import brentq
for s in (0.07, 0.2, 1/3):
    row = [(a, round(float(qM(s, 0.99, 0.1, 1.0, 0.8, a)[0]), 4)) for a in (0.25, 0.5, 1, 2, 4, 5, 10)]
    print('s=%.4f q_M by a:' % s, row)
    g = lambda a: qM(s, 0.99, 0.1, 1.0, 0.8, a)[0] - 0.265
    lo, hi = 0.01, 100.0
    if g(lo) * g(hi) < 0: print('  q_M=0.265 at a=%.4f' % brentq(g, lo, hi))
    else: print('  q_M-0.265 has one sign on [0.01,100]:', 'positive' if g(hi) > 0 else 'negative')
print('q_M at a=100 (smallest on the grid, q_M falls in a):', [round(float(qM(s, 0.99, 0.1, 1.0, 0.8, 100.0)[0]), 4) for s in (0.07, 0.2, 1/3)], '> 0.02')
