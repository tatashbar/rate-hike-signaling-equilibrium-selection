"""Is the first zero D(qU,qC) increasing in qC on [qU, qC_bar)?  Run: python3 -I mono.py > mono.out"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from markov import first_zero, qCbar
from mpmath import mpf, mp
mp.dps = 20
viol = 0; pts = 0; worst = None
for qU in (mpf(2)/99, mpf('0.1')):
    for s in (mpf('0.07'), mpf('0.2'), mpf(1)/3, mpf('0.5')):
        for rho in (mpf('0.5'), mpf('0.7'), mpf('0.8'), mpf('0.9')):
            qb = min(qCbar(rho), mpf(1))
            prev = None
            for k in range(0, 41):
                qC = qU + (qb - qU)*mpf(k)/41
                D = first_zero(s, rho, 1, qU, qC, n=1500)
                if D is None: break
                pts += 1
                if prev is not None and D < prev - mpf('1e-12'): viol += 1
                prev = D
            print('qU=%.3f s=%.3f rho=%s: zeros found up to qC=%.4f (qC_bar=%.4f), D=%.4f' % (qU, s, rho, qC, qCbar(rho), prev if prev else -1))
print('monotonicity violations: %d of %d steps' % (viol, pts))
