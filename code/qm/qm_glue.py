"""qm_glue: assemble the certified branch from qm_boot.json and qm_chain_*.json (QM.md section 5, Theorem C).

Step j >= 1 certifies (qm_chain): S_q has exactly one fixed point Pi^j_q in B_j = {||P - Pi_j||_X <= r, ||P''|| <= M}
for q in Q_j = [q_{j-1}, q_j], with ||Pi^j_q - Pi_j||_X <= eta_j(q)/(1 - theta_j).  Gluing at q_{j-1} (Lemma G):
if rho_{j-1} + |psi_j - psi_{j-1}| <= r, rho_{j-1} = eta_{j-1}/(1 - theta_{j-1}) (rho_0 = 0: Pi_M is the exact fixed
point at q_M), then Pi^{j-1}_{q_{j-1}} lies in B_j (same M), so by uniqueness in B_j it equals Pi^j_{q_{j-1}}.
Hence q -> Pi_q (= Pi^j_q on Q_j) is one continuous (piecewise Lipschitz) branch on the union, starting at Pi_M.
Exact Fractions for psi_j; floats read from the json are upper bounds (theta, eta) or outward q endpoints.
Writes qm_glue.out.
"""
import os, sys, json, glob
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
boot = [x for x in json.load(open(os.path.join(HERE, 'qm_boot.json'))) if x['ok']]
w = max(boot, key=lambda x: Fr(x['eps']))
pr('qm_glue: base interval (qm_boot) [q_M, q_M + %s] = [0.1270437469, %.10f] (r = %s, M = %s)' % (w['eps'], w['qhi'], w['r'], w['M']))
steps = {}
for f in sorted(glob.glob(os.path.join(HERE, 'qm_chain_*.json'))):
    J = json.load(open(f))
    for s in J['steps']:
        steps[Fr(s['Dprev'])] = dict(s, file=os.path.basename(f))
pr('  chain steps found: %d (files %s)' % (len(steps), sorted(set(s['file'] for s in steps.values()))))
prev = dict(D=Fr(9, 10), psi=Fr(5, 198), rho=Fr(0), s2=Fr(0), q=None)   # Pi_M: exact fixed point at q_M, Pi_M'' = 0
last = None; n = 0
while prev['D'] in steps:
    s = steps[prev['D']]; n += 1
    psi = Fr(s['psi']); rj = Fr(s['r']); Mj = Fr(s['M'])
    if not (s['ok'] and s.get('engine_ok', True)):
        pr('  step %d (D = %s) NOT certified (%s): chain stops' % (n, s['D'], s['file'])); break
    if last is not None and not (s['qprev'][0] <= last['q'][0] and s['qprev'][1] >= last['q'][1]):
        pr('  step %d: Q_j does not start at q_{j-1}: chain stops' % n); break
    glue = prev['rho'] + abs(psi - prev['psi'])
    if not (glue <= rj and prev['s2'] <= Mj):
        pr('  step %d: glue %s > r_j = %s or ||Pi''|| bound %s > M: chain stops' % (n, float(glue), rj, float(prev['s2']))); break
    th = Fr(s['theta']); eta = Fr(s['eta'])
    prev = dict(D=Fr(s['D']), psi=psi, rho=eta / (1 - th), s2=Fr(s['s2'])); last = s
    if n % 12 == 1 or Fr(s['D']) not in steps:
        pr('  step %3d: D_j = %s, Q = [%.10f, %.10f], r_j = %s, theta <= %.6f, glue rho_{j-1} + |dpsi| = %.4e <= r_j' %
           (n, s['D'], s['qprev'][0], s['q'][1], rj, s['theta'], float(glue)))
if last is None:
    pr('[verdict] no chain step certified; certified range [q_M, %.10f]' % w['qhi'])
else:
    qhi = max(last['q'][0], w['qhi'])
    pr('[verdict] CERTIFIED connected branch Pi_q, q in [q_M, %.10f] (%d steps, length %.6f = %.2f%% of q_bar - q_M = 0.0942 = 0.22125 - q_M)'
       % (qhi, n, qhi - 0.12704374689, 100 * (qhi - 0.12704374689) / (0.22125 - 0.12704374689)))
open(os.path.join(HERE, 'qm_glue.out'), 'w').write('\n'.join(LOG) + '\n')
