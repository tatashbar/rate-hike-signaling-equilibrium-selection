"""qx_glue: assemble the certified branch beyond QM.md Theorem C from the qx_chain_*.json balls (QX.md Theorem CX).

Input (read only): qm_chain_114693_125000.json (last ball of QM Theorem C: D_192 = 1149339/1250000), qm_glue.out
(Theorem C verdict), qx_chain_*.json.  Every float read from a json is an outward bound (theta, eta, etabar, s2, q upper
ends rounded up; q lower ends rounded down; qm_chain floats are float(U(.)) of 53-bit-rounded mpf values, i.e. upper
bounds up to one ulp, which we absorb by the factor (1 + 1e-12) on the qm side).  All glue arithmetic is exact
(Fractions).

Walk: ball 1 must have Dm = D_192.  For ball j (half points Dm_j < D_j < Dp_j, radius r_j, M_j):
  * ok flag of qx_chain (theta < 1, theta r + max(h1 Dq + eta, h2 Dq, eta) <= r, S2 <= M, caps) and engine ok;
  * contiguity  Dm_{j+1} = Dp_j;
  * glue into ball j at q(Dm_j) (QX.md Lemma MG; for j = 1 it is QM Lemma G with the step-192 data):
        rho_in + |psi(Dm_j) - psi_j| <= r_j  and  s2_in <= M_j,
    rho_in = etabar_{j-1}/(1 - theta_{j-1}) (rho_in = eta_192/(1 - theta_192) for j = 1), s2_in = S2 bound of ball j-1;
  * containment for the outgoing glue:  rho_out + |psi(Dp_j) - psi_j| <= r_j,  rho_out = etabar_j/(1 - theta_j)
    (Lemma MG), or rho_out = rho'_j, the radius of a certified glue ball at psi(Dp_j) p (Lemma GB), if smaller.
Identification with the certified f = 0.4 (and, if reached, f = 0.6) balls of H1PROPER Theorem 7': every P in the
f-ball has ||P - psihat_f p||_X <= delta_f and ||P''|| <= M_f (l5_b4_x2_0.4.out / hp_cont_0.4.out: delta = 1/250000,
M = 1/500; f = 0.6: ||P - Pihat|| <= 1e-5 plus slopes of Pihat in [0.039383309878, 0.0394043037268], M = 1/200).
For a ball J with Q_J meeting Q_f we check  delta_f + max|slope - psi_J| <= r_J  and  M_f <= M_J; then for every q in
Q_J cap Q_f the H1PROPER fixed point lies in B_J, so it equals Pi^J_q (uniqueness in B_J).
Writes qx_glue.out.
"""
import os, sys, json, glob
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
_a = sys.argv; sys.argv = [sys.argv[0]]
import qm_core as Q
sys.argv = _a
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)

QM_Q = Fr('0.12704374689')
qmv = open(os.path.join(HERE, 'qm_glue.out')).read()
assert 'CERTIFIED connected branch Pi_q, q in [q_M, 0.1477826642]' in qmv
J = json.load(open(os.path.join(HERE, 'qm_chain_114693_125000.json')))
s192 = J['steps'][-1]
assert Fr(s192['D']) == Fr(1149339, 1250000) and s192['ok']
UL = Fr(1) + Fr(1, 10 ** 12)
th192 = Fr(s192['theta']) * UL; eta192 = Fr(s192['eta']) * UL
pr('qx_glue: QM Theorem C (qm_glue.out): branch on [q_M, 0.1477826642]; its last ball (step 192): D = %s, theta <= %.6f, '
   'eta <= %.3e, S2 <= %.6f, r = %s' % (s192['D'], float(th192), float(eta192), s192['s2'], s192['r']))
balls = {}
for f in sorted(glob.glob(os.path.join(HERE, 'qx_chain_*.json'))):
    St = json.load(open(f))
    for k, b in enumerate(St['balls']):
        b = dict(b, file=os.path.basename(f), eng_ok=St['engines'][b['engine']]['ok'])
        balls[Fr(b['Dm'])] = b
pr('  qx balls found: %d in %s' % (len(balls), sorted(set(b['file'] for b in balls.values()))))

Dcur = Fr(1149339, 1250000)
rho_in = eta192 / (1 - th192); s2_in = Fr(s192['s2']) * UL
qprev = s192['q']
chain = []; n = 0; why = 'no ball starts at the current half point'
while Dcur in balls:
    b = balls[Dcur]; n += 1
    psi = Fr(b['psi']); psim = Fr(b['psim']); psip = Fr(b['psip']); rj = Fr(b['r']); Mj = Fr(b['M'])
    assert psim == Q.psi_of_D(Fr(b['Dm'])) and psi == Q.psi_of_D(Fr(b['D'])) and psip == Q.psi_of_D(Fr(b['Dp']))
    assert Fr(b['Dm']) < Fr(b['D']) < Fr(b['Dp'])
    if not (b['ok'] and b['eng_ok']):
        why = 'ball %d (D = %s) not certified' % (n, b['D']); break
    if not (b['qm'][0] <= qprev[1] and qprev[0] <= b['qm'][1]):
        why = 'ball %d: q(Dm) enclosures disagree' % n; break
    g_in = rho_in + abs(psim - psi)
    th = Fr(b['theta']); rho_out = Fr(b['etabar']) / (1 - th)
    gb = b.get('gb')
    if gb is not None and gb['ok'] and Fr(gb['lhs']) <= Fr(gb['r']) and Fr(gb['s2']) <= Mj and Fr(gb['theta']) < 1:
        rho_out = min(rho_out, Fr(gb['r']))          # QX.md Lemma GB (glue ball at psi(Dp) p, radius gb['r'])
    g_out = rho_out + abs(psip - psi)
    if not (g_in <= rj and s2_in <= Mj and g_out <= rj):
        why = 'ball %d: glue fails (in %.4e, out %.4e, r %s, s2_in %.5f, M %s)' % (n, float(g_in), float(g_out), rj, float(s2_in), Mj)
        break
    chain.append(dict(b, g_in=float(g_in), g_out=float(g_out)))
    if n % 10 == 1 or Fr(b['Dp']) not in balls:
        pr('  ball %3d [%s]: D in [%.8f, %.8f, %.8f], Q = [%.10f, %.10f], r = %s, theta <= %.6f, glue in %.3e / out %.3e <= r'
           % (n, b['file'][9:-5], float(Fr(b['Dm'])), float(Fr(b['D'])), float(Fr(b['Dp'])), b['qm'][0], b['qp'][1], rj,
              float(th), float(g_in), float(g_out)))
    rho_in = rho_out; s2_in = Fr(b['s2']); qprev = b['qp']; Dcur = Fr(b['Dp'])
else:
    why = 'no ball starts at D = %s' % Dcur
qhi = chain[-1]['qp'][0] if chain else 0.1477826642
pr('[chain] %d balls glued; stop reason: %s' % (n if chain and why.startswith('no ball') else len(chain), why))
pr('[verdict] CERTIFIED connected branch Pi_q (from Pi_M at q_M), q in [q_M, %.10f]: QM Theorem C on [q_M, 0.1477826642] '
   'plus %d qx balls; length %.6f = %.2f%% of q_bar - q_M = 0.22125 - q_M'
   % (qhi, len(chain), qhi - float(QM_Q), 100 * (qhi - float(QM_Q)) / (0.22125 - float(QM_Q))))

# ---------------------------------------------------------------- per-run summary of the glued balls
pr('[runs] file: balls, D range, q range, max theta, r range, q-width range, max eta, engine bands (TV2mix2 range)')
for fn in sorted(set(b['file'] for b in chain)):
    bs = [b for b in chain if b['file'] == fn]
    St = json.load(open(os.path.join(HERE, fn)))
    ens = sorted(set(b['engine'] for b in bs))
    tv2 = [St['engines'][k]['sup']['mix2']['TV2'] for k in ens]
    w = [b['qp'][1] - b['qm'][0] for b in bs]
    pr('  %s: %d balls, D [%.7f, %.7f], q [%.10f, %.10f], max theta %.6f, r [%s, %s], width [%.2e, %.2e], max eta %.2e, '
       '%d bands (TV2 %.0f-%.0f)' % (fn, len(bs), float(Fr(bs[0]['Dm'])), float(Fr(bs[-1]['Dp'])), bs[0]['qm'][0], bs[-1]['qp'][1],
                                     max(b['theta'] for b in bs), min(Fr(b['r']) for b in bs), max(Fr(b['r']) for b in bs),
                                     min(w), max(w), max(b['eta'] for b in bs), len(ens), min(tv2), max(tv2)))

# ---------------------------------------------------------------- identification with H1PROPER Theorem 7'
FB = {
    '0.4': dict(qN=Fr(72121410, 437827309), dq=Fr(31, 10 ** 7), smin=Fr(29937281, 870009490), smax=Fr(29937281, 870009490),
                delta=Fr(1, 250000), M=Fr(1, 500), src='hp_cont_0.4.out / l5_b4_x2_0.4.out: ||P - psihat p||_X <= 1/250000'),
    '0.6': dict(qN=Fr(35912317, 195636363), dq=Fr(29, 10 ** 7), smin=Fr('0.039383309878'), smax=Fr('0.0394043037268'),
                delta=Fr(1, 100000) + Fr(1, 10 ** 12), M=Fr(1, 200),
                src='hp_cont_0.6.out / f9_x2_0.6.out: ||P - Pihat||_X <= 1e-5, Pihat slopes in [0.039383309878, 0.0394043037268]'),
}
for f, d in FB.items():
    qlo, qhi_f = d['qN'] - d['dq'], d['qN'] + d['dq']
    hits = [b for b in chain if Fr(b['qm'][0]) <= qhi_f and Fr(b['qp'][1]) >= qlo]
    if not hits or Fr(chain[-1]['qp'][0]) < qhi_f:
        pr('[f = %s] Q_f = [%.10f, %.10f] is %s by the chain' % (f, float(qlo), float(qhi_f), 'not covered' if not hits else 'only partly covered'))
        if not hits:
            continue
    allok = True
    for b in hits:
        psi = Fr(b['psi']); need = d['delta'] + max(abs(d['smin'] - psi), abs(d['smax'] - psi))
        okb = need <= Fr(b['r']) and d['M'] <= Fr(b['M'])
        allok = allok and okb
        pr('  f = %s: ball D_J = %.8f (Q_J = [%.10f, %.10f]): delta_f + max|slope - psi_J| = %.4e <= r_J = %s, M_f = %s <= M_J = %s : %s'
           % (f, float(Fr(b['D'])), b['qm'][0], b['qp'][1], float(need), b['r'], d['M'], b['M'], okb))
    pr('[f = %s] IDENTIFIED (%s): on Q_f = [%.10f, %.10f] the H1PROPER fixed points lie on the chain branch: %s'
       % (f, d['src'], float(qlo), float(qhi_f), allok))
open(os.path.join(HERE, 'qx_glue.out'), 'w').write('\n'.join(LOG) + '\n')
