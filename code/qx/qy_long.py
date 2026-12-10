"""qy_long = qy_chain with a driver for a long run: several engine bands, start from the 14 balls of out/qy_a.json,
stop file out/STOP_<TAG>. The tests (ball_shift, glue_ok, rho_of) are those of qy_chain, unchanged.
Usage: python -I qy_long.py TAG TMAX_SECONDS

qy_chain: continuation of the certified branch of QX.md beyond q = 0.1693195321 with
SHIFTED linear base points (the two lemmas before the proposition on the connected branch in the companion: DEF'' = lem:DEFshift, DG = lem:DG).

Ball j: B_j = {||P - psi(D_j) p||_X <= r_j, ||P''|| <= M}, on the q-interval Q_j = [q(Dm_j), q(Dp_j)] with
D_j <= Dm_j < Dp_j, i.e. the base point's own parameter q_j = q(D_j) lies BELOW Q_j.  With h_a = q(Dm_j) - q_j >= 0,
h_2 = q(Dp_j) - q_j and dps = psi_c - psi_u (at D_j), Lemma DEF'' gives on Q_j
    ||S_q(psi_j p) - psi_j p||_X <= max(h_2 dps, eta_j - h_a dps).
All rows (theta, S2, caps) are those of qx_chain.ball, whose source is patched in three places only:
the defect bound, the removal of the glue tests of qx_chain, and the removal of the half-point defect computation.
Glue (Lemma DG): the fixed point of ball j-1 at q(Dm_j) lies within rho_{j-1} = etaQ_{j-1}/(1 - theta_{j-1}) of
psi_{j-1} p; if rho_{j-1} + |psi_{j-1} - psi_j| <= r_j it lies in B_j.  For the first ball rho_0 and the centre are those
of the last ball of qx_chain (its stored rhobar around psi(Dp)).
Usage (from this folder): python -I qy_chain.py TAG TMAX_SECONDS [DHI_BAND]
State: out/qy_TAG.json (rewritten after every ball), log out/qy_TAG.log.  Resumable.
"""
import os, sys, json, time, math, inspect, textwrap
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
from fractions import Fraction as Fr
TAG = sys.argv[1]; TMAX = float(sys.argv[2]); DHI_BAND = Fr(95, 100); BW = Fr(32, 100000)
OUTD = os.path.join(HERE, 'out'); os.makedirs(OUTD, exist_ok=True)
OLD = json.load(open(os.path.join(HERE, 'qx_chain_s6g.json')))
LAST = OLD['balls'][-1]
assert LAST['ok'] and OLD['M'] == '1/100'
sys.argv = ['qx_chain.py', LAST['Dp'], str(DHI_BAND), 'qyimport_' + TAG, '1/10000', '1', OLD['M']]
os.environ['QX_OUTDIR'] = OUTD
import qx_chain as QC
import mpmath as mp
Q = QC.Q
QC.GLUEBALL = False

src = textwrap.dedent(inspect.getsource(QC.ball))
PATCH = [
 ("def ball(", "def ball_shift("),
 ("RmTp = qx_core.rmt_only(Dp, float(bp['d0max']))", "RmTp = 0.0"),
 ("h1 = iv.mpf(U(bj['q'] - bm['q'])); h2 = iv.mpf(U(bp['q'] - bj['q']))",
  "dps = bj['psic'] - bj['psiu']; ha = iv.mpf(L(bm['q'] - bj['q'])); h1 = -ha; h2 = iv.mpf(U(bp['q'] - bj['q']))"),
 ("assert L(h1) > 0 and L(h2) > 0", "assert L(ha) >= 0 and L(h2) > 0 and L(dps) > 0"),
 ("eta_Q = imax(h1 * Dq + eta_j, h2 * Dq, eta_j)", "eta_Q = imax(h2 * dps, eta_j - ha * dps)"),
 ("\n              and g_out <= L(rj) and g_in <= L(rj))", ")"),
 ("hmax = (2 * (1 - th) * rj - eta_j) / Dq ", "hmax = (2 * (1 - th) * rj) / Dq "),
]
for a_, b_ in PATCH:
    assert src.count(a_) == 1, a_
    src = src.replace(a_, b_)
ns = QC.__dict__; exec(src, ns); ball_shift = ns['ball_shift']

LOGF = open(os.path.join(OUTD, 'qy_%s.log' % TAG), 'a')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOGF.write(s + '\n'); LOGF.flush()

SF = os.path.join(OUTD, 'qy_%s.json' % TAG)
t0 = time.time()
if os.path.exists(SF):
    st = json.load(open(SF)); pr('[resume] %d balls' % len(st['balls']))
else:
    A0 = json.load(open(os.path.join(OUTD, 'qy_a.json')))
    for b_ in A0['balls']: b_['engine_index'] = 0
    st = dict(start=LAST['Dp'], M=OLD['M'], engines=[A0['engine']], balls=A0['balls'])
    pr('[start] from out/qy_a.json: %d balls, 1 engine band' % len(st['balls']))
def save():
    json.dump(st, open(SF + '.tmp', 'w'), indent=0); os.replace(SF + '.tmp', SF)

DEN = 10 ** 9
D0 = Fr(LAST['Dp'])
MARG = Q.BFR * QC.RFR
def ensure_engine(Dm):
    """last engine band if it still has room for one ball above Dm, else a new band [Dm - 1e-4, Dm + BW] (+- margin)."""
    EN = st['engines'][-1]
    if EN['band'][1] >= float(Dm + Fr(6, 100000) + MARG) * (1 + 1e-12):
        return EN, len(st['engines']) - 1
    Elo = Dm - Fr(1, 10000) - MARG; Ehi = Dm + BW + MARG; tb = time.time()
    pr('engine band [%.7f, %.7f] ...' % (float(Elo), float(Ehi)))
    EN = QC.engine(Elo, Ehi)
    pr('engine %d: ok %s, TV2 mix2 %.1f, A0max %.6f [%.0fs]' % (len(st['engines']), EN['ok'], EN['sup']['mix2']['TV2'], EN['A0max'], time.time() - tb))
    assert EN['ok']
    st['engines'].append(EN); save()
    return EN, len(st['engines']) - 1

def glue_ok(rho_prev, psi_prev, psi_new, r_new):
    """rho_prev (float, an upper bound) + |psi_prev - psi_new| <= r_new, in exact rational arithmetic."""
    return Fr(rho_prev) + abs(psi_prev - psi_new) <= r_new

def rho_of(b):
    """upper bound of etaQ/(1 - theta) as an exact Fraction from the outward-rounded floats of a ball."""
    return Fr(b['etaQ']) / (1 - Fr(b['theta']))

balls = st['balls']
# running estimates (heuristics only; every certificate is recomputed by ball_shift and the exact glue test)
th_e = balls[-1]['theta'] if balls else LAST['theta']; r_e = float(Fr(balls[-1]['r'] if balls else LAST['r']))
eta_e = balls[-1]['eta'] if balls else LAST['eta']; dps_e = 0.1087; slope = (LAST['qp'][0] - LAST['qm'][0]) / float(Fr(LAST['Dp']) - Fr(LAST['Dm']))
shr = 1.0
STOPF = os.path.join(OUTD, 'STOP_%s' % TAG)
while time.time() - t0 < TMAX:
    if os.path.exists(STOPF):
        pr('[stop] stop file found'); break
    Dm = Fr(balls[-1]['Dp']) if balls else D0
    EN, eni = ensure_engine(Dm)
    if balls:
        rho_prev = rho_of(balls[-1]); psi_prev = Q.psi_of_D(Fr(balls[-1]['D']))
    else:
        rho_prev = Fr(LAST['rhobar']); psi_prev = Q.psi_of_D(D0)
    done = False
    for attempt in range(6):
        w = shr * (0.97 * r_e * (1 - th_e) - eta_e / 2) / (dps_e + 0.555 * (1 - th_e) / slope)
        if w <= 0:
            pr('[stop] no positive width: eta/2 = %.3e against 0.97 r (1 - theta) = %.3e' % (eta_e / 2, 0.97 * r_e * (1 - th_e))); break
        ha = max(0.0, eta_e / (2 * dps_e) - w)
        D = Fr(math.floor((float(Dm) - ha / slope) * DEN), DEN); D = min(D, Dm)
        Dp = Fr(math.floor((float(Dm) + 2 * w / slope) * DEN), DEN)
        top = Fr(math.floor((EN['band'][1] - float(MARG)) * (1 - 1e-12) * DEN), DEN)
        Dp = min(Dp, top)
        if Dp <= Dm:
            pr('[stop] zero step at Dm = %.9f' % float(Dm)); break
        tb = time.time()
        res = ball_shift(Dm, D, Dp, EN, None)
        g = glue_ok(rho_prev, psi_prev, Q.psi_of_D(D), Fr(res['r']))
        res['glue_in_exact'] = bool(g); res['rho_prev'] = float(rho_prev); res['engine_index'] = eni
        pr('ball %d try %d: D %.9f Q-range D [%.9f, %.9f] q [%.10f, %.10f] r %s theta %.6f eta %.3e etaQ %.3e lhs %.4e ok %s glue %s [%.0fs]'
           % (len(balls) + 1, attempt, float(D), float(Dm), float(Dp), res['qm'][0], res['qp'][1], res['r'], res['theta'], res['eta'], res['etaQ'], res['lhs'], res['ok'], g, time.time() - tb))
        th_e = res['theta']; r_e = float(Fr(res['r'])); eta_e = res['eta']; dps_e = max(1e-3, res['Dq'] - 0.0)
        if res['ok'] and g:
            balls.append(res); save(); done = True; shr = min(1.0, shr * 1.15); break
        shr *= 0.6
    if not done:
        pr('[stop] ball %d not certified' % (len(balls) + 1)); break
if balls:
    pr('[state] %d balls certified and glued; branch reaches D = %s, q >= %.10f; largest theta %.6f; largest lhs/r %.6f' % (len(balls), balls[-1]['Dp'], balls[-1]['qp'][0], max(b['theta'] for b in balls), max(b['lhs'] / float(Fr(b['r'])) for b in balls)))
