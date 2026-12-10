"""qx_verify <tag> <i1,i2,...>: independent re-run of stored qx_chain balls (1-based indices in qx_chain_<tag>.json):
recompute the engine band of each ball from scratch (qx_chain.engine on the stored [Dlo, Dhi]) and the ball itself
(qx_chain.ball with the stored half points, base point, glue-in value and QX_GLUEBALL mode), and compare every stored
field.  The certificate of a ball depends only on (Dm, D, Dp, engine band, M); the step-size heuristics of qx_chain
(which changed between runs) only choose these.  Writes qx_verify_<tag>.out.  Run without python -I.
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
from fractions import Fraction as Fr
TAG = sys.argv[1]; IDX = [int(x) for x in sys.argv[2].split(',')]
St = json.load(open(os.path.join(HERE, 'qx_chain_%s.json' % TAG)))
sys.argv = ['qx_chain.py', St['Elo'], St['Ehi'], 'verify_' + TAG, '1/10000', '1', St['M']]
os.environ['QX_OUTDIR'] = os.environ.get('QX_OUTDIR', '/tmp')
import qx_chain as QC
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
t0 = time.time(); allok = True; ENc = {}
for i in IDX:
    b = St['balls'][i - 1]
    QC.GLUEBALL = b.get('gb') is not None or ('gb' in b and os.environ.get('QX_GLUEBALL') == '1')
    k = b['engine']
    if k not in ENc:
        e0 = St['engines'][k]
        ENc[k] = QC.engine(Fr(e0['Dlo']), Fr(e0['Dhi']))
        same_e = ENc[k]['sup'] == e0['sup'] and ENc[k]['A0max'] == e0['A0max'] and ENc[k]['ok'] == e0['ok']
        pr('engine #%d [%s, %s]: recomputed, identical to stored: %s [%.0fs]' % (k, e0['Dlo'], e0['Dhi'], same_e, time.time() - t0))
        allok = allok and same_e
    gin = Fr(St['balls'][i - 2]['rhobar']) if i >= 2 else None
    res = QC.ball(Fr(b['Dm']), Fr(b['D']), Fr(b['Dp']), ENc[k], gin)
    res['engine'] = k
    diff = [key for key in res if key not in ('gb',) and res[key] != b.get(key)]
    gbsame = (res.get('gb') == b.get('gb'))
    same = not diff and gbsame
    allok = allok and same and res['ok']
    pr('ball %d (D = %s): recomputed ok %s, theta %.6f, lhs %.6e <= r %s; identical to stored: %s %s [%.0fs]'
       % (i, b['D'], res['ok'], res['theta'], res['lhs'], res['r'], same, diff if diff else '', time.time() - t0))
pr('[verdict] %s balls %s re-certified and identical: %s' % (TAG, IDX, allok))
open(os.path.join(HERE, 'qx_verify_%s.out' % TAG), 'w').write('\n'.join(LOG) + '\n')
