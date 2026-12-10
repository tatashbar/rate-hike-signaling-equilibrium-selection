"""Near-zero prior cell [pc-h, pc+h] (|p| small, m0 near the kink m = 0). Same widening as cell_tz.py.
The m0 range is cut into sub-boxes on a grid symmetric about 0; the sub-box that contains 0 is done by the edge start
(branches leave the box edges, the box itself is covered by local-bound pseudo-steps), the others as in cell_tz.py."""
import sys, os, time, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mpp
from r13_ia import IA, _up, _dn
import cell_tz as CT
def one(args):
    pc, S, wD, wDe, b0, b1, edge = args
    e = np.linspace(-0.999, 0.999, 401)
    try: (k, (cl, ch)), loc = CT.T.kernel_tz(CT.E, pc, S, wD, wDe, IA(np.array(b0), np.array(b1)), e, edge=edge, ecells=CT.EDGES)
    except ValueError as ex:
        if str(ex) == 'empty Delta': return None          # proof that no xi in the set has its zero in this sub-box
        raise
    st = loc[0]['strips']
    return np.array([float(v.lo) for v in k]), np.array([float(v.hi) for v in k]), cl, ch, (float(st[1]), float(st[-1]))
def runs(pool, pc, S, wD, wDe, M0c, Dmax, bw):
    dbar = float(_up(wDe/_dn(1.0 - Dmax)))
    R = float(_up(max(abs(M0c[0]), abs(M0c[1])) + dbar)); n = int(np.ceil((R - bw/2)/bw))
    edges = np.concatenate([-bw/2 - bw*np.arange(n, 0, -1), [-bw/2, bw/2], bw/2 + bw*np.arange(1, n+1)])
    for mv, sg in ((edges[0], -1), (edges[-1], 1)):
        _, Dl = CT.E.WGs(IA.c(np.array(pc)), CT.E.D1(np.array([mv])), sg)
        if not ((sg < 0 and float(Dl.hi[0]) + wDe < 0) or (sg > 0 and float(Dl.lo[0]) - wDe > 0)): raise SystemExit('m0 range check failed at %.5f' % mv)
    jobs = [(pc, S, wD, wDe, edges[b], edges[b+1], edges[b] < 0 < edges[b+1]) for b in range(len(edges)-1)]
    res = [r for r in pool.map(one, jobs) if r is not None]
    return CT.hull(res) + (len(res),)
if __name__ == '__main__':
    pc = float(sys.argv[1]); h = float(sys.argv[2]); S = int(sys.argv[3]); bw = float(sys.argv[4]) if len(sys.argv) > 4 else 6.5e-3
    CT.setup(); t = time.time()
    for pe in (pc - h, pc, pc + h):
        if CT.E.kind(IA.c(np.array(pe))) != 'tz': raise SystemExit('cell point not tz')
    M0c = (2.33*(pc - h), 2.33*(pc + h))     # centre guess only; coverage is certified by the edge sign check
    wDp = float(_up(CT.BK*CT.RHO/2*CT.OSC)); wDep = float(_up(CT.BK*CT.RHO*CT.SMAX*h))
    Dmax = 0.7695 + CT.wD_U + wDp
    e = np.linspace(-0.999, 0.999, 401)
    with mpp.Pool(int(os.environ.get('NP', '4')), initializer=CT.setup) as pool:
        *U, nbU = runs(pool, pc, S, CT.wD_U + wDp, CT.wDe_U + wDep, M0c, Dmax, bw)
        *N, nbN = runs(pool, pc, S, wDp, wDep, M0c, Dmax, bw)
    out = dict(pc=pc, h=h, S=S, kind='near0', nbU=nbU, nbN=nbN, wDp=wDp, wDep=wDep, **CT.summary(U, N, e, CT.EDGES), secs=time.time()-t)
    print(json.dumps(out)); json.dump(dict(out, U=[np.asarray(v).tolist() for v in U], N=[np.asarray(v).tolist() for v in N]), open('cells/n0_%+.4f_%.4f.json' % (pc, h), 'w'))
