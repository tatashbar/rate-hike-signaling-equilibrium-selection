"""Switch-side end strip for a switch cell (lv_swstrip), combined with the cell's saved e-cell result.
strip_plus = tau_s |dk(e0)| + max_jobs I(U) + max_jobs I(N), tau_s = 1 - e0, e0 = 1 - bw - 1e-4."""
import sys, os, time, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mpp
from r13_ia import IA, _up, _dn
import cell_tz as CT, cell_an as CA, cell_sw as CS
import lv_swstrip as SW, lv_strip as LS
def setup(): CS.setup()
def one(args):
    kind, pc, S, wD, wDe, a, c, X0, b0 = args
    try:
        if kind in ('tz', 'sw'):
            T = CT.T
            paths = CT.E.path_data_tz(IA.c(np.array(pc)), S=S, wD=wD, wDe=wDe, B=IA(np.array(a), np.array(c)), edge=(kind == 'sw'))
            sl = []; ps_ = []
            for pd in paths:
                psr, psb, loc = T.adjoint_tz(pd); ps_.append(psr); sl += T.steps_AR_tz(pd, psr, loc)
            if kind == 'sw':
                I, info = SW.strip_switch_box(paths[0], ps_[0], sl, +1, X0, c, b0); M = SW.Tp_switch(info, c); ms = (-M, M, 0.0, 0.0)
            else: I, info = SW.strip_rows_ibp(paths, sl, +1, X0, psrs=ps_); ms = (0.0, 0.0, 0.0, 0.0)
        else:
            AN = CA.AN
            kd, paths = AN.path_data_an(CA.E, IA.c(np.array(pc)), S, wD, wDe, IA(np.array(a), np.array(c)))
            pd = paths[0]; chr_, chb, loc = AN.chi_adjoint(pd); sl = AN.steps_AR_an(pd, chr_, loc)
            st = LS.strips_an(pd, sl, loc, 2.0 - X0); I = st[+1]; info = dict(an=True)
            ms = (float(_dn(float(loc['a'].lo)*SW.bk)), float(_up(float(loc['a'].hi)*SW.bk)), 0.0, 0.0)
    except ValueError as ex:
        if str(ex) == 'empty Delta': return None
        raise
    return kind, a, c, float(I), {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in info.items()}, ms
if __name__ == '__main__':
    pc = float(sys.argv[1]); h = float(sys.argv[2]); S = int(sys.argv[3]); bw = float(sys.argv[4]) if len(sys.argv) > 4 else 6.5e-3
    setup(); t = time.time()
    wDp = float(_up(CT.BK*CT.RHO/2*CT.OSC)); wDep = float(_up(CT.BK*CT.RHO*CT.SMAX*h))
    Dmax = 0.7695 + CT.wD_U + wDp; b0 = 2.0 - bw; em = 1.0 - bw - 1e-4; X0 = em + 1.0
    e = np.linspace(-0.999, em, 401); edges = np.linspace(e[0], e[-1], 1601)
    out = {}
    with mpp.Pool(int(os.environ.get('NP', '2')), initializer=setup) as pool:
        for tag, wD, wDe in (('U', CT.wD_U + wDp, CT.wDe_U + wDep), ('N', wDp, wDep)):
            jobs, info = CS.jobs_for(pc, S, wD, wDe, bw, Dmax, e, 1, edges)
            res = [r for r in pool.map(one, [(j[0], pc, S, wD, wDe, j[5], j[6], X0, b0) for j in jobs]) if r is not None]
            out[tag] = res
    IU = max(r[3] for r in out['U']); IN = max(r[3] for r in out['N'])
    mU = (min(r[5][0] for r in out['U']), max(r[5][1] for r in out['U'])); mN = (min(r[5][0] for r in out['N']), max(r[5][1] for r in out['N']))
    dTp = max(mU[1] - mN[0], mN[1] - mU[0])
    res = dict(pc=pc, h=h, S=S, tau_s=1.0 - em, I_U=IU, I_N=IN, dTp=dTp, TpU=mU, TpN=mN, jobs=out, secs=time.time() - t)
    fn = 'cells/sw_%+.4f_%.4f.json' % (pc, h)
    if os.path.exists(fn):
        d = json.load(open(fn)); U = d['U']; N = d['N']
        devc = np.maximum(np.array(U[3]) - np.array(N[2]), np.array(N[3]) - np.array(U[2]))
        sp = (1.0 - em)*float(devc[-1]) + IU + IN
        res.update(bound=d['bound'], strip_minus=d['strip_minus'], strip_plus=sp, devc_end=float(devc[-1]), bound_total=d['bound'] + d['strip_minus'] + sp + dTp)
    print(json.dumps({k: v for k, v in res.items() if k != 'jobs'})); json.dump(res, open('cells/swstrip_%+.4f_%.4f.json' % (pc, h), 'w'))
