"""One prior cell [pc-h, pc+h] for a through-zero row: rigorous sup over p in the cell and xi in U of int |k_{xi,p} - k_{N,p}| de
on e in [-0.999, 0.999] (enclosed cell by cell in e; the end strips are added from lv_strip).
Cell widening (Pi_N piecewise linear, slopes in [0.1085133, 0.1085385]):
  |D_N(m;p) - D_N(m;pc)| <= (bk rho/2) osc(Pi_N') = 6.2e-5,   |Delta_N(m;p) - Delta_N(m;pc)| <= bk rho max Pi_N' |p - pc|."""
import sys, os, time, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mpp
from fractions import Fraction as Fr
from r13_ia import IA, _up, _dn
OSC = 2.5037604e-05*1.0001; SMAX = 0.10853843222875667*1.000001; BK = 9.9; RHO = 0.5
wD_U = 3.08e-3 + 1e-12; wDe_U = 5.94e-3 + 1e-12      # + 1e-12: covers the mirror image of U (u_N is odd to 3e-16)
EDGES = np.linspace(-0.999, 0.999, 1601)
def setup():
    global E, T
    from r13_disc import Disc
    from r13_solve import qof
    import lv_tz as T_
    T = T_
    M = Disc(rho=Fr('0.5'), q=qof(0.5, 0.1), Np=32, K=40, Na=81); x = np.load('r13_x_32_40.npy'); E = T.EncTZ(M, x)
def one(args):
    pc, S, wD, wDe, b0, b1 = args
    e = np.linspace(-0.999, 0.999, 401)
    (k, (cl, ch)), loc = T.kernel_tz(E, pc, S, wD, wDe, IA(np.array(b0), np.array(b1)), e, ecells=EDGES)
    st = loc[0]['strips']
    return np.array([float(v.lo) for v in k]), np.array([float(v.hi) for v in k]), cl, ch, (float(st[1]), float(st[-1]))
def hull_runs(pool, pc, S, wD, wDe, M0, Dmax, bw):
    dbar = float(_up(wDe/_dn(1.0 - Dmax)))
    lo0 = float(_dn(float(M0.lo) - dbar)); hi0 = float(_up(float(M0.hi) + dbar)); nb = max(1, int(np.ceil((hi0-lo0)/bw)))
    edges = np.linspace(lo0, hi0, nb+1)
    for mv, sg in ((lo0, -1), (hi0, 1)):       # every xi in U, p in the cell has its zero inside [lo0, hi0]
        sdm = 1 if mv > 0 else -1
        _, Dl = E.WGs(IA.c(np.array(pc)), E.D1(np.array([mv])), sdm)
        if not ((sg < 0 and float(Dl.hi[0]) + wDe < 0) or (sg > 0 and float(Dl.lo[0]) - wDe > 0)): raise SystemExit('m0 range check failed at %.5f' % mv)
    res = pool.map(one, [(pc, S, wD, wDe, edges[b], edges[b+1]) for b in range(nb)])
    return hull(res) + (nb,)
def hull(res):
    res = [r for r in res if r is not None]
    out = tuple((np.min if i % 2 == 0 else np.max)([r[i] for r in res], axis=0) for i in range(4)) + \
           ((max(r[4][0] for r in res), max(r[4][1] for r in res)),)
    if all(len(r) > 5 for r in res):           # end masses (Tp_lo, Tp_hi, Tm_lo, Tm_hi)
        out = out + ((min(r[5][0] for r in res), max(r[5][1] for r in res), min(r[5][2] for r in res), max(r[5][3] for r in res)),)
    return out
def summary(U, N, e, edges):
    uL, uH, ucL, ucH, uS = U[:5]; nL, nH, ncL, ncH, nS = N[:5]
    mass = {}
    if len(U) > 5 and len(N) > 5:              # |dTp| + |dTm| over the cell
        a, b = U[5], N[5]
        mass = dict(dTp=max(a[1] - b[0], b[1] - a[0]), dTm=max(a[3] - b[2], b[3] - a[2]))
    dev = np.maximum(uH - nL, nH - uL); devc = np.maximum(ucH - ncL, ncH - ucL)
    tau = 1.0 - 0.999
    sp = tau*float(devc[-1]) + uS[0] + nS[0] if edges[-1] >= 0.999 - 1e-12 else float('inf')
    sm = tau*float(devc[0]) + uS[1] + nS[1] if edges[0] <= -0.999 + 1e-12 else float('inf')
    b = float(np.sum(devc*np.diff(edges)))
    return dict(bound_total=b + sp + sm + sum(mass.values()), **mass, bound=b, strip_plus=sp, strip_minus=sm, bound_sampled=float(np.trapezoid(dev, e)), devmax=float(devc.max()),
                U_width=float(np.sum((ucH-ucL)*np.diff(edges))), N_width=float(np.sum((ncH-ncL)*np.diff(edges))))
if __name__ == '__main__':
    pc = float(sys.argv[1]); h = float(sys.argv[2]); S = int(sys.argv[3]); bw = float(sys.argv[4]) if len(sys.argv) > 4 else 6.5e-3
    setup(); t = time.time()
    M0, sd = E.m0box(IA.c(np.array(pc)))
    for pe in (pc - h, pc + h):
        if E.kind(IA.c(np.array(pe))) != 'tz': raise SystemExit('cell end not tz')
    wDp = float(_up(BK*RHO/2*OSC)); wDep = float(_up(BK*RHO*SMAX*h))
    Dmax = 0.7695 + wD_U + wDp
    e = np.linspace(-0.999, 0.999, 401)
    with mpp.Pool(int(os.environ.get('NP', '4')), initializer=setup) as pool:
        *U, nbU = hull_runs(pool, pc, S, wD_U + wDp, wDe_U + wDep, M0, Dmax, bw)
        *N, nbN = hull_runs(pool, pc, S, wDp, wDep, M0, Dmax, bw)
    out = dict(pc=pc, h=h, S=S, kind='tz', nbU=nbU, nbN=nbN, wDp=wDp, wDep=wDep, **summary(U, N, e, EDGES), secs=time.time()-t)
    print(json.dumps(out)); json.dump(dict(out, U=[np.asarray(v).tolist() for v in U], N=[np.asarray(v).tolist() for v in N]), open('cells/tz_%+.4f_%.4f.json' % (pc, h), 'w'), default=float)
