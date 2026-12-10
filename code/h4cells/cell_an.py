"""One prior cell [pc-h, pc+h] for an anchored row: rigorous sup over p in the cell and xi in U of int |k_{xi,p} - k_{N,p}|
on e in [-0.999, 0.999] (sampled e).  Sub-boxes over d = Delta(m_a): d in Delta_N(m_a; pc) +- (wDe + 0.537 h)."""
import sys, os, time, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mpp
from fractions import Fraction as Fr
from r13_ia import IA, _up, _dn
OSC = 2.5037604e-05*1.0001; SMAX = 0.10853843222875667*1.000001; BK = 9.9; RHO = 0.5
wD_U = 3.08e-3 + 1e-12; wDe_U = 5.94e-3 + 1e-12
EDGES = np.linspace(-0.999, 0.999, 1601)
def setup():
    global E, AN
    from r13_disc import Disc
    from r13_solve import qof
    import lv_enc as L, lv_anchor as AN_
    AN = AN_
    M = Disc(rho=Fr('0.5'), q=qof(0.5, 0.1), Np=32, K=40, Na=81); x = np.load('r13_x_32_40.npy'); E = L.EncR(M, x)
def one(args):
    pc, S, wD, wDe, b0, b1 = args
    e = np.linspace(-0.999, 0.999, 401)
    try: (k, (cl, ch)), loc, kd = AN.kernel_an_box(E, IA.c(np.array(pc)), S, wD, wDe, IA(np.array(b0), np.array(b1)), e, EDGES)
    except ValueError as ex:
        if str(ex) == 'empty Delta': return None
        raise
    st = loc['strips']
    # end point masses Tp = bk A(2), Tm = -bk A(-2): A(m_a) = loc['a'] at the anchor, A = 0 at the psi = 0 far end
    a = loc['a']; al, ah = float(_dn(float(a.lo)*AN.bk)), float(_up(float(a.hi)*AN.bk))
    ms = (al, ah, 0.0, 0.0) if loc['m_a'] > 0 else (0.0, 0.0, -ah, -al)
    return np.array([float(v.lo) for v in k]), np.array([float(v.hi) for v in k]), cl, ch, (float(st[1]), float(st[-1])), ms
def hull_runs(pool, pc, S, wD, wDe, dN, bw):
    lo0 = float(_dn(float(dN.lo) - wDe)); hi0 = float(_up(float(dN.hi) + wDe)); nb = max(1, int(np.ceil((hi0-lo0)/bw)))
    if lo0 <= 0 <= hi0: raise SystemExit('anchor Delta range contains 0')
    edges = np.linspace(lo0, hi0, nb+1)
    import cell_tz as CT
    res = pool.map(one, [(pc, S, wD, wDe, edges[b], edges[b+1]) for b in range(nb)])
    return CT.hull(res) + (nb,)
if __name__ == '__main__':
    pc = float(sys.argv[1]); h = float(sys.argv[2]); S = int(sys.argv[3]); bw = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5e-3
    setup(); t = time.time()
    kd = E.kind(IA.c(np.array(pc)))
    for pe in (pc - h, pc + h):
        if E.kind(IA.c(np.array(pe))) != kd: raise SystemExit('cell crosses the switch')
    m_a = 2.0 if kd == 'hi' else -2.0
    G = E.M.interp(E.Pd, E.D1(E.M.R*(IA.c(np.array(pc)) + (1.0 if m_a > 0 else -1.0)))).v; dN = IA.c(m_a/2) - G*E.M.bk
    wDp = float(_up(BK*RHO/2*OSC)); wDep = float(_up(BK*RHO*SMAX*h))
    e = np.linspace(-0.999, 0.999, 401)
    with mpp.Pool(int(os.environ.get('NP', '4')), initializer=setup) as pool:
        *U, nbU = hull_runs(pool, pc, S, wD_U + wDp, wDe_U + wDep, dN, bw)
        *N, nbN = hull_runs(pool, pc, S, wDp, wDep, dN, bw)
    import cell_tz as CT
    out = dict(pc=pc, h=h, S=S, kind=kd, dN=[float(dN.lo), float(dN.hi)], nbU=nbU, nbN=nbN, **CT.summary(U, N, e, EDGES), secs=time.time()-t)
    print(json.dumps(out)); json.dump(dict(out, U=[np.asarray(v).tolist() for v in U], N=[np.asarray(v).tolist() for v in N]), open('cells/an_%+.4f_%.4f.json' % (pc, h), 'w'))
