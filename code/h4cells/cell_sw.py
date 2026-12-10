"""Switch-band prior cell [pc-h, pc+h] (m0 near +-2, both stage kinds occur over U).
Every xi has Delta_xi increasing on each side of 0, so on the side s = sign(pc) either Delta_xi has a zero m0 in
[lo0, 2) (through-zero) or d = Delta_xi(2s) <= 0 and the row is anchored there.  Sub-boxes:
  - through-zero boxes covering [lo0, b0] (b0 = 2 - bw), ordinary tz enclosure (cell_tz),
  - one switch box B' = [b0, 2 + delta/(1 - Dmax)] (mirrored for s < 0): tz rows with m0 >= b0 and anchored rows with
    d >= -delta (virtual zero 2 + |d|/(1 - Dbar) inside B'); one branch from b0, lambda(b0) in [1/2, lambda*max],
  - anchored boxes over d in [dlo, -delta] (cell_an), when the d range reaches below -delta (delta = DAN).
The kernel is enclosed for e with X_s <= b0 (|e| <= b0 - 1 on side s); the strip beyond goes to the end-strip lemma."""
import sys, os, time, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mpp
from r13_ia import IA, _up, _dn
import cell_tz as CT, cell_an as CA
DAN = float(os.environ.get('DAN', '0.02'))
def setup():
    CT.setup(); CA.setup()
def one(args):
    kind, pc, S, wD, wDe, b0, b1, e, edges = args
    try:
        if kind == 'tz':
            (k, (cl, ch)), loc = CT.T.kernel_tz(CT.E, pc, S, wD, wDe, IA(np.array(b0), np.array(b1)), e, ecells=edges); st = loc[0]['strips']
        elif kind == 'sw':
            (k, (cl, ch)), loc = CT.T.kernel_tz(CT.E, pc, S, wD, wDe, IA(np.array(b0), np.array(b1)), e, edge=True, ecells=edges); st = loc[0]['strips']
        else:
            (k, (cl, ch)), loc, _ = CA.AN.kernel_an_box(CA.E, IA.c(np.array(pc)), S, wD, wDe, IA(np.array(b0), np.array(b1)), e, edges); st = loc['strips']
    except ValueError as ex:
        if str(ex) == 'empty Delta': return None
        raise
    return np.array([float(v.lo) for v in k]), np.array([float(v.hi) for v in k]), cl, ch, (float(st[1]), float(st[-1]))
def jobs_for(pc, S, wD, wDe, bw, Dmax, e, sg, edges):
    dbar = float(_up(wDe/_dn(1.0 - Dmax)))
    M0, _ = CT.E.m0box(IA.c(np.array(pc))) if CT.E.kind(IA.c(np.array(pc))) == 'tz' else (None, None)
    # d range at the end 2*sg for the whole cell: d = Delta(2 sg) in dN(pc) +- wDe
    G = CA.E.M.interp(CA.E.Pd, CA.E.D1(CA.E.M.R*(IA.c(np.array(pc)) + float(sg)))).v; dN = IA.c(float(sg)) - G*CA.E.M.bk
    dlo = float(_dn(float(dN.lo) - wDe)) if sg > 0 else float(_dn(-float(dN.hi) - wDe))     # d measured inward-negative
    dhi = float(_up(float(dN.hi) + wDe)) if sg > 0 else float(_up(-float(dN.lo) + wDe))
    b0 = 2.0 - bw
    # lowest possible zero: sign check at lo0 (inner edge)
    lo0 = (float(M0.lo) - dbar) if M0 is not None else b0 - dbar
    lo0 = max(min(lo0, b0 - bw), 0.0)
    mv = lo0*sg
    _, Dl = CT.E.WGs(IA.c(np.array(pc)), CT.E.D1(np.array([mv])), sg)
    if not ((sg > 0 and float(Dl.hi[0]) + wDe < 0) or (sg < 0 and float(Dl.lo[0]) - wDe > 0)): raise SystemExit('inner sign check failed at %.5f' % mv)
    # D hull on [lo0, 2) (128 sub-intervals, rigorous WGs enclosure at pc; wD covers U and p): Dm = max D there.
    # vz needs Dmax >= min D on [b0, 2) (the box's Delta enclosure); the zero bound below uses Dm.
    ed_ = np.linspace(lo0, 2.0*(1 - CT.E.EPS/2), 257)
    Dv_, _ = CT.E.WGs(IA.c(np.array(pc)), CT.E.D1(IA(ed_[:-1], ed_[1:])), 1)
    Dm = float(_up(float(np.max(Dv_.hi)) + wD)); Dbl = float(_dn(float(np.min(Dv_.lo[ed_[1:] >= b0])) - wD))
    if Dm >= 1.0 or Dmax < Dbl: raise SystemExit('D check failed: Dm %.6f, Dmax %.6f < Dbox.lo %.6f' % (Dm, Dmax, Dbl))
    jobs = []
    # Delta' = 1 - D >= 1 - Dm on [m0, 2]: a zero m0 has 2 - m0 <= d/(1 - Dm) <= dhi/(1 - Dm)
    if dhi > 0: lo0 = max(lo0, float(_dn(2.0 - dhi/_dn(1.0 - Dm))))
    if dhi > 0 and lo0 < b0:                  # some rows through-zero below b0: boxes [lo0, b0]
        nb = max(1, int(np.ceil((b0 - lo0)/bw))); ed = np.linspace(lo0, b0, nb + 1)
        for b in range(nb):
            a, c = (ed[b], ed[b+1]) if sg > 0 else (-ed[b+1], -ed[b])
            jobs.append(('tz', pc, S, wD, wDe, a, c, e, edges))
    delta = min(max(-dlo, 0.0), DAN)
    vz = float(_up(2.0 + delta/_dn(1.0 - Dmax)))
    jobs.append(('sw', pc, S, wD, wDe, b0, vz, e, edges) if sg > 0 else ('sw', pc, S, wD, wDe, -vz, -b0, e, edges))
    if dlo < -DAN:                            # anchored rows with d < -DAN
        nb = max(1, int(np.ceil((-DAN - dlo)/1.5e-3))); ed = np.linspace(dlo, -DAN, nb + 1)
        for b in range(nb):
            a, c = (ed[b], ed[b+1]) if sg > 0 else (-ed[b+1], -ed[b])
            jobs.append(('an', pc, S, wD, wDe, a, c, e, edges))
    return jobs, dict(dlo=dlo, dhi=dhi, lo0=lo0, vz=vz, Dm=Dm, Dbl=Dbl)
if __name__ == '__main__':
    pc = float(sys.argv[1]); h = float(sys.argv[2]); S = int(sys.argv[3]); bw = float(sys.argv[4]) if len(sys.argv) > 4 else 6.5e-3
    setup(); t = time.time(); sg = 1 if pc > 0 else -1
    wDp = float(_up(CT.BK*CT.RHO/2*CT.OSC)); wDep = float(_up(CT.BK*CT.RHO*CT.SMAX*h))
    Dmax = 0.7695 + CT.wD_U + wDp
    em = 1.0 - bw - 1e-4
    e = np.linspace(-0.999, em, 401) if sg > 0 else np.linspace(-em, 0.999, 401)
    edges = np.linspace(e[0], e[-1], 1601)
    with mpp.Pool(int(os.environ.get('NP', '4')), initializer=setup) as pool:
        out = {}
        for tag, wD, wDe in (('U', CT.wD_U + wDp, CT.wDe_U + wDep), ('N', wDp, wDep)):
            jobs, info = jobs_for(pc, S, wD, wDe, bw, Dmax, e, sg, edges)
            res = [r for r in pool.map(one, jobs) if r is not None]
            out[tag] = (CT.hull(res), len(res), info)
    (U, nbU, iU), (N, nbN, iN) = out['U'], out['N']
    res = dict(pc=pc, h=h, S=S, kind='switch', e_range=[float(e[0]), float(e[-1])], nbU=nbU, nbN=nbN, infoU=iU, infoN=iN,
               **CT.summary(U, N, e, edges), secs=time.time()-t)
    print(json.dumps(res)); json.dump(dict(res, U=[np.asarray(v).tolist() for v in U], N=[np.asarray(v).tolist() for v in N]), open('cells/sw_%+.4f_%.4f.json' % (pc, h), 'w'))
