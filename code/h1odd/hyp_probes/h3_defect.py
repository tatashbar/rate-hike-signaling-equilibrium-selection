"""(H3) C2 of the uninformed part of T(u_N), and (H5) Lip of the defect T(u_N)-u_N, in floating point, AT u_N ONLY
(both are defined at u_N; nothing here is uniform over U and nothing is an enclosure).
u_N = exactly odd 32/40 certified centre (tmap.uN_odd); T = continuous map (cont.py stage solver, rtol 1e-12).
Pieces of Lemma B' (the window crossings rho(p+-1) = node coincide with the 32 nodes at rho = 1/2): the 31 cells of the
32-node grid, the two cells containing the switch points p_s = +-0.86129 split there.
  C2 (uninformed part)  = max over pieces of |second difference| / step^2 of (1-q) Pi_u and of (1-q) X_u,
                          on the grid p = k/496 (16 points per half cell), steps 1, 2, 4 grid units, stencils inside a piece;
                          the central piece [-1/31, 1/31] uses oddness (U(-p) = -U(p), U(0) = 0).
                          Near p_s: one-sided second differences at distance d = 1e-2 ... 1e-6 to look for a blow-up.
  Lip(delta)_c          = max over the 496 sub-intervals of |mean slope of delta_c| (a lower estimate of ess sup |delta_c'|;
                          delta is odd, so delta' is even and p > 0 suffices).
Usage: python3 -I h3_defect.py   -> h3_defect.json, stdout (tee to h3_defect.log)"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mp
import hyplib as H
from hyplib import q
from scipy.optimize import brentq
if __name__ == '__main__':
    t0 = time.time(); y, P, X = H.uN(); M = 496; h = 1.0/M
    ks = np.arange(1, M+1); ps = ks*h
    with mp.Pool(4) as pool:
        Pu, Xu, kinds = H.stage_many(pool, ps, y, P)
        # switch point: kind changes from 't' to 'h'
        i = kinds.index('h'); a, b = ps[i-1], ps[i]
        def d2(p): return 1-H.bk*np.interp(H.rho*(p+1), y, P)   # = Stage.d2
        ps_sw = brentq(d2, a, b, xtol=1e-15)
        ds = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]
        near = []
        for side in (-1, 1):
            for d in ds:
                near += [ps_sw+side*d, ps_sw+side*2*d, ps_sw+side*3*d]
        nP, nX, nk = H.stage_many(pool, near, y, P)
        negchk = H.stage_many(pool, -ps[::31], y, P)
    print('switch point p_s = %.10f (paper 0.8612923042); kinds on grid: %s' % (ps_sw, kinds), flush=True)
    odd_dev = float(max(np.abs(negchk[0]+Pu[::31]).max(), np.abs(negchk[1]+Xu[::31]).max()))
    UP = np.r_[-Pu[::-1], 0.0, Pu]*(1-q); UX = np.r_[-Xu[::-1], 0.0, Xu]*(1-q); kk = np.r_[-ks[::-1], 0, ks]   # p = kk*h
    # piece id: nodes at k = 16(2j+1); switch at k_s
    ksw = ps_sw/h
    res = {}
    for name, U in (('Pi', UP), ('X', UX)):
        best = []
        for m in (1, 2, 4):
            mx = 0.0; arg = None; perpiece = {}
            for c in range(m, len(kk)-m):
                k = kk[c]
                lo, hi = kk[c-m], kk[c+m]
                # inside one closed piece: no node strictly between lo and hi, and p_s not strictly between
                nb = any(lo < 16*(2*j+1) < hi for j in range(-16, 16))
                sw = (lo < ksw < hi) or (lo < -ksw < hi)
                if nb or sw: continue
                v = abs(U[c+m]-2*U[c]+U[c-m])/(m*h)**2
                if k > 0: perpiece[int(np.floor((k+16)/32))] = max(perpiece.get(int(np.floor((k+16)/32)), 0), v)
                if v > mx: mx = v; arg = float(k*h)
            best.append(dict(step=m*h, C2=mx, at_p=arg, per_cell_pos=perpiece))
        res[name] = best
        print('%s: C2 (uninformed, with 1-q) by step: %s' % (name, ', '.join('h=%.4f: %.3e at p=%+.4f' % (b['step'], b['C2'], b['at_p']) for b in best)), flush=True)
    # near the switch point
    nearres = []
    for name, V in (('Pi', nP), ('X', nX)):
        V = (1-q)*V
        for si, side in enumerate((-1, 1)):
            for j, d in enumerate(ds):
                base = (si*len(ds)+j)*3
                v0 = V[base]; v1 = V[base+1]; v2 = V[base+2]
                # points p_s+side*d, +2d, +3d: second difference about the middle one
                nearres.append(dict(comp=name, side=side, d=d, second_diff=float(abs(v2-2*v1+v0)/d**2), kinds=nk[base:base+3]))
    for r in nearres: print('near p_s: %s side %+d d=%.0e |D2|/d^2 = %.3e kinds %s' % (r['comp'], r['side'], r['d'], r['second_diff'], r['kinds']), flush=True)
    # defect and its slopes
    cert = np.array([H.certain(p, y, P, y, X) for p in ps])
    TP = q*cert[:, 0]+(1-q)*Pu; TX = q*cert[:, 1]+(1-q)*Xu
    dP = TP-np.interp(ps, y, P); dX = TX-np.interp(ps, y, X)
    dP0 = np.r_[0.0, dP]; dX0 = np.r_[0.0, dX]; p0 = np.r_[0.0, ps]
    sP = np.diff(dP0)/h; sX = np.diff(dX0)/h
    iP = int(np.abs(sP).argmax()); iX = int(np.abs(sX).argmax())
    # certain-part C2 and total-delta C2 (sanity: certified bounds 5.85e-6 (Pi), 3.06e-5 (X) for the certain part)
    def c2_inside(F):
        F = np.r_[-F[::-1], 0.0, F]; mx = 0.0
        for c in range(1, len(kk)-1):
            lo, hi = kk[c-1], kk[c+1]
            if any(lo < 16*(2*j+1) < hi for j in range(-16, 16)) or (lo < ksw < hi) or (lo < -ksw < hi): continue
            mx = max(mx, abs(F[c+1]-2*F[c]+F[c-1])/h**2)
        return mx
    out = dict(u='u_N (exactly odd 32/40 centre)', grid_step=h, n_points_pos=M, switch_point=ps_sw, odd_check_maxdev=odd_dev,
               H3_C2_uninformed=res, H3_C2_uninformed_max=dict(Pi=max(b['C2'] for b in res['Pi'][:2]), X=max(b['C2'] for b in res['X'][:2])),
               H3_C2_uninformed_without_1mq=dict(Pi=max(b['C2'] for b in res['Pi'][:2])/(1-q), X=max(b['C2'] for b in res['X'][:2])/(1-q)),
               near_switch=nearres,
               C2_certain_part=dict(Pi=q*c2_inside(cert[:, 0]), X=q*c2_inside(cert[:, 1])), C2_total_delta=dict(Pi=c2_inside(dP), X=c2_inside(dX)),
               defect_max_on_grid=dict(Pi=float(abs(dP).max()), X=float(abs(dX).max())),
               H5_Lip_defect=dict(Pi=float(abs(sP).max()), at_Pi=[float(p0[iP]), float(p0[iP+1])], X=float(abs(sX).max()), at_X=[float(p0[iX]), float(p0[iX+1])]),
               thresholds=dict(H3_C2=1e-3, Lip_defect_Pi=1e-4, Lip_defect_X=1e-3), paper_float=dict(H3_C2=1.2e-4, H3_C2_Pi_diffquot=1.4e-4, Lip_defect_Pi=2.2e-5),
               secs=time.time()-t0)
    print(json.dumps({k: v for k, v in out.items() if k not in ('H3_C2_uninformed', 'near_switch')}, indent=1), flush=True)
    json.dump(dict(out, p=ps.tolist(), slope_delta_Pi=sP.tolist(), slope_delta_X=sX.tolist()), open(os.path.join(H.HERE, 'h3_defect.json'), 'w'), indent=0)
