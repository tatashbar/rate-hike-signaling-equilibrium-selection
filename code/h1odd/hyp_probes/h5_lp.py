"""(H5) B-term slopes and (H6) term b, LINEARIZED, worst case over U by linear programming (float, not an enclosure).
B = (I - B_N)^{-1} P J_0 with J_0 = DT(u_N) from the adjoint kernels of cont.py (kernels at the 64 nodes of V_N and at the
n input nodes; kern.py), B_N = P J_0|_{V_N}. For u = u_N + v in U the linearization of B(T(u) - u) is
      z(v) = B delta + B (J_0 - I) v,     delta = T(u_N) - u_N,
with J_0 v represented on the n-node grid (A_{n<-n} v) before P J_0 is applied again (A_{64<-n}). v ranges over PL
functions on n equispaced nodes with ||v||_w <= r, Lip v_Pi <= s_Pi, Lip v_X <= s_X, TV(u_N,Pi' + v_Pi') <= Ups, the TV
taken exactly on the union of the n nodes and the 32 nodes of u_N; this set is a subset of U, so the LP maxima are
lower estimates of the sup over U of the linearization (they approach it as n grows).
  slope LP: for each of the 63 cells of V_N and each component, max and min of the cell slope of z(v): 252 LPs.
  b (H6):   TV(z_Pi') = sum_k |second difference_k|; upper estimate sum_k max_v |.| (124 LPs), lower estimate by
            sign-pattern ascent (repeated LPs) from several starts.
For U, for U_odd (v odd), and, to attribute the result, for U with v_X = 0. Constraint levels are shrunk by 1e-4 so the maximizers are strictly in U. Nonlinear check: at the maximizing v, B(T(u) - u) evaluated with the continuous T.
Usage: python3 -I h5_lp.py n   (n = 128 or 256) -> h5_lp_<n>.json"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mp
from scipy.optimize import linprog
from scipy import sparse
import hyplib as H
from hyplib import q, W
# constraint levels shrunk by 1e-4 (relative) so that the LP maximizers lie strictly inside U despite solver tolerances
SHR = 1-1e-4; R_U = H.R_U*SHR; S_P = H.S_P*SHR; S_X = H.S_X*SHR; UPS = H.UPS*SHR

def build(n, pool):
    y, P, X = H.uN()
    xn, kn = H.load_kernels(n); bop = H.Bop(); x64 = bop.x64
    assert np.allclose(xn, np.linspace(-1, 1, n))
    A64 = H.Amat(bop.k64, xn); Ann = H.Amat(kn, xn)
    # delta at the n nodes (odd: positive half)
    pos = xn[xn > 0]; Pu, Xu, _ = H.stage_many(pool, pos, y, P)
    Pu = np.r_[-Pu[::-1], Pu]; Xu = np.r_[-Xu[::-1], Xu]
    cert = np.array([H.certain(p, y, P, y, X) for p in xn])
    TP = q*cert[:, 0]+(1-q)*Pu; TX = q*cert[:, 1]+(1-q)*Xu
    dlt = np.r_[TP-np.interp(xn, y, P), TX-np.interp(xn, y, X)]
    z0 = bop.K@(A64@dlt)
    G = bop.K@(A64@(Ann-np.eye(2*n)))
    return dict(y=y, P=P, X=X, xn=xn, A64=A64, Ann=Ann, dlt=dlt, z0=z0, G=G, bop=bop, TuN=(TP, TX))

def constraints(n, xn, y, P, odd, pi_only=False):
    h = xn[1]-xn[0]
    yu = np.unique(np.concatenate([xn, y])); Iu = H.hats(yu, xn)      # v on union nodes = Iu v
    uu = np.interp(yu, y, P); du = np.diff(yu); bu = np.diff(uu)/du; cu = np.diff(bu)
    Dsl = sparse.diags([-1/du, 1/du], [0, 1], shape=(len(yu)-1, len(yu))).tocsr()
    D2 = (sparse.diags([-1, 1], [0, 1], shape=(len(yu)-2, len(yu)-1))@Dsl)@sparse.csr_matrix(Iu)   # slope jumps of v_Pi
    m = D2.shape[0]; nv = 2*n+m
    Dn = sparse.diags([-1, 1], [0, 1], shape=(n-1, n)).tocsr()
    Z = lambda a, b: sparse.csr_matrix((a, b))
    rows = []; rhs = []
    for sg in (1, -1):
        rows.append(sparse.hstack([sg*Dn, Z(n-1, n), Z(n-1, m)])); rhs.append(np.full(n-1, S_P*h))
        rows.append(sparse.hstack([Z(n-1, n), sg*Dn, Z(n-1, m)])); rhs.append(np.full(n-1, S_X*h))
    rows.append(sparse.hstack([D2, Z(m, n), -sparse.eye(m)])); rhs.append(-cu)
    rows.append(sparse.hstack([-D2, Z(m, n), -sparse.eye(m)])); rhs.append(cu)
    rows.append(sparse.hstack([Z(1, 2*n), sparse.csr_matrix(np.ones((1, m)))])); rhs.append(np.array([UPS]))
    Aub = sparse.vstack(rows).tocsr(); bub = np.concatenate(rhs)
    bounds = [(-R_U, R_U)]*n+([(0.0, 0.0)]*n if pi_only else [(-R_U/W, R_U/W)]*n)+[(0, None)]*m
    Aeq = beq = None
    if odd:
        E = sparse.lil_matrix((n, nv))
        for c in range(2):
            for j in range(n//2):
                E[c*(n//2)+j, c*n+j] = 1; E[c*(n//2)+j, c*n+n-1-j] = 1
        Aeq = E.tocsr(); beq = np.zeros(n)
    return Aub, bub, bounds, Aeq, beq, m, (yu, Iu)

def lp(c, cons):
    Aub, bub, bounds, Aeq, beq, m, _ = cons
    r = linprog(np.r_[c, np.zeros(m)], A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method='highs', options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    if r.status != 0: raise RuntimeError(r.message)
    return r.fun, r.x

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    t0 = time.time(); out = dict(n=n)
    with mp.Pool(4) as pool:
        B = build(n, pool)
        G, z0, bop = B['G'], B['z0'], B['bop']; h64 = bop.x64[1]-bop.x64[0]
        Ds = (np.eye(64, k=1)-np.eye(64))[:-1]/h64          # 63 x 64 slopes
        Dj = (Ds[1:]-Ds[:-1])                               # 62 x 64 slope jumps
        sP0 = Ds@z0[:64]; sX0 = Ds@z0[64:]
        out['B_delta'] = dict(Lip_Pi=float(abs(sP0).max()), Lip_X=float(abs(sX0).max()), TV_Pi_prime=float(abs(Dj@z0[:64]).sum()),
                              normw=float(max(abs(z0[:64]).max(), W*abs(z0[64:]).max())))
        out['alpha_check_PJ0_64'] = H.wnorm_mat(bop.BN, 64)
        out['defect_n_nodes'] = dict(Pi=float(abs(B['dlt'][:n]).max()), X=float(abs(B['dlt'][n:]).max()))
        print(json.dumps(out), flush=True)
        for odd, pio in ((False, False), (True, False), (False, True)):
            tag = ('U_odd' if odd else 'U')+('_vX=0' if pio else '')
            cons = constraints(n, B['xn'], B['y'], B['P'], odd, pio)
            res = {}
            for comp, off in (('Pi', 0), ('X', 64)):
                g = Ds@G[off:off+64]; c0 = Ds@z0[off:off+64]; best = (-1, None, None, None)
                vals = []
                for k in range(63):
                    fmin, xmin = lp(g[k], cons); fmax, xmax = lp(-g[k], cons); fmax = -fmax
                    hi = c0[k]+fmax; lo = c0[k]+fmin; v = max(abs(hi), abs(lo)); vals.append(v)
                    if v > best[0]: best = (v, k, xmax if abs(hi) >= abs(lo) else xmin, hi if abs(hi) >= abs(lo) else lo)
                res[comp] = dict(max_abs_slope=best[0], cell=best[1], p_cell=[float(bop.x64[best[1]]), float(bop.x64[best[1]+1])],
                                 signed=best[3], v_star=best[2][:2*n].tolist(), per_cell=vals)
                print('%s %s: linearized worst-case slope of the B term = %.4e at cell %d (p in [%.3f,%.3f]); at v=0: %.3e' %
                      (tag, comp, best[0], best[1], bop.x64[best[1]], bop.x64[best[1]+1], abs(c0).max()), flush=True)
            # (H6) b: TV of the Pi slope of z
            gj = Dj@G[:64]; cj = Dj@z0[:64]
            ub = 0.0
            for k in range(62):
                fmin, _ = lp(gj[k], cons); fmax, _ = lp(-gj[k], cons); ub += max(abs(cj[k]+fmin), abs(cj[k]-fmax))
            lbest = (0, None); rng = np.random.default_rng(1)
            starts = [np.sign(cj+1e-30), np.ones(62), np.sign(np.sin(np.arange(62)))]+[rng.choice([-1., 1.], 62) for _ in range(5)]
            for sgn in starts:
                for it in range(30):
                    f, x = lp(-(sgn@gj), cons); jumps = cj+gj@x[:2*n]; tv = float(abs(jumps).sum()); ns = np.sign(jumps)
                    if np.array_equal(ns, sgn): break
                    sgn = ns
                if tv > lbest[0]: lbest = (tv, x[:2*n])
            res['b_TV_Pi_prime'] = dict(lower_ascent=lbest[0], upper_sum_of_maxima=ub, at_v0=float(abs(cj).sum()), v_star=lbest[1].tolist())
            print('%s b = TV((B(T(u)-u))_Pi\'), linearized: lower %.4e, upper %.4e (at v=0 %.3e)' % (tag, lbest[0], ub, abs(cj).sum()), flush=True)
            # nonlinear checks at the maximizers
            yu, Iu = cons[6]
            for key in ('Pi', 'X', 'b_TV_Pi_prime'):
                v = np.array(res[key]['v_star']); vP = v[:n]; vX = v[n:]
                m = H.inU(B['xn'], vP, B['xn'], vX, B['y'], B['P'])
                yP, PP = H.merge(B['y'], B['P'], B['xn'], vP); yX, XX = H.merge(B['y'], B['X'], B['xn'], vX)
                ps = B['xn']
                if odd:
                    pp = ps[ps > 0]; a1, a2, _ = H.stage_many(pool, pp, yP, PP); Pu = np.r_[-a1[::-1], a1]; Xu = np.r_[-a2[::-1], a2]
                else:
                    Pu, Xu, _ = H.stage_many(pool, ps, yP, PP)
                cert = np.array([H.certain(p, yP, PP, yX, XX) for p in ps])
                TP = q*cert[:, 0]+(1-q)*Pu; TX = q*cert[:, 1]+(1-q)*Xu
                # B(T(u)-u) = K P J_0 [ (T(u) - u_N) sampled on the n nodes ] - K P J_0 v (v exact on its nodes)
                gT = np.r_[TP-np.interp(ps, B['y'], B['P']), TX-np.interp(ps, B['y'], B['X'])]
                z = bop.K@(B['A64']@gT) - bop.K@(B['A64']@np.r_[vP, vX])
                zl = z0+G@v
                nl = dict(member=m, Lip_Pi=float(abs(Ds@z[:64]).max()), Lip_X=float(abs(Ds@z[64:]).max()), TV_Pi_prime=float(abs(Dj@z[:64]).sum()),
                          lin_Lip_Pi=float(abs(Ds@zl[:64]).max()), lin_Lip_X=float(abs(Ds@zl[64:]).max()), lin_TV_Pi_prime=float(abs(Dj@zl[:64]).sum()))
                res[key]['nonlinear_check'] = nl
                print('%s nonlinear check at the %s maximizer: %s' % (tag, key, json.dumps(nl)), flush=True)
            out[tag] = res
    out['thresholds'] = dict(Pi=1e-3, X=1e-2, Ups=UPS); out['paper_float'] = dict(Pi=8.3e-4, X=4.0e-3)
    out['secs'] = time.time()-t0
    json.dump(out, open(os.path.join(H.HERE, 'h5_lp_%d.json' % n), 'w'), indent=0)
    print('done in %.0fs' % out['secs'], flush=True)
