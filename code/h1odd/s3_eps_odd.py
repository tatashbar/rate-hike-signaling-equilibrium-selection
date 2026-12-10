"""Task 2 (continuous part, float): from the h1-proof kernels of J_0 = DT(u_N) (u_N = 32/40 interpolant):
  eps      = sup_p sup_{||u||_w<=1} |((I-P)J_0 u)(p)|          (full space, as h1-proof/eps.py)
  eps_odd  = same with u odd: row p integrates c(e) - c(-e-2p) over y>0 (e>-p), atoms antisymmetrised and merged
  alpha    = ||P J_0||_w = max over the 64 nodes of the row norms of J_0 (full and odd)
  eta      = ||B_N - DT_N||_w, B_N = P J_0 |_{V_N} (64 nodes, hat basis), DT_N = 64/160 discrete Jacobian (full and odd)
P = PL interpolation on Nc=64 equispaced nodes of [-1,1]; w = 1/4; rows sampled at t = k/nt in each cell.
By the R-commutation (s1_sym), odd rows at -p equal those at p, so only p > 0 is sampled for eps_odd.
Usage: python3 s3_eps_odd.py [Nc=64] [nt=4]  -> ../data/s3_eps_odd_<Nc>_<nt>.json"""
import sys, json, time, os; _H = os.path.dirname(os.path.abspath(__file__)); _P = os.path.join(os.path.dirname(_H), 'project'); sys.path.insert(0, _P); sys.path.insert(0, _H)
import numpy as np, multiprocessing as mpc
from cont import kernel_data, row_kernels, KPX_CONST, KXX_CONST, rho
from eps import pieces_integral, comb_norms
D = _H + '/'
W = 0.25

def kfun(kd, which):
    """Pi-input kernel of row kd ('P' -> Pi output, 'X' -> X output), zero outside (-1,1)."""
    def f(e):
        e = np.asarray(e, float); inside = (e > -1) & (e < 1)
        KPP, KXP, _, _ = row_kernels(kd, np.clip(e, -1+1e-13, 1-1e-13))
        return np.where(inside, KPP if which == 'P' else KXP, 0.0)
    return f

def box(e): e = np.asarray(e, float); return ((e > -1) & (e < 1)).astype(float)

def masses(kd):
    _, _, mP, mX = row_kernels(kd, np.array([0.0])); return mP, mX     # (at e=+1, at e=-1)

def atoms_norm(atoms, odd):
    """atoms: list of (y, weight). TV norm of the measure (odd: antisymmetrised, restricted to y>0)."""
    acc = {}
    for y, w in atoms:
        if odd:
            if abs(y) < 1e-13: continue
            key = round(abs(y), 11); w = w if y > 0 else -w
        else: key = round(y, 11)
        acc[key] = acc.get(key, 0.0)+w
    return sum(abs(v) for v in acc.values())

def row_comb(rows, p, h, odd):
    """rows: list of (kd, p_r, weight). Returns (normPi, normX) of the combined row functional in the w-norm."""
    def cP(e): return sum(wt*kfun(kd, 'P')(e+p-pr) for kd, pr, wt in rows)
    def cX(e): return sum(wt*kfun(kd, 'X')(e+p-pr) for kd, pr, wt in rows)
    def bX(e): return sum(wt*box(e+p-pr) for kd, pr, wt in rows)
    # row r lives on e+p-pr in (-1,1), i.e. e in (-1+(pr-p), 1+(pr-p))
    bps = np.concatenate([[-1+(pr-p), 1+(pr-p)] for _, pr, _ in rows])
    lo = min(-1+(pr-p) for _, pr, _ in rows); hi = max(1+(pr-p) for _, pr, _ in rows)
    if odd:
        g = lambda f: (lambda e: f(e)-f(-e-2*p))
        bp2 = np.concatenate([bps, -bps-2*p, [-p]])
        LP = pieces_integral(g(cP), bp2, -p, hi); LX = pieces_integral(g(cX), bp2, -p, hi)
        LB = pieces_integral(g(bX), bp2, -p, hi)
    else:
        LP = pieces_integral(cP, bps, lo, hi); LX = pieces_integral(cX, bps, lo, hi); LB = pieces_integral(bX, bps, lo, hi)
    atP = []; atX = []
    for kd, pr, wt in rows:
        mP, mX = masses(kd)
        atP += [(rho*(pr+1), wt*mP[0]), (rho*(pr-1), wt*mP[1])]; atX += [(rho*(pr+1), wt*mX[0]), (rho*(pr-1), wt*mX[1])]
    TP = atoms_norm(atP, odd); TX = atoms_norm(atX, odd)
    nP = LP+KPX_CONST*LB/W+TP
    nX = W*(LX+KXX_CONST*LB/W+TX)
    return nP, nX, dict(LP=LP, LX=LX, LB=LB, TP=TP, TX=TX)

def _kd(p): return kernel_data(p)

def wnorm(M, n, w=W):
    s = np.ones(M.shape[0]); s[n:] = w
    return float((np.abs(M)*np.outer(s, 1/s)).sum(1).max())

def QL(n):
    h = n//2; Q = np.zeros((2*n, n)); L = np.zeros((n, 2*n))
    for c in range(2):
        for k in range(h):
            j = h+k; Q[c*n+j, c*h+k] = 1; Q[c*n+n-1-j, c*h+k] = -1; L[c*h+k, c*n+j] = 1
    return Q, L

def BN_matrix(kds, xs):
    """B_N(i,j) = (J_0 phi_j)(x_i), blocks [[PP, PX],[XP, XX]], by Gauss-Legendre on the pieces between hat breakpoints."""
    n = len(xs); h = xs[1]-xs[0]; gx, gw = np.polynomial.legendre.leggauss(40)
    B = np.zeros((2*n, 2*n))
    for i, kd in enumerate(kds):
        p = xs[i]
        br = np.unique(np.clip(np.concatenate([[-1, 1], xs/rho-p]), -1, 1))
        E = []; Wt = []
        for u, v in zip(br[:-1], br[1:]):
            E.append((u+v)/2+(v-u)/2*gx); Wt.append((v-u)/2*gw)
        E = np.concatenate(E); Wt = np.concatenate(Wt)
        KPP, KXP, mP, mX = row_kernels(kd, E)
        Y = rho*(p+E)
        Phi = np.maximum(0, 1-np.abs(Y[:, None]-xs[None, :])/h)       # hats at the quadrature points
        B[i, :n] = (KPP*Wt)@Phi; B[n+i, :n] = (KXP*Wt)@Phi
        B[i, n:] = KPX_CONST*(Wt@Phi); B[n+i, n:] = KXX_CONST*(Wt@Phi)
        for y, a, b in ((rho*(p+1), mP[0], mX[0]), (rho*(p-1), mP[1], mX[1])):
            ph = np.maximum(0, 1-np.abs(y-xs)/h); B[i, :n] += a*ph; B[n+i, :n] += b*ph
    return B

if __name__ == '__main__':
    Nc = int(sys.argv[1]) if len(sys.argv) > 1 else 64; nt = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    t0 = time.time()
    xs = np.linspace(-1, 1, Nc); h = xs[1]-xs[0]
    cells = [c for c in range(Nc-1) if xs[c+1] > 0]
    samp = [(c, k/nt, xs[c]+k/nt*h) for c in cells for k in range(1, nt) if xs[c]+k/nt*h > 1e-12]
    ps = sorted(set([round(p, 14) for _, _, p in samp]+[round(v, 14) for v in xs]))
    import pickle, os
    cache = D+'kernels_%d_%d.pkl' % (Nc, nt)
    if os.path.exists(cache): ps, kds = pickle.load(open(cache, 'rb'))
    else:
        with mpc.Pool(4) as pool: kds = pool.map(_kd, ps)
        pickle.dump((ps, kds), open(cache, 'wb'))
    Dk = {p: kd for p, kd in zip(ps, kds)}; g = lambda v: Dk[round(v, 14)]
    print('kernels: %d in %.0fs' % (len(ps), time.time()-t0), flush=True)
    res = []
    for c, t, p in samp:
        rows = [(g(p), p, 1.0), (g(xs[c]), xs[c], -(1-t)), (g(xs[c+1]), xs[c+1], -t)]
        fP, fX, fd = row_comb(rows, p, h, odd=False); oP, oX, od = row_comb(rows, p, h, odd=True)
        # cross-check of the full value against h1-proof/eps.py's comb_norms
        cP, cX, _ = comb_norms((g(p), g(xs[c]), g(xs[c+1])), t, h)
        r = dict(cell=c, t=t, p=p, kind=g(p)['kind'], full=(fP, fX), odd=(oP, oX), h1proof=(cP, cX), fd=fd, od=od)
        res.append(r)
        print('cell %2d t=%.2f p=%+.4f %s full %.5f %.5f (h1-proof %.5f %.5f)  odd %.5f %.5f' % (c, t, p, r['kind'], fP, fX, cP, cX, oP, oX), flush=True)
    eps_full = max(max(r['full']) for r in res); eps_odd = max(max(r['odd']) for r in res)
    # alpha: row norms of J_0 at the nodes (single-row functional)
    al = []
    for v in xs:
        if abs(v) < 1e-12: continue
        rows = [(g(v), v, 1.0)]
        fP, fX, _ = row_comb(rows, v, h, odd=False)
        oP, oX, _ = row_comb(rows, v, h, odd=True) if v > 0 else (np.nan, np.nan, None)
        al.append((v, fP, fX, oP, oX))
    alpha_full = max(max(a[1], a[2]) for a in al); alpha_odd = np.nanmax([max(a[3], a[4]) for a in al])
    # eta: B_N vs DT_N(64/160)
    out = dict(Nc=Nc, nt=nt, eps_full=eps_full, eps_odd=eps_odd, alpha_full_PJ0=alpha_full, alpha_odd_PJ0=float(alpha_odd),
               eps_full_Pi=max(r['full'][0] for r in res), eps_full_X=max(r['full'][1] for r in res),
               eps_odd_Pi=max(r['odd'][0] for r in res), eps_odd_X=max(r['odd'][1] for r in res))
    if Nc == 64:
        B = BN_matrix([g(v) for v in xs], xs)
        J = np.load(D+'J_64_160.npy'); DT = J+np.eye(2*Nc)
        Q, L = QL(Nc)
        E = B-DT
        out.update(eta_full=wnorm(E, Nc), eta_odd=wnorm(L@E@Q, Nc//2), BN_alpha_full=wnorm(B, Nc), BN_alpha_odd=wnorm(L@B@Q, Nc//2),
                   BN_comm_dev=float(np.abs(B - (lambda R: R@B@R)(np.block([[np.fliplr(-np.eye(Nc)), np.zeros((Nc, Nc))], [np.zeros((Nc, Nc)), np.fliplr(-np.eye(Nc))]]))).max()),
                   KB_odd_float=wnorm(np.linalg.inv(np.eye(Nc)-L@B@Q), Nc//2), KB_full_float=wnorm(np.linalg.inv(np.eye(2*Nc)-B), Nc))
        np.save(D+'BN_64.npy', B)
    out['secs'] = time.time()-t0
    print(json.dumps(out), flush=True)
    json.dump(dict(summary=out, rows=res, alpha_rows=al), open(D+'s3_eps_odd_%d_%d.json' % (Nc, nt), 'w'), indent=0, default=float)
