"""Iterated D1 / D2 / NWBR at one off-path rate of a non-linear stage game, with two-dimensional responses.
Types: a grid z with K(z) = H - G and G(z).  A belief mu on a set T of types induces the response
(gamma, kappa) = (int G dmu, int K dmu), a point of conv c(T), c(s) = (G(s), K(s)).  The loss is
L(r, (gamma,kappa), z) = (kappa - v)^2 + a (z - v)^2 with v = r - gamma (Lemma S1 of NLSEL.tex).
The hull is sampled by vertical sections kappa = const between its lower and upper boundary.
This is a numerical check only: it does not enter any proof.  No paper file is read or written."""
import numpy as np

def lower_hull(x, y):
    """convex minorant of the points (x_i, y_i), x increasing, evaluated at x."""
    h = []
    for p in zip(x, y):
        while len(h) >= 2 and (h[-1][0]-h[-2][0])*(p[1]-h[-2][1]) - (h[-1][1]-h[-2][1])*(p[0]-h[-2][0]) <= 0:
            h.pop()
        h.append(p)
    hx, hy = np.array(h).T
    return np.interp(x, hx, hy)

def hull_sample(G, K, nk=200, nv=25, extra=None):
    """points (gamma, kappa) of conv{(G_i, K_i)}; K increasing."""
    glo = lower_hull(K, G); gup = -lower_hull(K, -G)
    kk = np.unique(np.concatenate([np.linspace(K[0], K[-1], nk), K]))
    lo = np.interp(kk, K, glo); up = np.interp(kk, K, gup)
    s = np.linspace(0, 1, nv)
    gam = (lo[:, None] + (up - lo)[:, None]*s[None, :]).ravel(); kap = np.repeat(kk, nv)
    pts = np.column_stack([gam, kap])
    if extra is not None and len(extra):
        e = np.asarray(extra)
        inside = (e[:, 1] >= K[0]) & (e[:, 1] <= K[-1])
        e = e[inside]
        if len(e):
            l = np.interp(e[:, 1], K, glo); u = np.interp(e[:, 1], K, gup)
            e = e[(e[:, 0] >= l - 1e-15) & (e[:, 0] <= u + 1e-15)]
            pts = np.vstack([pts, e])
    return pts

def zero_points(G, K, z, U, a, r, S, nk=120):
    """points of conv c(S) on the boundary of the weak-gain set of each type in S: the zeros of g_t on vertical
    sections kappa = const and on the lower and upper boundary curves of the hull, on a kappa grid that is refined
    geometrically around each K(s).  Sampling these points keeps the boundary of every weak-gain set in the sample
    (the witnesses of the proofs lie there)."""
    GS, KS = G[S], K[S]
    glo = lower_hull(KS, GS); gup = -lower_hull(KS, -GS)
    offs = np.array([1e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 2e-4, 4e-4, 7e-4, 1e-3, 2e-3, 3e-3, 6e-3])
    kk = np.concatenate([np.linspace(KS[0], KS[-1], nk), KS, (KS[:, None] - offs[None, :]).ravel(), (KS[:, None] + offs[None, :]).ravel()])
    kk = np.unique(kk[(kk >= KS[0]) & (kk <= KS[-1])]); lo = np.interp(kk, KS, glo); up = np.interp(kk, KS, gup)
    out = []
    zt = z[S][:, None]; Ut = U[S][:, None]
    for bd in (lo, up):
        v = r - bd[None, :]
        gt = Ut - ((kk[None, :] - v)**2 + a*(zt - v)**2)
        ch = np.where(np.sign(gt[:, :-1]) != np.sign(gt[:, 1:]))
        if len(ch[0]):
            g0 = gt[ch[0], ch[1]]; g1 = gt[ch[0], ch[1]+1]; lam = g0/(g0 - g1)
            k0 = kk[ch[1]]; k1 = kk[ch[1]+1]; b0 = bd[ch[1]]; b1 = bd[ch[1]+1]
            out.append(np.column_stack([b0 + lam*(b1 - b0), k0 + lam*(k1 - k0)]))
    for t in S:
        # (kappa + y)^2 + a (z_t + y)^2 = U_t with y = gamma - r, on vertical sections
        A2 = 1 + a; B2 = 2*(kk + a*z[t]); C2 = kk**2 + a*z[t]**2 - U[t]
        disc = B2**2 - 4*A2*C2; ok = disc >= 0
        for sgn in (-1, 1):
            y = (-B2[ok] + sgn*np.sqrt(disc[ok]))/(2*A2); gam = y + r
            m = (gam >= lo[ok]) & (gam <= up[ok])
            out.append(np.column_stack([gam[m], kk[ok][m]]))
    return np.vstack(out) if out else np.zeros((0, 2))

def gains(z, U, a, r, pts):
    v = r - pts[:, 0]
    return U[:, None] - ((pts[None, :, 1] - v[None, :])**2 + a*(z[:, None] - v[None, :])**2)

def iterate(z, K, G, U, a, r, rule='D1', deleters='I', maxk=8, tol=1e-13, nk=200, nv=25, extra_fn=None, log=None):
    """Return (deterred: bool, k, history).  history[k] = list of surviving indices after round k."""
    n = len(z); Theta = np.arange(n); hist = []
    for k in range(1, maxk+1):
        S = Theta
        extra = extra_fn(S) if extra_fn else None
        pts = hull_sample(G[S], K[S], nk, nv, extra)
        g = gains(z, U, a, r, pts)
        mx = g.max(0)
        if not (mx <= tol).any():
            return False, k, hist
        D = Theta if deleters == 'Theta' else np.arange(n)
        pos = g[D] > tol
        keep = []
        for t in Theta:
            A = g[t] >= -tol
            if not A.any():
                continue
            others = D != t
            if rule == 'D1':
                dele = (pos[others][:, A].all(1)).any()
            elif rule == 'D2':
                dele = pos[others][:, A].any(0).all()
            else:  # NWBR: indifference points
                A0 = np.abs(g[t]) <= max(tol, 1e-11)
                dele = True if not A0.any() else pos[others][:, A0].any(0).all()
            if not dele:
                keep.append(t)
        keep = np.array(keep, dtype=int)
        hist.append(keep)
        if log: log(k, len(keep), z[keep].min() if len(keep) else None, z[keep].max() if len(keep) else None)
        if len(keep) == 0 or len(keep) == len(Theta):
            return True, k, hist      # stop: M_k stays, and it has a deterring point
        Theta = keep
    return True, maxk, hist

def solve_branch(zs, K, Kp, a, z0, w0, z1, n=4000):
    """RK4 for w' = K'(w-K)/((1+a)(w-wFI)) from (z0,w0) to z1, returns w at the grid points between."""
    def f(z, w):
        k = np.interp(z, zs, K); kp = np.interp(z, zs, Kp); wfi = (k + a*z)/(1+a)
        return kp*(w - k)/((1+a)*(w - wfi))
    ts = np.linspace(z0, z1, n+1); ws = [w0]; w = w0; h = (z1 - z0)/n
    for i in range(n):
        t = ts[i]
        k1 = f(t, w); k2 = f(t+h/2, w+h*k1/2); k3 = f(t+h/2, w+h*k2/2); k4 = f(t+h, w+h*k3)
        w = w + h*(k1+2*k2+2*k3+k4)/6; ws.append(w)
    return ts, np.array(ws)

def jump_profile(z, K, G, a, ib, d, n=4000):
    """separating profile with one jump at b = z[ib]: w(b+) = wFI(b)+d (Up branch above), w(b-) = wFI(b)-d (branch below)."""
    Kp = np.gradient(K, z); b = z[ib]; wfi = (K[ib] + a*b)/(1+a)
    tu, wu = solve_branch(z, K, Kp, a, b, wfi + d, z[-1], n)
    td, wd = solve_branch(z, K, Kp, a, b, wfi - d, z[0], n)
    w = np.where(z > b, np.interp(z, tu, wu), np.interp(z, td[::-1], wd[::-1]))
    w[ib] = wfi - d   # b plays the left limit (either works: b is indifferent)
    return w, wfi + d, wfi - d

def ic_violation(z, K, w, a):
    """max over types of U(t) - min_s L(option s, t): >0 means some type prefers another type's option."""
    L = (K[None, :] - w[None, :])**2 + a*(z[:, None] - w[None, :])**2
    U = np.diag(L)
    return float((U - L.min(1)).max()), U
