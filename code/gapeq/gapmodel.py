"""Nonlinear stationary Markov fixed point with D1 stage play at every prior, for
Assumption LRb with uniform components (e = sum of n1, nu = sum of n2 copies of wU[-1,1]).

Scaled units: M = n1 w / s = 1, so types z in [-1,1], e in [-s,s], nu in [-(1-s),1-s],
reachable priors |p| < Pbar = rho s/(1-rho).  The model is homogeneous of degree one, so
outcome functions in these units are the paper's divided by M (slopes unchanged).

Unknown: the expected-inflation function Pi(p) (odd).  X is eliminated by Prop. PC:
X = (Pi - beta A Pi)/kappa, A F(p) = E F(rho(p+e)).
  S(Pi) = q[(1+beta+sigma kappa) A Pi - beta A^2 Pi + kappa p] + (1-q) Pi_u[Pi],
  Pi_u[Pi](p) = -kappa * int lambda_p(m) Delta_p(m) f_z(m) dm,
  Delta_p(m) = (1-s) m - (beta/kappa) E[Pi(rho(p+e)) | z=m],
  Dl_p(m)   = s + (beta/kappa) d/dm E[Pi(rho(p+e)) | z=m],
  Delta lambda' = Phi(lambda, Dl)   (Prop. Lambda),
stage play of Thm N: through-zero (lambda(m0) = lambda*(Dl(m0))) or anchored
(lambda = a/(1+a) at the end where |Delta| is smallest: lo if Delta>0 on I, hi if Delta<0).

Conditional expectations use composite Gauss-Legendre on the support of e | z=m, split at
the knots of both densities; the m-derivative is computed analytically (density derivative
plus moving-endpoint terms), so no numerical differentiation in m is used.
numpy/scipy only.
"""
import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from scipy.optimize import brentq

BETA, KAPPA, SIGMA = 0.99, 0.1, 1.0


# ---------------------------------------------------------------- linear branch
def u_plus(D, a):
    return ((2 * D + a) + np.sqrt(a * (a + 4 * D * (1 - D)))) / (2 * (1 + a))


def psi_of(D, s, rho):
    return KAPPA * (D / s - 1) / (BETA * rho)


def G0(D, s, rho, a):
    R = 1.0 if abs(D - 1) < 1e-13 else (D - u_plus(D, a)) / (D - 1)
    return psi_of(D, s, rho) * (1 - BETA * rho * R)


def G1(D, s, rho):
    return psi_of(D, s, rho) * ((1 - rho) * (1 - BETA * rho) - SIGMA * KAPPA * rho) - KAPPA


def q_of_D(D, s, rho, a):
    g0, g1 = G0(D, s, rho, a), G1(D, s, rho)
    return np.inf if g0 - g1 <= 0 else g0 / (g0 - g1)


def D_M(s, rho):
    return 1 - rho * (1 - s)


def qM(s, rho, a):
    return q_of_D(D_M(s, rho), s, rho, a)


def qstar(s, rho):
    return (1 - s) * (1 - BETA * rho) / (rho * (s * BETA + (1 - s) * (1 - BETA * rho + SIGMA * KAPPA)))


def qbar(s, rho, a, n=20000):
    Ds = np.linspace(s + 1e-9, 1 - 1e-9, n)
    qs = np.array([q_of_D(D, s, rho, a) for D in Ds])
    i = int(np.argmax(qs))
    return min(1.0, qs[i]), Ds[i]


def D_of_q(q, s, rho, a, ngrid=4000):
    """Smallest zero of G(q,.) on (s,1) along the conventional root."""
    Ds = np.linspace(s + 1e-12, 1 - 1e-12, ngrid)
    g = np.array([(1 - q) * G0(D, s, rho, a) + q * G1(D, s, rho) for D in Ds])
    idx = np.where(np.sign(g[:-1]) != np.sign(g[1:]))[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    return brentq(lambda D: (1 - q) * G0(D, s, rho, a) + q * G1(D, s, rho), Ds[i], Ds[i + 1], xtol=1e-15)


def lamstar(D, a):
    """Root in (a/(1+a),1) of Phi(l,D)=0."""
    D = np.asarray(D, float)
    A2 = (1 - D) * (1 + a)
    A1 = a * (2 * D - 1)
    A0 = -a * D
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (-A1 + np.sqrt(A1 * A1 - 4 * A2 * A0)) / (2 * A2)
    return np.where(np.abs(1 - D) < 1e-12, 1.0, r)


def Phi(l, D, a):
    return a * D * (1 - l) / ((1 + a) * l - a) - l * (1 - D)


def Phi_l(l, D, a):
    mu = (1 + a) * l - a
    return -a * D * (1 + a) * (1 - l) / mu ** 2 - a * D / mu - (1 - D)


# ---------------------------------------------------------------- densities
class Comp:
    """Density of c * (mean of k U[-1,1]) = (c/k) sum U[-1,1], support [-c,c]."""

    def __init__(self, k, c):
        self.k, self.c = k, c
        self.B = BSpline.basis_element(np.arange(k + 1), extrapolate=False)
        self.dB = self.B.derivative() if k >= 2 else None
        self.knots = -c + 2 * c * np.arange(k + 1) / k
        self.scale = k / (2 * c)

    def _S(self, x):
        return self.scale * (np.asarray(x, float) + self.c)

    def f(self, x):
        x = np.asarray(x, float)
        v = self.B(self._S(x))
        v = np.where(np.isnan(v), 0.0, v)
        if self.k == 1:   # box: closed interval
            v = np.where(np.abs(x) <= self.c + 1e-15, 1.0, 0.0)
        return self.scale * v

    def df(self, x):
        x = np.asarray(x, float)
        if self.k == 1:
            return np.zeros_like(x)
        v = self.dB(self._S(x))
        v = np.where(np.isnan(v), 0.0, v)
        return self.scale ** 2 * v

    def edge_value(self):
        """density value just inside the support edge (nonzero only for k=1)."""
        return self.scale if self.k == 1 else 0.0


def gl(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x + 1) / 2, w / 2


# ---------------------------------------------------------------- model
class GapModel:
    def __init__(self, s, rho, a, q, n1, n2, Nh=41, Nm=801, gl_order=6, min_pieces=40,
                 npath=900, Ne=None, geo_n=160, geo_hi=2e-2, mgrid=None):
        self.s, self.rho, self.a, self.q, self.n1, self.n2 = s, rho, a, q, n1, n2
        assert abs(n1 / (n1 + n2) - s) < 1e-12
        self.Pb = rho * s / (1 - rho)
        self.psis = KAPPA * (1 - s) / (s * BETA * rho)
        self.e = Comp(n1, s)
        self.nu = Comp(n2, 1 - s)
        self.Nh = Nh
        self.ph = np.linspace(0, self.Pb, Nh)            # half grid (odd functions)
        self.pf = np.concatenate([-self.ph[:0:-1], self.ph])
        self.Nm = Nm
        self.mg = np.linspace(-1, 1, Nm) if mgrid is None else np.asarray(mgrid, float)
        self.Nm = len(self.mg)
        self.gx, self.gw = gl(gl_order)
        self.min_pieces = min_pieces
        self._build_conditional()
        self._build_uncond(Ne)
        # path grid (relative position along a path, graded toward the start)
        g1 = np.geomspace(1e-11, geo_hi, geo_n)
        g2 = np.linspace(geo_hi, 1, npath)[1:]
        self.tg = np.concatenate([[0.0], g1, g2])
        D = D_of_q(q, s, rho, a)
        self.Dlin = D
        self.psi_lin = psi_of(D, s, rho) if D is not None else None

    # ---- conditional law of e given z = m: nodes, weights, derivative weights
    def _pieces(self, lo, hi, m):
        # split at the density knots only where the density is not smooth enough for GL
        ke = self.e.knots if self.e.k <= 12 else self.e.knots[[0, -1]]
        kn = self.nu.knots if self.nu.k <= 12 else self.nu.knots[[0, -1]]
        br = np.concatenate([ke, m - kn, [lo, hi]])
        br = np.unique(br[(br >= lo) & (br <= hi)])
        # refine to at least min_pieces pieces
        L = hi - lo
        out = [br[0]]
        for a_, b_ in zip(br[:-1], br[1:]):
            k = max(1, int(np.ceil(self.min_pieces * (b_ - a_) / L))) if L > 0 else 1
            out.extend(list(np.linspace(a_, b_, k + 1)[1:]))
        return np.array(out)

    def _build_conditional(self):
        s = self.s
        rows_x, rows_W, rows_V, fz, dfz = [], [], [], [], []
        for m in self.mg:
            lo = max(-s, m - (1 - s))
            hi = min(s, m + (1 - s))
            if hi - lo < 1e-14:            # m = +-1: point mass at e = s m
                x = np.array([s * m])
                rows_x.append(x); rows_W.append(np.array([1.0]))
                rows_V.append(None); fz.append(0.0); dfz.append(0.0)
                continue
            br = self._pieces(lo, hi, m)
            x = (br[:-1, None] + (br[1:] - br[:-1])[:, None] * self.gx[None, :]).ravel()
            w = ((br[1:] - br[:-1])[:, None] * self.gw[None, :]).ravel()
            fe = self.e.f(x); fn = self.nu.f(m - x); dfn = self.nu.df(m - x)
            N1 = np.sum(w * fe * fn)
            if not np.isfinite(N1) or N1 < 1e-250:   # joint density underflows (large n, |m| near 1):
                x = np.array([s * m])                  # e | m is then concentrated at s m to within
                rows_x.append(x); rows_W.append(np.array([1.0]))   # a few 1e-3; use the limit law
                rows_V.append(None); fz.append(0.0); dfz.append(0.0)
                continue
            dN = w * fe * dfn                       # derivative weights (interior)
            # moving-endpoint terms (only when the nu density jumps at its edge, n2=1)
            xb, vb = [], []
            ev = self.nu.edge_value()
            if ev > 0:
                if m + (1 - s) < s:                 # hi = m+(1-s) moves with m
                    xb.append(hi); vb.append(self.e.f(np.array([hi]))[0] * ev)
                if m - (1 - s) >= -s:               # lo = m-(1-s) moves (right derivative at the kink)
                    xb.append(lo); vb.append(-self.e.f(np.array([lo]))[0] * ev)
            xall = np.concatenate([x, np.array(xb)])
            raw_d = np.concatenate([dN, np.array(vb)])
            Wn = np.concatenate([w * fe * fn, np.zeros(len(xb))]) / N1
            dN1 = raw_d.sum()
            V = raw_d / N1 - Wn * dN1 / N1
            rows_x.append(xall); rows_W.append(Wn); rows_V.append(V); fz.append(N1); dfz.append(dN1)
        K = max(len(r) for r in rows_x)
        Nm = self.Nm
        self.CX = np.zeros((Nm, K)); self.CW = np.zeros((Nm, K)); self.CV = np.zeros((Nm, K))
        self.endpoint = np.zeros(Nm, bool)
        for j in range(Nm):
            k = len(rows_x[j])
            self.CX[j, :k] = rows_x[j]
            self.CX[j, k:] = rows_x[j][-1]
            self.CW[j, :k] = rows_W[j]
            if rows_V[j] is None:
                self.endpoint[j] = True
            else:
                self.CV[j, :k] = rows_V[j]
        self.fz = np.array(fz)
        # sanity: E[e|m] = s m and d/dm E[e|m] = s
        Ee = (self.CW * self.CX).sum(1)
        dEe = (self.CV * self.CX).sum(1)
        self.chk_LR = np.max(np.abs(Ee - s * self.mg))
        self.chk_dLR = np.max(np.abs(dEe[~self.endpoint] - s))
        self.chk_fz = np.trapezoid(self.fz, self.mg) - 1

    def _build_uncond(self, Ne):
        s = self.s
        br = self.e.knots if self.e.k <= 12 else self.e.knots[[0, -1]]
        k = max(1, int(np.ceil(self.min_pieces / len(br[:-1]))))
        br = np.unique(np.concatenate([np.linspace(a_, b_, k + 1) for a_, b_ in zip(br[:-1], br[1:])]))
        x = (br[:-1, None] + (br[1:] - br[:-1])[:, None] * self.gx[None, :]).ravel()
        w = ((br[1:] - br[:-1])[:, None] * self.gw[None, :]).ravel()
        self.ux = x
        self.uw = w * self.e.f(x)
        self.uw /= self.uw.sum()

    # ---- spline of an odd function given its values on the half grid
    def spline(self, vh):
        vf = np.concatenate([-vh[:0:-1], vh])
        return CubicSpline(self.pf, vf)

    def Aop(self, sp, p):
        """E F(rho(p+e)) for spline sp at priors p (vector)."""
        y = self.rho * (p[:, None] + self.ux[None, :])
        return sp(y) @ self.uw

    def stage_fields(self, sp, p):
        """A(m)=E[Pi(rho(p+e))|m], Delta(m), Dl(m) on the m grid, for priors p (vector)."""
        rho = self.rho
        y = rho * (p[:, None, None] + self.CX[None, :, :])        # (P, Nm, K)
        F = sp(y)
        A = (F * self.CW[None]).sum(2)
        dA = (F * self.CV[None]).sum(2)
        # endpoints m=+-1: derivative limit s * rho * Pi'(rho(p + s m))
        ends = np.where(self.endpoint)[0]
        if len(ends):
            yy = rho * (p[:, None] + self.s * self.mg[None, ends])
            dA[:, ends] = self.s * rho * sp(yy, 1)
        Delta = (1 - self.s) * self.mg[None, :] - (BETA / KAPPA) * A
        Dl = self.s + (BETA / KAPPA) * dA
        return A, Delta, Dl

    def Gprime(self, spXS, p):
        """d/dm E[(X+sigma Pi)(rho(p+e))|m] on the m grid."""
        rho = self.rho
        y = rho * (p[:, None, None] + self.CX[None, :, :])
        F = spXS(y)
        dA = (F * self.CV[None]).sum(2)
        ends = np.where(self.endpoint)[0]
        if len(ends):
            yy = rho * (p[:, None] + self.s * self.mg[None, ends])
            dA[:, ends] = self.s * rho * spXS(yy, 1)
        return dA

    # ---- lambda paths, vectorized over priors
    def _path(self, start, end, lam0, Delta, Dl, sgn):
        """Implicit midpoint in t from start to end (arrays over priors). Delta, Dl on the
        m grid (P,Nm).  sgn=+1 path runs upward in m, -1 downward."""
        a = self.a
        P = len(start)
        Mn = start[None, :] + (end - start)[None, :] * self.tg[:, None]   # (T,P)
        mid = 0.5 * (Mn[1:] + Mn[:-1])
        Dm = np.empty_like(mid); Dlm = np.empty_like(mid)
        Dn = np.empty_like(Mn)
        for i in range(P):
            Dm[:, i] = np.interp(mid[:, i], self.mg, Delta[i])
            Dlm[:, i] = np.interp(mid[:, i], self.mg, Dl[i])
            Dn[:, i] = np.interp(Mn[:, i], self.mg, Delta[i])
        hstep = np.abs(Mn[1:] - Mn[:-1])
        with np.errstate(divide='ignore', invalid='ignore'):
            c = np.where(np.abs(Dm) > 0, hstep / np.abs(Dm), 0.0)
        lam = np.empty_like(Mn); lam[0] = lam0
        lmin = a / (1 + a)
        for i in range(Mn.shape[0] - 1):
            li, ci, di = lam[i], c[i], Dlm[i]
            # implicit Euler quadratic as initial guess
            alpha = 1 + ci * (1 - di)
            qa = alpha * (1 + a); qb = -alpha * a - li * (1 + a) + ci * a * di; qc = a * li - ci * a * di
            x = (-qb + np.sqrt(np.maximum(qb * qb - 4 * qa * qc, 0))) / (2 * qa)
            x = np.maximum(x, lmin + 1e-15)
            for _ in range(8):
                xm = np.maximum(0.5 * (li + x), lmin + 1e-15)
                g = x - li - ci * Phi(xm, di, a)
                gp = 1 - 0.5 * ci * Phi_l(xm, di, a)
                xn = x - g / gp
                x = np.where(xn <= lmin, 0.5 * (x + lmin), xn)
            lam[i + 1] = x
        return Mn, lam, Dn

    def Pi_u(self, sp, p, diag=False):
        A, Delta, Dl = self.stage_fields(sp, p)
        dlo, dhi = Delta[:, 0], Delta[:, -1]
        tz = (dlo < 0) & (dhi > 0)
        loA = dlo >= 0          # Delta >= 0 on I: anchored at lo
        hiA = dhi <= 0          # Delta <= 0 on I: anchored at hi
        P = len(p)
        m0 = np.zeros(P); Dl0p = np.zeros(P); Dl0m = np.zeros(P)
        for i in range(P):
            if tz[i]:
                j = np.searchsorted(Delta[i], 0.0)       # Delta increasing (Dl<1)
                j = min(max(j, 1), self.Nm - 1)
                x0, x1 = self.mg[j - 1], self.mg[j]
                d0, d1 = Delta[i, j - 1], Delta[i, j]
                m0[i] = x0 - d0 * (x1 - x0) / (d1 - d0)
                Dl0p[i] = Dl0m[i] = np.interp(m0[i], self.mg, Dl[i])
            elif loA[i]:
                m0[i] = -1.0
            else:
                m0[i] = 1.0
        l0 = self.a / (1 + self.a)
        ls = lamstar(np.clip(Dl0p, 1e-9, 1 - 1e-12), self.a)
        # upward path
        stU = np.where(tz, m0, np.where(loA, -1.0, 1.0)); enU = np.ones(P)
        lamU0 = np.where(tz, ls, l0)
        # downward path
        stD = np.where(tz, m0, np.where(hiA, 1.0, -1.0)); enD = -np.ones(P)
        lamD0 = np.where(tz, ls, l0)
        fzf = lambda M: np.interp(M, self.mg, self.fz)
        total = np.zeros(P)
        paths = {}
        for nm, st, en, l0v, sg in (('U', stU, enU, lamU0, 1), ('D', stD, enD, lamD0, -1)):
            Mn, lam, Dn = self._path(st, en, l0v, Delta, Dl, sg)
            integ = lam * Dn * fzf(Mn)
            seg = np.abs(np.diff(Mn, axis=0))
            total += (0.5 * (integ[1:] + integ[:-1]) * seg).sum(0)
            if diag:
                paths[nm] = (Mn, lam, Dn)
        Pu = -KAPPA * total
        if diag:
            return Pu, dict(A=A, Delta=Delta, Dl=Dl, m0=m0, tz=tz, loA=loA, hiA=hiA, paths=paths)
        return Pu

    def S(self, vh, p=None):
        """Fixed-point map at priors p (default: the half grid)."""
        sp = self.spline(vh)
        if p is None:
            p = self.ph
        q = self.q
        APi = self.Aop(sp, p)
        # A^2 Pi: spline of A Pi on the half grid, then A again
        APi_h = self.Aop(sp, self.ph)
        spA = self.spline(APi_h)
        A2 = self.Aop(spA, p)
        Pc = (1 + BETA + SIGMA * KAPPA) * APi - BETA * A2 + KAPPA * p
        Pu = self.Pi_u(sp, p)
        return q * Pc + (1 - q) * Pu

    def linear(self):
        return self.psi_lin * self.ph

    # ---- solver: Anderson mixing on the half-grid values (Pi(0)=0 fixed)
    def solve(self, v0=None, tol=1e-11, maxit=400, mem=6, damp=0.7, verbose=False):
        v = self.linear() if v0 is None else v0.copy()
        Xh, Fh = [], []
        res_hist = []
        for it in range(maxit):
            Sv = self.S(v)
            Sv[0] = 0.0
            f = Sv - v
            r = np.abs(f).max()
            res_hist.append(r)
            if verbose and it % 10 == 0:
                print('  it', it, 'res', r, flush=True)
            if r < tol:
                break
            Xh.append(v.copy()); Fh.append(f.copy())
            if len(Xh) > mem:
                Xh.pop(0); Fh.pop(0)
            if len(Xh) >= 2:
                dF = np.array([Fh[i + 1] - Fh[i] for i in range(len(Fh) - 1)]).T
                dX = np.array([Xh[i + 1] - Xh[i] for i in range(len(Xh) - 1)]).T
                gam, *_ = np.linalg.lstsq(dF, f, rcond=None)
                v = v + damp * f - (dX + damp * dF) @ gam
            else:
                v = v + damp * f
        return v, res_hist

    # ---- diagnostics
    def slopes(self, vh, pts=2001):
        sp = self.spline(vh)
        pp = np.linspace(-self.Pb, self.Pb, pts)
        d1 = sp(pp, 1)
        Ad1 = self.Aop(sp.derivative(), pp)
        XSd = ((1 + SIGMA * KAPPA) * d1 - BETA * self.rho * Ad1) / KAPPA
        return pp, d1, XSd

    def check_D1(self, vh, p=None):
        """Assumption NL at each prior: min/max of Dl over types, min G' over types."""
        sp = self.spline(vh)
        if p is None:
            p = self.pf
        APi = self.Aop(sp, self.ph)
        Xh = (vh - BETA * APi) / KAPPA
        spXS = self.spline(Xh + SIGMA * vh)
        A, Delta, Dl = self.stage_fields(sp, p)
        Gp = self.Gprime(spXS, p)
        return Dl.min(1), Dl.max(1), Gp.min(1), Delta


# ---------------------------------------------------------------- n = infinity limit
class LimitModel(GapModel):
    """Formal n -> infinity limit in scaled units: e | z=m is the point mass s m, the type is the
    point mass 0, next prior rho(p + s m).  Then
      A(m) = Pi(rho(p+sm)), Dl(m) = s + (beta rho s/kappa) Pi'(rho(p+sm)),
      Pi_u(p) = -kappa lambda_p(0) Delta_p(0),  A Pi(p) = Pi(rho p)."""

    def __init__(self, s, rho, a, q, Nh=41, Nm=801, npath=900):
        self.s, self.rho, self.a, self.q = s, rho, a, q
        self.n1 = self.n2 = None
        self.Pb = rho * s / (1 - rho)
        self.psis = KAPPA * (1 - s) / (s * BETA * rho)
        self.Nh = Nh
        self.ph = np.linspace(0, self.Pb, Nh)
        self.pf = np.concatenate([-self.ph[:0:-1], self.ph])
        self.Nm = Nm
        self.mg = np.linspace(-1, 1, Nm)
        g1 = np.geomspace(1e-11, 2e-2, 160)
        g2 = np.linspace(2e-2, 1, npath)[1:]
        self.tg = np.concatenate([[0.0], g1, g2])
        D = D_of_q(q, s, rho, a)
        self.Dlin = D
        self.psi_lin = psi_of(D, s, rho) if D is not None else None
        self.ux = np.array([0.0]); self.uw = np.array([1.0])
        self.endpoint = np.zeros(Nm, bool)

    def stage_fields(self, sp, p):
        y = self.rho * (p[:, None] + self.s * self.mg[None, :])
        A = sp(y)
        dA = self.rho * self.s * sp(y, 1)
        Delta = (1 - self.s) * self.mg[None, :] - (BETA / KAPPA) * A
        Dl = self.s + (BETA / KAPPA) * dA
        return A, Delta, Dl

    def Gprime(self, spXS, p):
        y = self.rho * (p[:, None] + self.s * self.mg[None, :])
        return self.rho * self.s * spXS(y, 1)

    def Pi_u(self, sp, p, diag=False):
        A, Delta, Dl = self.stage_fields(sp, p)
        dlo, dhi = Delta[:, 0], Delta[:, -1]
        tz = (dlo < 0) & (dhi > 0); loA = dlo >= 0; hiA = dhi <= 0
        P = len(p)
        m0 = np.zeros(P); Dl0 = np.zeros(P)
        for i in range(P):
            if tz[i]:
                j = min(max(np.searchsorted(Delta[i], 0.0), 1), self.Nm - 1)
                x0, x1 = self.mg[j - 1], self.mg[j]; d0, d1 = Delta[i, j - 1], Delta[i, j]
                m0[i] = x0 - d0 * (x1 - x0) / (d1 - d0)
                Dl0[i] = np.interp(m0[i], self.mg, Dl[i])
            else:
                m0[i] = -1.0 if loA[i] else 1.0
        l0 = self.a / (1 + self.a)
        ls = lamstar(np.clip(Dl0, 1e-9, 1 - 1e-12), self.a)
        start = np.where(tz, m0, np.where(loA, -1.0, 1.0))
        lam0 = np.where(tz, ls, l0)
        end = np.zeros(P)
        Mn, lam, Dn = self._path(start, end, lam0, Delta, Dl, 0)
        D0 = np.array([np.interp(0.0, self.mg, Delta[i]) for i in range(P)])
        Pu = -KAPPA * lam[-1] * D0
        if diag:
            return Pu, dict(A=A, Delta=Delta, Dl=Dl, m0=m0, tz=tz, loA=loA, hiA=hiA, lam0=lam[-1])
        return Pu
