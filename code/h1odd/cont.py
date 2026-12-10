"""Float, high-accuracy evaluation of the CONTINUOUS stage map and of its first variation (adjoint form),
at a piecewise-linear Pi (rho=1/2, f=0.1 model of the signaling paper).

Conventions (paper, Appendix MN and Prop. Lambda):
  F(e)=Pi(rho(p+e)), e in [-1,1];  G(m)=E[F(e)|m] = mean of F over [m-1,1] (m>=0) or [-1,m+1] (m<=0);
  Delta(m)=m/2-bk G(m);  D(m)=1-Delta'(m)=1/2+bk G'(m);  density rho_d(m)=(2-|m|)/4;
  lambda' = Phi(lambda,D)/Delta  (in m, every kind of path), started at m0 (Delta(m0)=0) with lambda*(D(m0)),
  or at the anchor m=+-2 with lambda=1/2;  Pi_u=-kappa*int lam Delta rho_d, X_u=int (1-lam) Delta rho_d.
First variation of O=int lam Delta rho_d in the direction f(e)=v(rho(p+e)):
  dO = bk{ (A(0-)-A(0+)) * (1/2) int f + A(2) f(1) - A(-2) f(-1) - int C(m) dG(m) dm }
  with psi' = -a psi - Delta rho_d (psi=0 at the far end), a=Phi_lam/Delta,
  A=psi Phi_D/Delta, B=-psi Phi/Delta^2, C=A'+B+lam rho_d.
"""
import sys, os, numpy as np
from scipy.integrate import solve_ivp
_H = os.path.dirname(os.path.abspath(__file__)); _P = os.path.join(os.path.dirname(_H), 'project'); sys.path.insert(0, _P); sys.path.insert(0, _H)
rho = 0.5; beta = 0.99; kap = 0.1; sig = 1.0; bk = beta/kap
Q_EXACT = (376458114, 836942539); q = Q_EXACT[0]/Q_EXACT[1]
psis = kap/(beta*rho)

def load_uN():
    x = np.load(os.path.join(_H, 'r13_x_32_40.npy'))
    return np.linspace(-1, 1, 32), x[:32].copy(), x[32:].copy()

def phi_s(s): return s - 0.5*s*s           # int_0^s (1-t) dt

def lamstar(D): return (1-2*D+np.sqrt(1+4*D-4*D*D))/(4*(1-D))
def Phi(l, D): return D*(1-l)/(2*l-1) - l*(1-D)
def Phi_l(l, D): return -D/(2*l-1)**2 - (1-D)
def Phi_D(l, D): return (1-l)/(2*l-1) + l
def Phi_Dl(l, D): return 1 - 1/(2*l-1)**2

class Stage:
    def __init__(s, p, ynodes, Pivals):
        s.p = p
        # breakpoints in e
        e_in = ynodes/rho - p
        e_in = e_in[(e_in > -1) & (e_in < 1)]
        E = np.concatenate([[-1.0], e_in, [1.0]])
        Fv = np.interp(rho*(p+E), ynodes, Pivals)
        s.E = E; s.Fv = Fv
        s.sl = np.diff(Fv)/np.diff(E)          # slope in e on each segment
        s.Ic = np.concatenate([[0.0], np.cumsum(0.5*(Fv[1:]+Fv[:-1])*np.diff(E))])
        s.Itot = s.Ic[-1]
        # kind
        s.d2 = 1 - bk*Fv[-1]; s.dm2 = -1 - bk*Fv[0]
        if s.dm2 < 0 < s.d2: s.kind = 'tz'
        elif s.d2 < 0: s.kind = 'hi'
        elif s.dm2 > 0: s.kind = 'lo'
        else: raise ValueError('kind')
    def F(s, e): return np.interp(e, s.E, s.Fv)
    def Gp(s, m):
        """G'(m), vectorised, stable form."""
        m = np.atleast_1d(np.asarray(m, float)); out = np.zeros_like(m)
        pos = m >= 0
        if pos.any():
            mm = m[pos]; L = 2-mm; x0 = mm-1
            sl = np.clip((s.E[None, :]-x0[:, None])/L[:, None], 0, 1)      # sigma of breakpoints
            out[pos] = (s.sl[None, :]*(phi_s(sl[:, 1:])-phi_s(sl[:, :-1]))).sum(1)
        neg = ~pos
        if neg.any():
            mm = m[neg]; L = 2+mm; top = mm+1
            sg_ = np.clip((top[:, None]-s.E[None, :])/L[:, None], 0, 1)   # sigma decreasing along E
            out[neg] = (s.sl[None, :]*(phi_s(sg_[:, :-1])-phi_s(sg_[:, 1:]))).sum(1)
        return out
    def G(s, m):
        m = np.atleast_1d(np.asarray(m, float)); gp = s.Gp(m)
        return np.where(m >= 0, s.F(m-1)+(2-m)*gp, s.F(m+1)-(2+m)*gp)
    def DD(s, m):
        """returns D, Delta at m (vectorised). At m=0 uses the side of sign(m) (0 -> right side)."""
        m = np.atleast_1d(np.asarray(m, float)); gp = s.Gp(m)
        G = np.where(m >= 0, s.F(m-1)+(2-m)*gp, s.F(m+1)-(2+m)*gp)
        return 0.5+bk*gp, m/2-bk*G
    def DDside(s, m, side):
        """D, Delta with D taken from a given side at m=0 (side=+1 right formula, -1 left)."""
        m = float(m)
        if m == 0.0:
            eps = 1e-300*side
            # left/right formulas at exactly 0
            if side > 0:
                gp = (s.sl*(phi_s(np.clip((s.E+1)/2, 0, 1)[1:])-phi_s(np.clip((s.E+1)/2, 0, 1)[:-1]))).sum()
            else:
                sg_ = np.clip((1-s.E)/2, 0, 1); gp = (s.sl*(phi_s(sg_[:-1])-phi_s(sg_[1:]))).sum()
            G = s.Itot/2
            return 0.5+bk*gp, -bk*G
        D, De = s.DD(np.array([m])); return D[0], De[0]
    def m0(s):
        from scipy.optimize import brentq
        f = lambda m: s.DD(np.array([m]))[1][0]
        return brentq(f, -2+1e-14, 2-1e-14, xtol=1e-15, rtol=1e-15)
    def breaks_m(s):
        """m values where D has kinks: window bottom (m>0: m=e_k+1) or top (m<0: m=e_k-1) at a breakpoint."""
        ek = s.E[1:-1]
        return np.sort(np.concatenate([ek+1, ek-1]))

# ---------------- path solves ----------------
RT = 1e-12; AT = 1e-15
def _segments(a, b, stops):
    st = [x for x in stops if min(a, b) < x < max(a, b)]
    st = sorted(st, reverse=(b < a))
    pts = [a]+st+[b]
    return list(zip(pts[:-1], pts[1:]))

class PW:
    """piecewise dense output on m"""
    def __init__(s): s.parts = []
    def add(s, a, b, sol): s.parts.append((min(a, b), max(a, b), sol))
    def __call__(s, m):
        m = np.atleast_1d(m); out = np.full(m.shape, np.nan)
        for lo, hi, sol in s.parts:
            msk = (m >= lo) & (m <= hi)
            if msk.any(): out[msk] = sol(m[msk])[0]
        return out

def solve_paths(S):
    """lambda on [-2,2] (PW), list of branches (start, end), and the start data."""
    kinks = list(S.breaks_m())+[0.0]
    lam = PW(); branches = []
    def rhs(m, y):
        side = 1 if m > 0 else -1
        D, De = S.DD(np.array([m]))
        return [Phi(y[0], D[0])/De[0]]
    if S.kind == 'tz':
        m0 = S.m0(); S.m0v = m0
        for end in (2.0, -2.0):
            sgn = 1 if end > m0 else -1
            d0 = 1e-10
            ms = m0+sgn*d0
            D0, _ = S.DD(np.array([ms]))
            y = [lamstar(D0[0])]
            # extend lam to the exact start by the root value
            for (a, b) in _segments(ms, end*(1-1e-15), kinks):
                sol = solve_ivp(rhs, (a, b), y, method='Radau', rtol=RT, atol=AT, dense_output=True)
                if not sol.success: raise RuntimeError(sol.message)
                lam.add(a, b, sol.sol); y = [sol.y[0, -1]]
            branches.append((m0, end))
    else:
        start = 2.0 if S.kind == 'hi' else -2.0; end = -start; sgn = -1 if start > 0 else 1
        t0 = 1e-12; ms = start+sgn*t0
        D0, De0 = S.DD(np.array([start+sgn*1e-13]))
        w0 = np.sqrt(2*D0[0]*t0/abs(De0[0])); y = [(1+w0)/2]
        S.m0v = None
        for (a, b) in _segments(ms, end*(1-1e-15), kinks):
            sol = solve_ivp(rhs, (a, b), y, method='Radau', rtol=RT, atol=AT, dense_output=True)
            if not sol.success: raise RuntimeError(sol.message)
            lam.add(a, b, sol.sol); y = [sol.y[0, -1]]
        branches.append((start, end))
    S.lam = lam; S.branches = branches
    return lam

def solve_adjoint(S, wfun):
    """psi' = -a psi - w(m), psi(far end)=0, integrated from the far end back to the start of each branch."""
    kinks = list(S.breaks_m())+[0.0]
    psi = PW()
    def rhs(m, y):
        D, De = S.DD(np.array([m])); l = S.lam(np.array([m]))[0]
        a = Phi_l(l, D[0])/De[0]
        return [-a*y[0]-wfun(m, D[0], De[0], l)]
    for (st, end) in S.branches:
        sgn = 1 if end > st else -1
        a0 = end*(1-1e-15); y = [0.0]
        stop = st+sgn*(1e-10 if S.kind == 'tz' else 1e-9)
        for (a, b) in _segments(a0, stop, kinks):
            sol = solve_ivp(rhs, (a, b), y, method='Radau', rtol=RT, atol=1e-18, dense_output=True)
            if not sol.success: raise RuntimeError(sol.message)
            psi.add(a, b, sol.sol); y = [sol.y[0, -1]]
    return psi

def mgrid(S, n=6000):
    """composite grid on [-2,2] clustered at +-2, 0 and m0."""
    g = [np.linspace(-2, 2, 4*n+1)]
    for c in (-2.0, 2.0):
        t = np.geomspace(1e-12, 0.05, 400); g.append(c-np.sign(c)*t)
    if S.kind == 'tz':
        t = np.geomspace(1e-10, 0.05, 400); g.append(S.m0v+t); g.append(S.m0v-t)
    g.append(S.breaks_m())
    m = np.unique(np.concatenate(g)); m = m[(m >= -2+1e-12) & (m <= 2-1e-12)]
    if S.kind == 'tz':
        m = m[np.abs(m-S.m0v) >= 1e-10]
    elif S.kind == 'hi': m = m[m <= 2-1e-9]
    else: m = m[m >= -2+1e-9]
    if not np.any(m == 0.0): m = np.sort(np.concatenate([m, [0.0]]))
    return m

def forward(S, n=6000):
    solve_paths(S)
    m = mgrid(S, n); D, De = S.DD(m); l = S.lam(m); rd = (2-np.abs(m))/4
    O = np.trapezoid(l*De*rd, m); E0 = np.trapezoid(De*rd, m)
    return -kap*O, E0-O

# ---------------- first variation: kernel of dO ----------------
def kernel(S, n=6000):
    """returns dict: egrid, kO (kernel of dO in e on (-1,1)), Tp=bk*A(2), Tm=-bk*A(-2) (point masses at e=+1,-1)."""
    if not hasattr(S, 'lam'): solve_paths(S)
    wO = lambda m, D, De, l: De*(2-abs(m))/4
    psi = solve_adjoint(S, wO); S.psi = psi
    m = mgrid(S, n); D, De = S.DD(m); l = S.lam(m); ps = psi(m); rd = (2-np.abs(m))/4
    lp = Phi(l, D)/De
    a = Phi_l(l, D)/De
    psp = -a*ps-De*rd
    PD = Phi_D(l, D)
    A = ps*PD/De; B = -ps*Phi(l, D)/De**2
    Ap = psp*PD/De+ps*Phi_Dl(l, D)*lp/De-ps*PD*(1-D)/De**2
    C = Ap+B+l*rd
    S.m = m; S.A = A; S.C = C
    # A at 0 from both sides
    def Aat(m_, side):
        Dv, Dev = S.DDside(m_, side); lv = S.lam(np.array([m_]))[0]; pv = psi(np.array([m_]))[0]
        return pv*Phi_D(lv, Dv)/Dev
    A0p = Aat(0.0, 1); A0m = Aat(0.0, -1)
    # transport: A at the anchors (limit); tz: 0
    Ap2 = A[-1] if S.kind == 'hi' else 0.0
    Am2 = A[0] if S.kind == 'lo' else 0.0
    # cumulative integrals
    mp = m[m >= 0]; Cp = C[m >= 0]/(2-mp)
    if mp[0] > 0: raise ValueError
    Qp = np.concatenate([[0.0], np.cumsum(0.5*(Cp[1:]+Cp[:-1])*np.diff(mp))])
    mn = m[m <= 0][::-1]; Cn = C[m <= 0][::-1]/(2+mn)        # from 0 downward
    Qn = np.concatenate([[0.0], np.cumsum(0.5*(Cn[1:]+Cn[:-1])*(-np.diff(mn)))])
    def kO(e):
        e = np.asarray(e, float)
        qp = np.interp(e+1, mp, Qp); qn = np.interp(-(e-1), -mn, Qn)
        return bk*((A0m-A0p)/2-qp-qn)
    return dict(kO=kO, Tp=bk*Ap2, Tm=-bk*Am2, A0=(A0m, A0p), Aend=(A[0], A[-1]))

def kernel_data(p, ynodes=None, Pivals=None, n=6000):
    """picklable kernel description at prior p."""
    if ynodes is None: ynodes, Pivals, _ = load_uN()
    S = Stage(p, ynodes, Pivals); K = kernel(S, n)
    m = S.m; C = S.C
    mp = m[m >= 0]; Cp = C[m >= 0]/(2-mp)
    Qp = np.concatenate([[0.0], np.cumsum(0.5*(Cp[1:]+Cp[:-1])*np.diff(mp))])
    mn = m[m <= 0][::-1]; Cn = C[m <= 0][::-1]/(2+mn)
    Qn = np.concatenate([[0.0], np.cumsum(0.5*(Cn[1:]+Cn[:-1])*(-np.diff(mn)))])
    return dict(p=p, kind=S.kind, mp=mp, Qp=Qp, mnn=-mn, Qn=Qn, c0=(K['A0'][0]-K['A0'][1])/2, Tp=K['Tp'], Tm=K['Tm'],
                m0=S.m0v, d2=S.d2, dm2=S.dm2)

def kO_eval(kd, e):
    e = np.asarray(e, float)
    qp = np.interp(e+1, kd['mp'], kd['Qp']); qn = np.interp(1-e, kd['mnn'], kd['Qn'])
    return bk*(kd['c0']-qp-qn)

def row_kernels(kd, e):
    """Pi-input kernels (Pi row, X row) at e in (-1,1) and point masses (at e=+1, e=-1) for each row."""
    k = kO_eval(kd, e)
    KPP = q*(beta+kap*sig)/2-(1-q)*kap*k
    KXP = q*sig/2+(1-q)*(-bk/2-k)
    mP = (-(1-q)*kap*kd['Tp'], -(1-q)*kap*kd['Tm'])
    mX = (-(1-q)*kd['Tp'], -(1-q)*kd['Tm'])
    return KPP, KXP, mP, mX
KPX_CONST = q*kap/2; KXX_CONST = q/2
