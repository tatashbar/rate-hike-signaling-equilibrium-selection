"""f9_b1_core: l4_b1_core with the knot spacing of the spline taken from the solution length (Nh = 41: hs = 1/25,
as before; Nh = 81: hs = 1/50).  Three lines differ (marked f9).  Original docstring follows.
"""
"""l4_b1_core: b1_core with the sparse-table index floor(log2 n) computed exactly by frexp (no libm); CLOSE45.md.

Original docstring: b1_core: rigorous enclosure of the defect S(Pihat) - Pihat of the CONTINUOUS-model map S at the base point
Pihat = the odd C^2 not-a-knot cubic spline of RESULT.md (r1_solutions.npz), rebuilt in exact rational
arithmetic, paper units (z in [-2,2], e = sum of 4 U[-2/5,2/5], nu ~ U[-2/5,2/5], s = 4/5, rho = 1/2,
Pbar = 8/5), calibration B = (s,rho,a) = (0.8,0.5,1), n = 5.  See BOUND1.md for the mathematics.

All enclosures use outward-rounded interval arithmetic (c_vendor/r13_ia.IA).  Exact objects (spline,
antiderivative towers, densities) are piecewise polynomials with Fraction coefficients, rounded outward
once into interval coefficient arrays.

Main ingredients
  PP            exact piecewise polynomial on a uniform knot grid (local variable t = x - x_i)
  PPI           its interval image: eval at interval points (hull over candidate pieces), range tables
  W0            E[h(rho(p+e)) | z=m] at points (p,m): composite 4-point Gauss-Legendre, exact for the
                degree-6 integrand on every piece (pieces split at all knots of h and f_e)
  boxes         D, D_p, A_p = -d_p Delta, D_m on (p,m) boxes from Lemma 2(c) of RESULT.md and the
                closed-form second derivative
  towers        A h(p) = rho^-4 sum_j c_j h^(-4)(rho(p+xi_j)), A^2 h = rho^-12 sum c_i c_j h^(-8)(...)
"""
import os, sys
from fractions import Fraction as Fr
from math import comb
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'c_vendor'))
sys.dont_write_bytecode = True
from r13_ia import IA, _dn, _up

INF = np.inf
# ------------------------------------------------------------------ constants (exact)
BETA, KAPPA, SIGMA = Fr(99, 100), Fr(1, 10), Fr(1)
S_, RHO = Fr(4, 5), Fr(1, 2)
W = Fr(4, 5)                  # width of each uniform component
EH = Fr(8, 5)                 # half-width of the support of e
NH = Fr(2, 5)                 # half-width of nu
PBAR = RHO * EH / (1 - RHO)   # = 8/5
BK = BETA / KAPPA


def Ifr(x):
    """outward interval enclosure of a Fraction (float(Fraction) is correctly rounded)."""
    x = Fr(x); f = float(x)
    return IA(np.array(_dn(f)), np.array(_up(f)))


def Iarr(fr_list):
    f = np.array([float(Fr(x)) for x in fr_list])
    return IA(_dn(f), _up(f))


# ------------------------------------------------------------------ exact polynomials
def pshift(c, a):
    """coefficients (low->high) of P(u + a) given those of P(u)."""
    n = len(c); out = [Fr(0)] * n
    for k in range(n):
        ck = c[k]
        if ck == 0: continue
        for j in range(k + 1):
            out[j] += ck * comb(k, j) * a ** (k - j)
    return out


def pderiv(c): return [c[k] * k for k in range(1, len(c))] or [Fr(0)]
def pint(c): return [Fr(0)] + [c[k] / (k + 1) for k in range(len(c))]
def peval(c, t):
    acc = Fr(0)
    for ck in reversed(c): acc = acc * t + ck
    return acc
def padd(a, b):
    n = max(len(a), len(b)); return [(a[k] if k < len(a) else 0) + (b[k] if k < len(b) else 0) for k in range(n)]
def pscale(a, s): return [x * s for x in a]


class PP:
    """exact piecewise polynomial on knots x0 + i*hs, i = 0..n; piece i in local t = x - x_i."""
    def __init__(s, x0, hs, coeffs):
        s.x0, s.hs, s.c = Fr(x0), Fr(hs), [list(map(Fr, c)) for c in coeffs]
        s.n = len(coeffs)
    def knot(s, i): return s.x0 + i * s.hs
    def deriv(s): return PP(s.x0, s.hs, [pderiv(c) for c in s.c])
    def antideriv(s, anchor_x=None, anchor_val=Fr(0)):
        """continuous antiderivative, F(anchor_x) = anchor_val (anchor_x must be a knot; default: left end)."""
        if anchor_x is None: anchor_x = s.x0
        ia = (Fr(anchor_x) - s.x0) / s.hs; assert ia.denominator == 1; ia = int(ia)
        P = [pint(c) for c in s.c]
        Fk = [None] * (s.n + 1); Fk[ia] = Fr(anchor_val)
        for i in range(ia, s.n): Fk[i + 1] = Fk[i] + peval(P[i], s.hs)
        for i in range(ia - 1, -1, -1): Fk[i] = Fk[i + 1] - peval(P[i], s.hs)
        return PP(s.x0, s.hs, [[Fk[i] + P[i][0]] + P[i][1:] for i in range(s.n)])
    def __call__(s, x):
        x = Fr(x); i = int((x - s.x0) // s.hs); i = min(max(i, 0), s.n - 1)
        return peval(s.c[i], x - s.knot(i))
    def sub_linear(s, a1):
        """P(x) - a1 x."""
        out = []
        for i, c in enumerate(s.c):
            lin = [-a1 * s.knot(i), -a1]
            out.append(padd(c, lin))
        return PP(s.x0, s.hs, out)
    def I(s): return PPI(s)


class PPI:
    """interval image of a PP."""
    def __init__(s, pp):
        s.pp = pp; s.n = pp.n; s.deg = max(len(c) for c in pp.c) - 1
        C = [[c[k] if k < len(c) else Fr(0) for k in range(s.deg + 1)] for c in pp.c]
        f = np.array([[float(x) for x in row] for row in C])
        s.clo, s.chi = _dn(f), _up(f)
        ex = np.array([[float(x) == x for x in row] for row in C])          # exactly representable
        s.clo = np.where(ex, f, s.clo); s.chi = np.where(ex, f, s.chi)
        kn = [pp.knot(i) for i in range(s.n + 1)]
        kf = np.array([float(k) for k in kn]); kex = np.array([float(k) == k for k in kn])
        s.klo = np.where(kex, kf, _dn(kf)); s.khi = np.where(kex, kf, _up(kf))
        s.x0f, s.hsf = float(pp.x0), float(pp.hs)
        s._tab = {}
    def _idx(s, v, guard):
        return np.clip(np.floor((v - s.x0f) / s.hsf + guard).astype(np.int64), 0, s.n - 1)
    def eval_piece(s, Y, i):
        t = IA(_dn(Y.lo - s.khi[i]), _up(Y.hi - s.klo[i]))
        acc = IA(s.clo[i, s.deg], s.chi[i, s.deg])
        for k in range(s.deg - 1, -1, -1):
            acc = acc * t + IA(s.clo[i, k], s.chi[i, k])
        return acc
    def __call__(s, Y):
        """enclosure of the PP on interval arrays Y (hull over all pieces that may meet Y)."""
        Y = IA.c(Y)
        i0 = s._idx(Y.lo, -1e-9); i1 = s._idx(Y.hi, 1e-9)
        out = s.eval_piece(Y, i0); dmax = int((i1 - i0).max()) if i0.size else 0
        for d in range(1, dmax + 1):
            i = np.minimum(i0 + d, i1)
            out = out.hull(s.eval_piece(Y, i))
        return out
    # ---- range over wide intervals: fine cells + sparse tables
    def range_table(s, sub=8):
        if sub in s._tab: return
        nf = s.n * sub; hf = s.pp.hs / sub
        lo = np.empty(nf); hi = np.empty(nf)
        for i in range(s.n):
            for k in range(sub):
                a = Fr(k) * hf; b = Fr(k + 1) * hf
                t = IA(np.array(_dn(float(a))), np.array(_up(float(b))))
                acc = IA(s.clo[i, s.deg], s.chi[i, s.deg])
                for kk in range(s.deg - 1, -1, -1): acc = acc * t + IA(s.clo[i, kk], s.chi[i, kk])
                lo[i * sub + k] = acc.lo; hi[i * sub + k] = acc.hi
        mn = [lo]; mx = [hi]; L = 1
        while 2 * L <= nf:
            a, b = mn[-1], mx[-1]
            mn.append(np.minimum(a[:-L], a[L:])); mx.append(np.maximum(b[:-L], b[L:])); L *= 2
        s._tab[sub] = (nf, float(hf), mn, mx)
    def range(s, Ylo, Yhi, sub=8):
        """enclosure of {PP(y): y in [Ylo,Yhi]} (arrays), y clipped to the domain."""
        s.range_table(sub); nf, hf, mn, mx = s._tab[sub]
        l = np.clip(np.floor((np.asarray(Ylo) - s.x0f) / hf - 1e-9).astype(np.int64), 0, nf - 1)
        r = np.clip(np.floor((np.asarray(Yhi) - s.x0f) / hf + 1e-9).astype(np.int64), 0, nf - 1)
        r = np.maximum(r, l)
        ln = r - l + 1; k = (np.frexp(ln.astype(float))[1] - 1).astype(np.int64)   # exact floor(log2 ln), ln >= 1
        lo = np.empty(l.shape); hi = np.empty(l.shape)
        for kk in np.unique(k):
            m = k == kk; L = 1 << int(kk)
            lo[m] = np.minimum(mn[kk][l[m]], mn[kk][r[m] - L + 1]); hi[m] = np.maximum(mx[kk][l[m]], mx[kk][r[m] - L + 1])
        return IA(lo, hi)


# ------------------------------------------------------------------ densities (exact)
def fe_pp():
    """density of e = sum of 4 U[-2/5,2/5]: (1/w^4) sum_j (-1)^j C(4,j) (x-xi_j)_+^3/6, knots -8/5 + 4j/5."""
    pieces = []
    for i in range(4):
        xi = -EH + i * W; c = [Fr(0)] * 4
        for j in range(i + 1):
            cj = Fr((-1) ** j * comb(4, j)) / W ** 4 / 6
            c = padd(c, pscale(pshift([0, 0, 0, 1], xi - (-EH + j * W)), cj))   # (t + xi - xi_j)^3
        pieces.append(c)
    return PP(-EH, W, pieces)


def fz_pp(Fe):
    """type density f_z(m) = (F_e(m+2/5) - F_e(m-2/5)) / (4/5), knots -2 + 2k/5 (10 pieces)."""
    hz = Fr(2, 5); x0 = Fr(-2); out = []
    def Fext_poly(xl):
        """F_e(xl + u) as a polynomial in u for u in [0, hz] (xl + [0,hz] inside one F_e piece or outside)."""
        if xl + hz <= -EH: return [Fr(0)]
        if xl >= EH: return [Fr(1)]
        i = int((xl - Fe.x0) // Fe.hs); assert xl + hz <= Fe.knot(i + 1)
        return pshift(Fe.c[i], xl - Fe.knot(i))
    for k in range(10):
        mk = x0 + k * hz
        c = padd(Fext_poly(mk + NH), pscale(Fext_poly(mk - NH), -1))
        out.append(pscale(c, 1 / (2 * NH)))
    return PP(x0, hz, out)


def gl4():
    import mpmath as mp
    mp.mp.dps = 50
    g = [-mp.sqrt(mp.mpf(3) / 7 + mp.mpf(2) / 7 * mp.sqrt(mp.mpf(6) / 5)), -mp.sqrt(mp.mpf(3) / 7 - mp.mpf(2) / 7 * mp.sqrt(mp.mpf(6) / 5))]
    g = g + [-g[1], -g[0]]
    w0 = (18 - mp.sqrt(30)) / 36; w1 = (18 + mp.sqrt(30)) / 36
    w = [w0, w1, w1, w0]
    xs = [(1 + gi) / 2 for gi in g]; ws = [wi / 2 for wi in w]            # on [0,1]
    xf = np.array([float(x) for x in xs]); wf = np.array([float(x) for x in ws])
    return IA(_dn(xf), _up(xf)), IA(_dn(wf), _up(wf))


# ------------------------------------------------------------------ the model at a base point
class Model:
    def __init__(s, f, key_fmt='0.8_0.5_1.0_%s_5'):
        s.f = f
        import gapmodel as GM
        sol = np.load(os.path.join(HERE, 'r1_solutions.npz'))[key_fmt % f]
        qm = GM.qM(0.8, 0.5, 1.0); qb, _ = GM.qbar(0.8, 0.5, 1.0)
        s.q_float = qm + float(f) * (qb - qm)
        s.q = Fr(qm + float(f) * (qb - qm)).limit_denominator(10 ** 9)       # as c_B_mn.py
        s.vh = sol
        s._spline(sol)
        s._dens()
        s.gx, s.gw = gl4()
        s._consts()

    # ---- exact odd not-a-knot cubic spline in paper units
    def _spline(s, vh):
        N = 2 * (len(vh) - 1); n1 = N + 1                                  # 81 knots
        hs = Fr(8, 5) / (len(vh) - 1); x0 = -EH          # f9: knot spacing from Nh (1/25 for Nh = 41)
        vals_h = [2 * Fr(float(v)) for v in vh]                            # Pi_paper(y) = 2 Pi_scaled(y/2)
        v = [-x for x in vals_h[:0:-1]] + vals_h
        assert len(v) == n1 and v[N // 2] == 0
        # equations for second derivatives M_0..M_N
        rows = []; rhs = []
        rows.append({0: Fr(1), 1: Fr(-2), 2: Fr(1)}); rhs.append(Fr(0))
        for i in range(1, N):
            rows.append({i - 1: Fr(1), i: Fr(4), i + 1: Fr(1)}); rhs.append(6 * (v[i + 1] - 2 * v[i] + v[i - 1]) / hs ** 2)
        rows.append({N - 2: Fr(1), N - 1: Fr(-2), N: Fr(1)}); rhs.append(Fr(0))
        # banded Gaussian elimination (exact)
        A = [dict(r) for r in rows]; b = list(rhs)
        for k in range(n1):
            piv = None
            for r in range(k, min(k + 3, n1)):
                if A[r].get(k, 0) != 0: piv = r; break
            assert piv is not None
            A[k], A[piv] = A[piv], A[k]; b[k], b[piv] = b[piv], b[k]
            for r in range(k + 1, min(k + 3, n1)):
                a = A[r].get(k, 0)
                if a != 0:
                    fct = a / A[k][k]
                    for c_, val in A[k].items(): A[r][c_] = A[r].get(c_, 0) - fct * val
                    b[r] -= fct * b[k]
        M = [Fr(0)] * n1
        for k in range(n1 - 1, -1, -1):
            acc = b[k] - sum(val * M[c_] for c_, val in A[k].items() if c_ > k)
            M[k] = acc / A[k][k]
        assert M[N // 2] == 0 and all(M[i] == -M[N - i] for i in range(n1))
        pieces = []
        for i in range(N):
            bi = (v[i + 1] - v[i]) / hs - hs * (2 * M[i] + M[i + 1]) / 6
            pieces.append([v[i], bi, M[i] / 2, (M[i + 1] - M[i]) / (6 * hs)])
        s.Pi = PP(x0, hs, pieces)
        s.Pi1 = s.Pi.deriv(); s.Pi2 = s.Pi1.deriv()
        # slope range (exact on each piece: quadratic) -> psi_hat = rounded midpoint
        sl = []
        for c in s.Pi1.c:
            cand = [peval(c, Fr(0)), peval(c, hs)]
            if c[2] != 0:
                tv = -c[1] / (2 * c[2])
                if 0 < tv < hs: cand.append(peval(c, tv))
            sl += cand
        s.slope_min, s.slope_max = min(sl), max(sl)
        s.psi = Fr((s.slope_min + s.slope_max) / 2).limit_denominator(10 ** 9)
        s.h = s.Pi.sub_linear(s.psi)
        s.h1 = s.h.deriv(); s.h2 = s.h1.deriv()
        # antiderivative tower, anchored at y = 0
        tw = {0: s.h}
        for k in range(1, 9): tw[-k] = tw[-k + 1].antideriv(anchor_x=Fr(0))
        s.tw = tw
        s.hI = s.h.I(); s.h1I = s.h1.I(); s.h2I = s.h2.I(); s.PiI = s.Pi.I()
        s.twI = {k: tw[k].I() for k in (-3, -4, -7, -8)}
        s.h1I.range_table(); s.h2I.range_table(); s.hI.range_table()
        s.h1max = max(abs(s.slope_min - s.psi), abs(s.slope_max - s.psi))

    def _dens(s):
        s.fe = fe_pp(); s.Fe = s.fe.antideriv(); s.fe1 = s.fe.deriv()
        assert s.Fe(EH) == 1 and s.Fe(-EH) == 0
        s.fz = fz_pp(s.Fe)
        s.Z1 = s.fz.antideriv(); s.Z2 = s.Z1.antideriv()
        assert s.Z1(Fr(2)) == 1
        s.feI = s.fe.I(); s.FeI = s.Fe.I(); s.fe1I = s.fe1.I(); s.fzI = s.fz.I(); s.Z1I = s.Z1.I(); s.Z2I = s.Z2.I()
        s.feI.range_table(); s.fe1I.range_table()
        s.cj = [Fr((-1) ** j * comb(4, j)) / W ** 4 for j in range(5)]
        s.xij = [-EH + j * W for j in range(5)]

    def _consts(s):
        s.I_bk = Ifr(BK); s.I_s = Ifr(S_); s.I_rho = Ifr(RHO); s.I_psi = Ifr(s.psi)
        s.c1 = Ifr(1 - S_ - BK * s.psi * RHO * S_); s.c2 = Ifr(BK * s.psi * RHO)
        s.I_kappa = Ifr(KAPPA); s.I_q = Ifr(s.q); s.I_1q = Ifr(1 - s.q)
        s.I_A1 = Ifr(1 + BETA + SIGMA * KAPPA); s.I_beta = Ifr(BETA)
        s.lin_c = Ifr(s.psi * ((1 + BETA + SIGMA * KAPPA) * RHO - BETA * RHO ** 2) + KAPPA)   # slope of Pi_c's linear part
        s.D0 = Ifr(S_ + BK * s.psi * RHO * S_)                              # D of the linear part
        s.hbound = max(abs(float(x)) for c in s.h.c for x in c) * 2.0       # crude |h| bound, checked below
        hr = s.hI.range(np.array([-1.6]), np.array([1.6])); s.hbound = float(max(abs(hr.lo[0]), abs(hr.hi[0])))
        s.festd = s.feI.range(np.array([-1.6]), np.array([1.6])).hi[0]
        hr = s.h1I.range(np.array([-1.6]), np.array([1.6])); s.h1bound = float(max(abs(hr.lo[0]), abs(hr.hi[0])))

    # ---------------------------------------------------------- W0 = E[h(rho(p+e)) | z=m] at points
    def W0(s, p, m, F=None, Fb=None, tpow=3):
        """p, m float arrays (same shape, points); returns IA.  |m| <= 6/5: interior formula;
        |m| >= 6/5: edge t-moment formula E = int_0^1 G(+-(8/5 - L t)) 4 t^3 dt, L = 2 - |m|."""
        p = np.asarray(p, float).ravel(); m = np.asarray(m, float).ravel(); n = p.size
        out_lo = np.empty(n); out_hi = np.empty(n)
        inter = np.abs(m) <= 1.2
        for msk, kind in ((inter, 0), ((~inter) & (m > 0), 1), ((~inter) & (m < 0), -1)):
            if msk.any():
                r = s._W0(p[msk], m[msk], kind, F, Fb, tpow); out_lo[msk] = r.lo; out_hi[msk] = r.hi
        return IA(out_lo, out_hi)

    def _W0(s, p, m, kind, F=None, Fb=None, tpow=3):
        """F: PPI of the integrand (default h; h' is allowed: piecewise quadratic, GL still exact), Fb: sup|F|."""
        if F is None: F, Fb = s.hI, s.hbound
        n = p.size; P = IA(p, p); M = IA(m, m)
        rho = 0.5
        Z0 = IA(np.zeros(n), np.zeros(n))
        if kind == 0:
            a = M - Ifr(NH); b = M + Ifr(NH)
            lo_x, hi_x = a, b
        elif kind > 0:
            L = Ifr(2) - M; lo_x = Ifr(EH) - L; hi_x = Z0 + Ifr(EH)
        else:
            L = M + Ifr(2); lo_x = Z0 - Ifr(EH); hi_x = -Ifr(EH) + L
        # candidate breakpoints in x: knots of h (y_i = -8/5 + i/25 -> x = 2 y_i - p) and of f_e
        ylo = rho * (p + lo_x.lo); yhi = rho * (p + hi_x.hi)
        _ik = float(1 / s.Pi.hs); assert _ik == 1 / s.Pi.hs                     # f9: 1/hs (exact float)
        i0 = np.floor((ylo + 1.6) * _ik).astype(np.int64) - 1; i1 = np.floor((yhi + 1.6) * _ik).astype(np.int64) + 2
        K = int((i1 - i0).max()) + 1
        bl = []; bh = []
        for d in range(K):
            ii = np.clip(i0 + d, 0, s.Pi.n)
            yk = IA(s.hI.klo[ii], s.hI.khi[ii]); xk = yk * 2.0 - P
            bl.append(xk.lo); bh.append(xk.hi)
        for j in range(5):
            xj = Ifr(-EH + j * W); bl.append(np.full(n, float(xj.lo))); bh.append(np.full(n, float(xj.hi)))
        BL = np.array(bl).T; BH = np.array(bh).T                                 # (n, K+5)
        # clip to [lo_x, hi_x]: max(lo, min(hi, x)) enclosed componentwise
        BL = np.maximum(lo_x.lo[:, None], np.minimum(hi_x.lo[:, None], BL))
        BH = np.maximum(lo_x.hi[:, None], np.minimum(hi_x.hi[:, None], BH))
        BL = np.concatenate([lo_x.lo[:, None], BL, hi_x.lo[:, None]], 1); BH = np.concatenate([lo_x.hi[:, None], BH, hi_x.hi[:, None]], 1)
        # order statistics: the k-th smallest true breakpoint lies between the k-th smallest lower bound and the
        # k-th smallest upper bound, so sorting the bounds separately encloses consecutive true breakpoints
        BL = np.sort(BL, axis=1); BH = np.sort(BH, axis=1)
        U = IA(BL[:, :-1], BH[:, :-1]); V = IA(BL[:, 1:], BH[:, 1:])
        ln = V - U                                                               # (n, npc)
        degen = ln.lo <= 0.0
        npc = U.lo.shape[1]
        acc = IA(np.zeros((n, npc)), np.zeros((n, npc)))
        for k in range(4):
            xk = U + ln * IA(np.full((n, npc), s.gx.lo[k]), np.full((n, npc), s.gx.hi[k]))
            wk = ln * IA(np.full((n, npc), s.gw.lo[k]), np.full((n, npc), s.gw.hi[k]))
            Pk = IA(np.repeat(p[:, None], npc, 1), np.repeat(p[:, None], npc, 1))
            Gk = F((Pk + xk) * 0.5)
            if kind == 0:
                acc = acc + wk * Gk * s.feI(xk)
            else:
                # t = (8/5 - x)/L (top) or (x + 8/5)/L (bottom)
                Lb = IA(np.repeat(L.lo[:, None], npc, 1), np.repeat(L.hi[:, None], npc, 1))
                tt = ((Ifr(EH) - xk) if kind > 0 else (xk + Ifr(EH))) / Lb
                tk = tt
                for _ in range(tpow - 1): tk = tk * tt
                acc = acc + wk * Gk * (tk * 4.0) / Lb                                # dt = dx / L
        # degenerate pieces: |int| <= |len| * sup|integrand|
        if kind == 0: bnd = Fb * s.festd
        else:
            bnd = Fb * 4.0 / np.maximum(L.lo, 1e-300)[:, None] * np.ones((1, npc))
        if np.ndim(bnd) == 0: bnd = np.full((n, npc), bnd)
        r = _up(np.maximum(np.abs(ln.lo), np.abs(ln.hi)) * bnd * 1.0000001)
        acc = IA(np.where(degen, -r, acc.lo), np.where(degen, r, acc.hi))
        Nn = acc.sum(1)
        if kind == 0:
            Z = s.FeI(b) - s.FeI(a)
            return Nn / Z
        return Nn

    def W1(s, p, m):
        """d/dm E[h(rho(p+e))|m] at points.  interior: [(G_b - E) f_b - (G_a - E) f_a]/Z;
        edge: int_0^1 G'(+-(8/5 - L t)) 4 t^4 dt, G' = rho h'(rho(p+.))."""
        p = np.asarray(p, float).ravel(); m = np.asarray(m, float).ravel(); n = p.size
        lo = np.empty(n); hi = np.empty(n)
        inter = np.abs(m) <= 1.2
        if inter.any():
            pp, mm = p[inter], m[inter]; P = IA(pp, pp); Mb = IA(mm, mm)
            a = Mb - Ifr(NH); b = Mb + Ifr(NH)
            E = s._W0(pp, mm, 0)
            Ga = s.hI((P + a) * 0.5); Gb = s.hI((P + b) * 0.5)
            fa = s.feI(a); fb = s.feI(b); Z = s.FeI(b) - s.FeI(a)
            r = ((Gb - E) * fb - (Ga - E) * fa) / Z
            lo[inter] = r.lo; hi[inter] = r.hi
        for msk, kind in (((~inter) & (m > 0), 1), ((~inter) & (m < 0), -1)):
            if msk.any():
                r = s._W0(p[msk], m[msk], kind, s.h1I, s.h1bound, 4) * s.I_rho
                lo[msk] = r.lo; hi[msk] = r.hi
        return IA(lo, hi)

    # ---------------------------------------------------------- point fields
    def Delta(s, p, m):
        p = np.asarray(p, float).ravel(); m = np.asarray(m, float).ravel()
        return s.c1 * IA(m, m) - s.c2 * IA(p, p) - s.I_bk * s.W0(p, m)

    def Delta_edge(s, p, e):
        """Delta(p, +-2) = +-2(1-s) - (beta/kappa) Pihat(rho(p +- 8/5))."""
        p = np.asarray(p, float).ravel()
        y = (IA(p, p) + (Ifr(EH) if e > 0 else -Ifr(EH))) * 0.5
        return Ifr(2 * (1 - S_)) * float(e) - s.I_bk * s.PiI(y)

    # ---------------------------------------------------------- box fields
    def _Yw(s, Plo, Phi, Mlo, Mhi):
        xlo = np.maximum(-1.6, Mlo - 0.4); xhi = np.minimum(1.6, Mhi + 0.4)
        xlo = np.maximum(_dn(xlo - 1e-15), -1.6); xhi = np.minimum(_up(xhi + 1e-15), 1.6)
        return _dn(0.5 * _dn(Plo + xlo)), _up(0.5 * _up(Phi + xhi))
    def boxes(s, Plo, Phi, Mlo, Mhi, centred_Ap=False, centred_D=True):
        """D, D_p, A_p (= -d_p Delta), D_m on the (p,m) boxes; arrays."""
        Plo, Phi, Mlo, Mhi = [np.asarray(x, float) for x in np.broadcast_arrays(Plo, Phi, Mlo, Mhi)]
        ylo, yhi = s._Yw(Plo, Phi, Mlo, Mhi)
        H1 = s.h1I.range(ylo, yhi); H2 = s.h2I.range(ylo, yhi)
        sr = s.I_s * s.I_rho
        D = s.I_s + s.I_bk * sr * (s.I_psi + H1)
        Dp = s.I_bk * sr * s.I_rho * H2
        Ap = s.I_bk * s.I_rho * (s.I_psi + H1)
        Dm = s.Dm_box(Plo, Phi, Mlo, Mhi, H1, H2)
        if centred_D:
            # D = s + (beta/kappa)(psi rho s + W1), W1 = d/dm E[h|m]; mean-value form around the box centre:
            # d/dm W1 = D_m/(beta/kappa) (Dm_box), d/dp W1 = rho d/dm E[h'|m] in s rho^2 hull h''
            pc = 0.5 * (Plo + Phi); mc = 0.5 * (Mlo + Mhi)
            W1c = s.W1(pc, mc)
            dp = IA(_dn(Plo - pc), _up(Phi - pc)); dm = IA(_dn(Mlo - mc), _up(Mhi - mc))
            D2 = s.I_s + s.I_bk * (s.I_psi * sr + W1c + H2 * sr * s.I_rho * dp) + Dm * dm
            D = IA(np.maximum(D.lo, D2.lo), np.minimum(D.hi, D2.hi))
        if centred_Ap:
            # A_p = (beta/kappa) rho (psi + E[h'(rho(p+e))|m]); mean-value form around the box centre:
            # d/dm E[h'|m] in s rho hull h'' (Lemma 2(c)), d/dp E[h'|m] = rho E[h''|m] in rho hull h''
            pc = 0.5 * (Plo + Phi); mc = 0.5 * (Mlo + Mhi)
            Wc = s.W0(pc, mc, s.h1I, s.h1bound)
            dp = IA(_dn(Plo - pc), _up(Phi - pc)); dm = IA(_dn(Mlo - mc), _up(Mhi - mc))
            Ec = Wc + H2 * sr * dm + H2 * s.I_rho * dp
            Ap2 = s.I_bk * s.I_rho * (s.I_psi + Ec)
            Ap = IA(np.maximum(Ap.lo, Ap2.lo), np.minimum(Ap.hi, Ap2.hi))
        return D, Dp, Ap, Dm
    def Dm_box(s, Plo, Phi, Mlo, Mhi, H1, H2):
        """D_m = (beta/kappa) d^2/dm^2 E[h(rho(p+e))|m] on boxes.
        edge (|m| >= 6/5): in (2/3) rho^2 hull h''.  interior: with G = h(rho(p+.)) - l (any linear l, which
        does not change d^2/dm^2 E), g = G' in [gl, gh] on the window,
          E'' = [G'_b f_b - G'_a f_a + (G_b - E) f'_b - (G_a - E) f'_a - 2 E' (f_b - f_a)] / Z,
          G_b - E in (b - s m)[gl,gh], G_a - E in (a - s m)[gl,gh], E' in s [gl,gh]."""
        e_ = s.I_bk * ((Ifr(Fr(2, 3)) * 0.25) * H2)                         # edge bound
        res_lo = e_.lo.copy(); res_hi = e_.hi.copy()
        inter = (Mlo < 1.2) & (Mhi > -1.2)
        if inter.any():
            ii = np.where(inter)[0]
            Ml = np.maximum(Mlo[ii], -1.2); Mh = np.minimum(Mhi[ii], 1.2)
            Mb = IA(Ml, Mh); a = Mb - Ifr(NH); b = Mb + Ifr(NH)
            g = H1[ii] * s.I_rho
            gc = 0.5 * (g.lo + g.hi); g = IA(_dn(g.lo - gc), _up(g.hi - gc))  # G - gc*x has slopes in g
            Pb_ = IA(Plo[ii], Phi[ii])
            ya = (Pb_ + a) * 0.5; yb = (Pb_ + b) * 0.5
            Ga1 = s.h1I.range(ya.lo, ya.hi) * s.I_rho - gc; Gb1 = s.h1I.range(yb.lo, yb.hi) * s.I_rho - gc
            fa = s.feI.range(a.lo, a.hi); fb = s.feI.range(b.lo, b.hi)
            f1a = s.fe1I.range(a.lo, a.hi); f1b = s.fe1I.range(b.lo, b.hi)
            Z = IA(_dn(s.FeI(IA(b.lo, b.lo)).lo - s.FeI(IA(a.hi, a.hi)).hi), _up(s.FeI(IA(b.hi, b.hi)).hi - s.FeI(IA(a.lo, a.lo)).lo))
            sm = s.I_s * Mb
            bms = b - sm; bms = IA(np.maximum(bms.lo, 0.0), bms.hi)
            ams = a - sm; ams = IA(ams.lo, np.minimum(ams.hi, 0.0))
            num = Gb1 * fb - Ga1 * fa + bms * g * f1b - ams * g * f1a - (s.I_s * g) * (fb - fa) * 2.0
            r = s.I_bk * (num / Z)
            straddle = (Mhi[ii] > 1.2) | (Mlo[ii] < -1.2)
            res_lo[ii] = np.where(straddle, np.minimum(r.lo, e_.lo[ii]), r.lo)
            res_hi[ii] = np.where(straddle, np.maximum(r.hi, e_.hi[ii]), r.hi)
        return IA(res_lo, res_hi)

    # ---------------------------------------------------------- f_z moments on steps [a,b]
    def moments(s, a, b):
        """I0 = int_a^b f_z, I1 = int_a^b (m-a) f_z, J1 = int_a^b (b-m) f_z (a,b float arrays, a <= b)."""
        A = IA(a, a); B = IA(b, b)
        Z1a = s.Z1I(A); Z1b = s.Z1I(B); Z2a = s.Z2I(A); Z2b = s.Z2I(B)
        I0 = Z1b - Z1a; L = B - A
        I1 = L * Z1b - (Z2b - Z2a)
        J1 = L * I0 - I1
        nn = lambda X: IA(np.maximum(X.lo, 0.0), np.maximum(X.hi, 0.0))
        return nn(I0), nn(I1), nn(J1)

    # ---------------------------------------------------------- certain part (towers)
    def _tower(s, F, k, args_list, coefs):
        acc = None
        for arg, c in zip(args_list, coefs):
            t = F(arg) * Ifr(c)
            acc = t if acc is None else acc + t
        return acc * Ifr(RHO ** (-k))
    def A1(s, p, k_anti=-4):
        """A h (k_anti=-4) or A h' (k_anti=-3) at points p."""
        p = np.asarray(p, float).ravel(); P = IA(p, p)
        F = s.twI[k_anti]
        args = [(P + Ifr(x)) * 0.5 for x in s.xij]
        return s._tower(F, 4, args, s.cj)
    def A2(s, p, k_anti=-8):
        """A^2 h (k_anti=-8) or A^2 h' (k_anti=-7) at points p."""
        p = np.asarray(p, float).ravel(); P = IA(p, p)
        F = s.twI[k_anti]; args = []; co = []
        for i, xi in enumerate(s.xij):
            for j, xj in enumerate(s.xij):
                args.append((P + Ifr(xi)) * 0.25 + Ifr(xj) * 0.5); co.append(s.cj[i] * s.cj[j])
        return s._tower(F, 12, args, co)
    def Pi_c(s, p):
        p = np.asarray(p, float).ravel()
        return s.lin_c * IA(p, p) + s.I_A1 * s.A1(p) - s.I_beta * s.A2(p)
    def Pi_c_prime(s, Plo, Phi):
        """enclosure of Pi_c'(p) for p in [Plo, Phi]: centred at the midpoint, A h'' and A^2 h'' in hull h''."""
        pc = 0.5 * (Plo + Phi); d = IA(_dn(Plo - pc), _up(Phi - pc))
        H2 = s.h2I.range(np.array([-1.6]), np.array([1.6]))[0]
        a1 = s.A1(pc, -3) + d * H2 * 0.5; a2 = s.A2(pc, -7) + d * H2 * 0.25
        return s.lin_c + s.I_A1 * s.I_rho * a1 - s.I_beta * Ifr(RHO ** 2) * a2


# ------------------------------------------------------------------ Phi and friends (a = 1)
def Phi_pt(l, D):
    """Phi(lambda, D) in IA for IA lambda > 1/2 (natural)."""
    x = l * 2.0 - 1.0
    return D * (1.0 - l) / x - l * (1.0 - D)
def Phi_box(L, D):
    """range of Phi over lambda in L (IA, lo > 1/2), D in D (IA): Phi decreasing in lambda, increasing in D."""
    hi = Phi_pt(IA(L.lo, L.lo), IA(D.hi, D.hi)).hi
    lo = Phi_pt(IA(L.hi, L.hi), IA(D.lo, D.lo)).lo
    return IA(lo, hi)
def lamstar(D):
    """lambda*(D) (increasing in D): IA enclosure from the endpoints."""
    def f(d):
        d = IA(d, d)
        return (1.0 - d * 2.0 + (1.0 + d * 4.0 - d * d * 4.0).sqrt()) / ((1.0 - d) * 4.0)
    return IA(f(D.lo).lo, f(D.hi).hi)
def Phif(l, D): return D * (1 - l) / (2 * l - 1) - l * (1 - D)
