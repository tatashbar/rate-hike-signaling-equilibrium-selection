"""b1_selftest <f>: independent float checks of the b1 enclosures (they test the code, they are not part of the proof).
  1. exact spline  vs the float CubicSpline of gapmodel (paper units)
  2. W0 = E[h(rho(p+e))|m] enclosures vs scipy adaptive quadrature at random (p, m), interior and edge
  3. towers A h, A h', A^2 h vs float Gauss-Legendre quadrature (nested for A^2)
  4. box fields D, D_p, A_p, D_m vs finite differences of W0 at points inside the boxes
  5. lambda: band (through-zero) and Lemma P (anchored) enclosures vs the float paths of gapmodel
  6. Pi_u' cell enclosures vs central differences of the float Pi_u of gapmodel (refined grids)
Writes b1_selftest_<f>.out.
"""
import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
f = sys.argv[1] if len(sys.argv) > 1 else '0.4'
sys.argv = ['b1_run.py', f, '40', '1000']
import numpy as np
from fractions import Fraction as Fr
from scipy.integrate import quad
import b1_run as R
import gapmodel as GM
M = R.M; IA = R.IA
OUT = os.path.join(HERE, 'b1_selftest_%s.out' % f)
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
rng = np.random.default_rng(1)
fails = 0
def check(name, ok, info=''):
    global fails
    if not ok: fails += 1
    pr('  [%s] %s %s' % ('ok' if ok else 'FAIL', name, info))

pr('b1_selftest f=%s' % f)
# 1
G = GM.GapModel(0.8, 0.5, 1.0, M.q_float, 4, 1, Nh=41, Nm=1601, npath=1800, gl_order=8); sp = G.spline(M.vh)
yy = np.linspace(-1.6, 1.6, 401)
d = max(abs(float(M.Pi(Fr(float(y)))) - 2 * sp(y / 2)) for y in yy)
check('1 exact spline = float spline', d < 1e-15, 'max diff %.1e' % d)

# 2
hf = lambda y: float(M.h(Fr(float(y))))
fef = lambda x: float(M.fe(Fr(float(x))))
def W0ref(p, m):
    kn = [2 * (-1.6 + i / 25) - p for i in range(81)] + [-1.6, -0.8, 0.0, 0.8, 1.6]
    if abs(m) <= 1.2:
        a, b = m - 0.4, m + 0.4
        pts = sorted(set([a, b] + [k for k in kn if a < k < b]))
        N = sum(quad(lambda x: hf(0.5 * (p + x)) * fef(x), u, v, epsabs=1e-22, epsrel=1e-13)[0] for u, v in zip(pts[:-1], pts[1:]))
        return N / float(M.Fe(Fr(b)) - M.Fe(Fr(a)))
    L = 2 - abs(m); sg = 1 if m > 0 else -1
    lo, hi = 1.6 - L, 1.6
    pts = sorted(set([lo, hi] + [sg * k for k in kn if lo < sg * k < hi]))
    return sum(quad(lambda x: hf(0.5 * (p + sg * x)) * 4 * ((1.6 - x) / L) ** 3 / L, u, v, epsabs=1e-22, epsrel=1e-13)[0] for u, v in zip(pts[:-1], pts[1:]))
P = rng.uniform(-1.6, 1.6, 60); Mm = np.concatenate([rng.uniform(-1.2, 1.2, 30), rng.uniform(1.2, 1.999, 15), -rng.uniform(1.2, 1.999, 15)])
E = M.W0(P, Mm); ref = np.array([W0ref(p, m) for p, m in zip(P, Mm)])
tol = 1e-13 * np.maximum(np.abs(ref), M.hbound)
ok = np.all((E.lo - tol <= ref) & (ref <= E.hi + tol))
check('2 W0 contains quadrature (60 points, 30 edge)', ok, 'max |mid-ref| %.1e, max width %.1e, |h| <= %.1e' % (np.abs(E.mid - ref).max(), (E.hi - E.lo).max(), M.hbound))

# 3
xg, wg = np.polynomial.legendre.leggauss(12)
def Aref(F, p, nest=False):
    tot = 0.0
    br = np.unique(np.concatenate([[-1.6, -0.8, 0.0, 0.8, 1.6], [2 * (-1.6 + i / 25) - p for i in range(81)]]))
    br = br[(br >= -1.6) & (br <= 1.6)]                     # pieces split at the knots of h(rho(p+.)) and f_e
    for a, b in zip(br[:-1], br[1:]):
        x = 0.5 * (a + b) + 0.5 * (b - a) * xg
        vals = np.array([F(0.5 * (p + xx)) for xx in x]) if not nest else np.array([Aref(F, 0.5 * (p + xx)) for xx in x])
        tot += 0.5 * (b - a) * np.sum(wg * vals * np.array([fef(xx) for xx in x]))
    return tot
for p in (0.0, 0.37, 1.55):
    a1 = M.A1(np.array([p])); r1 = Aref(hf, p)
    a1d = M.A1(np.array([p]), -3); r1d = Aref(lambda y: float(M.h1(Fr(float(y)))), p)
    t1_, t2_ = 1e-12 * abs(r1) + 1e-20, 1e-12 * abs(r1d) + 1e-20          # float reference: ~1e-13 relative
    check('3 A h, A h\' at p=%.2f (float GL reference, rel. tol 1e-12)' % p, (a1.lo[0] - t1_ <= r1 <= a1.hi[0] + t1_) and (a1d.lo[0] - t2_ <= r1d <= a1d.hi[0] + t2_),
          'A h: ref-mid %.1e, width %.1e;  A h\': ref-mid %.1e, width %.1e' % (r1 - a1.mid[0], a1.hi[0] - a1.lo[0], r1d - a1d.mid[0], a1d.hi[0] - a1d.lo[0]))
# A^2 h: nested quadrature on a coarser rule (float, ~1e-12 relative)
xg, wg = np.polynomial.legendre.leggauss(6)
for p in (0.37, 1.55):
    a2 = M.A2(np.array([p]))
    inner = lambda u: Aref(hf, u)
    tot = 0.0
    for a, b in zip(np.arange(-1.6, 1.6, 0.2), np.arange(-1.4, 1.6001, 0.2)):
        x = 0.5 * (a + b) + 0.5 * (b - a) * xg
        tot += 0.5 * (b - a) * np.sum(wg * np.array([M.A1(np.array([0.5 * (p + xx)])).mid[0] for xx in x]) * np.array([fef(xx) for xx in x]))
    check('3 A^2 h at p=%.2f (nested float quadrature, A h inner exact)' % p, abs(tot - a2.mid[0]) < 1e-12 * max(1e-6, abs(tot)) + 1e-17,
          '%.6e vs [%.6e,%.6e]' % (tot, a2.lo[0], a2.hi[0]))

# 4 boxes vs finite differences of W0
nb = 40
Pl = rng.uniform(0, 1.55, nb); Ph = Pl + 0.01; Ml = rng.uniform(-1.99, 1.97, nb); Mh = Ml + 0.002
D, Dp, Ap, Dm = M.boxes(Pl, Ph, Ml, Mh, centred_Ap=True)
bk = float(Fr(99, 10)); s = 0.8; rho = 0.5; psi = float(M.psi)
okD = okDp = okAp = okDm = True; worst = [0, 0, 0, 0]
for i in range(nb):
    for _ in range(3):
        p = rng.uniform(Pl[i], Ph[i]); m = rng.uniform(Ml[i] + 2e-4, Mh[i] - 2e-4)
        hm = 1e-4; hp = 1e-4
        W = lambda pp, mm: M.W0(np.array([pp]), np.array([mm])).mid[0]
        Em = (W(p, m + hm) - W(p, m - hm)) / (2 * hm)
        Emm = (W(p, m + hm) - 2 * W(p, m) + W(p, m - hm)) / hm ** 2
        Epm = (W(p + hp, m + hm) - W(p + hp, m - hm) - W(p - hp, m + hm) + W(p - hp, m - hm)) / (4 * hp * hm)
        Ep = (W(p + hp, m) - W(p - hp, m)) / (2 * hp)
        Dv = s + bk * (psi * rho * s + Em); Dmv = bk * Emm; Dpv = bk * Epm; Apv = bk * rho * psi + bk * Ep
        t = 1e-9
        okD &= D.lo[i] - t <= Dv <= D.hi[i] + t; okDm &= Dm.lo[i] - 1e-6 <= Dmv <= Dm.hi[i] + 1e-6
        okDp &= Dp.lo[i] - 1e-6 <= Dpv <= Dp.hi[i] + 1e-6; okAp &= Ap.lo[i] - t <= Apv <= Ap.hi[i] + t
check('4 D box (Lemma 2(c)) contains FD values', okD, 'max width %.1e' % (D.hi - D.lo).max())
check('4 A_p box (centred) contains FD values', okAp, 'max width %.1e' % (Ap.hi - Ap.lo).max())
check('4 D_p box contains FD values (tol 1e-6)', okDp, 'max |D_p| %.1e' % R.absmax(Dp).max())
check('4 D_m box contains FD values (tol 1e-6)', okDm, 'max |D_m| %.1e' % R.absmax(Dm).max())

# 5 lambda enclosures vs gapmodel float paths
Gp = GM.GapModel(0.8, 0.5, 1.0, M.q_float, 4, 1, Nh=41, Nm=1601, npath=3000, gl_order=8)
spp = Gp.spline(M.vh)
for p in ([0.0, 0.28, 0.72, 1.0, 1.6]):
    Pu, dg = Gp.Pi_u(spp, np.array([p / 2]), diag=True)
    if R.ps_lo is None or p < R.ps_lo:
        _, _, info = R.tz_box(p, p, False); Lam = info['Lam']
        ok = True; mx = 0.0
        for nm in ('U', 'D'):
            Mn, lam, _ = dg['paths'][nm]; mm = 2 * Mn[:, 0]; ll = lam[:, 0]
            j = np.clip(np.searchsorted(R.mg, mm) - 1, 0, R.Ns - 1)
            sel = np.abs(mm) < 1.999
            ok &= np.all((Lam.lo[j][sel] - 2e-8 <= ll[sel]) & (ll[sel] <= Lam.hi[j][sel] + 2e-8))
            mx = max(mx, float(np.max(Lam.hi[j][sel] - Lam.lo[j][sel])))
        check('5 tz band contains float path at p=%.2f' % p, ok, 'band width <= %.1e' % mx)
    else:
        tr = []
        R.an_boxes([p], [p], False, trace=tr)
        jj = np.array([t[0] for t in tr]); lo = np.array([t[1][0] for t in tr]); hi = np.array([t[2][0] for t in tr])
        Lo = np.empty(R.Ns); Hi = np.empty(R.Ns); Lo[jj] = lo; Hi[jj] = hi
        Mn, lam, _ = dg['paths']['D']; mm = 2 * Mn[:, 0]; ll = lam[:, 0]
        j = np.clip(np.searchsorted(R.mg, mm) - 1, 0, R.Ns - 1); sel = (mm < 1.99) & (mm > -1.999)
        dev = np.maximum(Lo[j] - ll, ll - Hi[j])[sel]
        check('5 Lemma P anchored contains float path at p=%.2f' % p, np.all(dev <= 1e-6), 'max excess %.1e (float path error ~1e-7); width in bulk |m|<1: %.1e' %
              (dev.max(), np.max((Hi[j] - Lo[j])[np.abs(mm) < 1])))

# 6 Pi_u' enclosures vs central differences of the float Pi_u
hfd = 2e-3
cells = [(0.2, 0.24, 'tz'), (0.6, 0.64, 'tz'), (1.0, 1.04, 'an'), (1.56, 1.6, 'an')]
cells = [c for c in cells if (c[2] == 'tz') == (c[1] <= R.ps_lo)]
if R.ps_lo is not None:
    k = int(np.floor(R.ps_lo / 0.04)); cells += [(R.pk[k], R.ps_hi, 'tz'), (R.ps_lo, R.pk[k + 1], 'an')]
for a, b, kd in cells:
    if kd == 'tz': _, der, _ = R.tz_box(a, b, True)
    else: _, der, _ = R.an_boxes([a], [b], True); der = der[0]
    pts = np.linspace(a + hfd, b - hfd, 3) if b - a > 3 * hfd else np.array([0.5 * (a + b)])
    vals = []
    for p in pts:
        if kd == 'tz' and p + hfd >= R.ps_lo: continue
        if kd == 'an' and p - hfd <= R.ps_hi: continue
        Pu = 2 * Gp.Pi_u(spp, np.array([p - hfd, p + hfd]) / 2); vals.append((Pu[1] - Pu[0]) / (2 * hfd))
    if not vals: check('6 Pi_u\' cell [%.4f,%.4f] %s' % (a, b, kd), True, '(no interior FD point; enclosure [%.6e, %.6e])' % (float(der.lo), float(der.hi))); continue
    vals = np.array(vals); tol = 2e-7
    check('6 Pi_u\' cell [%.4f,%.4f] %s contains float FD' % (a, b, kd), np.all((float(der.lo) - tol <= vals) & (vals <= float(der.hi) + tol)),
          'FD %s in [%.8e, %.8e]' % (np.array2string(vals, precision=9), float(der.lo), float(der.hi)))
pr('\n%d failure(s)' % fails)
open(OUT, 'w').write('\n'.join(LOG) + '\n')
