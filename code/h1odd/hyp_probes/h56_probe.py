"""(H5) L_s, L_1 and (H6) c_0, c_1, b and the (H6) sum, in floating point, at u = u_N + v for a list of perturbations v,
most of them at an edge of U (norm, X slope, Pi slope variation, or several at once); a few OUTSIDE U, labelled, to see
the smoothing constant at Pi slopes that U does not allow. Nothing is uniform over U and nothing is an enclosure.
For each probe (u = u_N + v, PL on the union of nodes):
  M_c   = Lip(T(u) - T(u_N))_c, c = Pi, X  = max over a fine grid (6000 pts) of |d/dp(T(u)-T(u_N))_c|; the certain part's
          derivative is exact there; the uninformed part's derivative is a central difference (step 1e-5) on the grid
          p = k/93 (contains the 32 nodes), interpolated linearly. A lower estimate of the sup.
  ||v||_w, ell(v) = max(Lip v_Pi/s_Pi, Lip v_X/s_X), membership of U (exact for PL).
  TV(T(u)_Pi')  over the same fine grid (lower estimate);  TV(u_Pi') exact.
  B(T(u)-u) = (I-B_N)^{-1} P J_0 (T(u)-u): T(u)-u_N sampled at 128 nodes, v exact on its own nodes; its cell slopes and
          the TV of its Pi slope (PL on V_N, exact given z).
Odd probes are evaluated on p > 0 and extended by oddness; non-odd probes on both sides.
Summary: L_s needed for L_1 = 0.8 and for L_1 = 0.05; L_1 needed for L_s = 10; "alone" ratios; c_1 increments;
c_0 for the measured c_1; the (H6) sum and its margin at every probe in U.
Usage: python3 -I h56_probe.py [quick]   -> h56_probe.json, stdout (tee to h56_probe.log)"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mp
from scipy.optimize import brentq
import hyplib as H
from hyplib import q, R_U, S_P, S_X, UPS, W
HFD = 1e-5; NG = 93
y32, P32, X32 = H.uN()

def tv_u(yv, vP): yu, Pu = H.merge(y32, P32, yv, vP); return H.tvslope(yu, Pu)
def scale_tv(yv, f, target=UPS*(1-1e-6)):
    a = brentq(lambda a: tv_u(yv, a*f)-target, 0.0, 1.0, xtol=1e-16); return a*f
def kinkpair(y0, n=None):
    """odd PL v with v' = 1(|y|<y0) - y0 (mean 0 on [-1,1], v(+-1)=0), unit slope jumps at +-y0."""
    yv = np.array([-1, -y0, y0, 1.0]); vp = lambda t: np.where(abs(t) < y0, 1-y0, -y0)
    v = np.array([-(1-y0)*y0+y0*(1-y0), -(1-y0)*y0, (1-y0)*y0, (1-y0)*y0-y0*(1-y0)]); return yv, v
def zigzag(slope, amp, odd=True):
    L = 4*amp/slope; k = np.arange(0, int(np.floor(1/(L/4)))+1)*(L/4); k = k[k < 1]
    vals = amp*np.sin(np.pi/2*np.arange(len(k)))   # 0, A, 0, -A, ...
    yv = np.r_[k, 1.0]; v = np.r_[vals, np.interp(1.0, [k[-1], k[-1]+L/4], [vals[-1], amp*np.sin(np.pi/2*len(k))])]
    return np.r_[-yv[:0:-1], yv], np.r_[-v[:0:-1], v]
def kinkm(m, a=1.0):
    yn = np.linspace(-1, 1, 8*m+1); b = np.floor(np.abs(yn)*m).clip(0, m-1); sl = a*np.where(b % 2 == 0, 1.0, -1.0)
    v = np.zeros_like(yn); i0 = len(yn)//2
    for i in range(i0+1, len(yn)): v[i] = v[i-1]+sl[i]*(yn[i]-yn[i-1])
    v[:i0] = -v[len(yn)-1:i0:-1]; return yn, v - 0.0

def probes():
    yl = np.array([-1.0, 1.0]); lin = np.array([-1.0, 1.0]); Z = np.zeros(2)
    A = R_U/W; tau = A/S_X
    yc = np.array([-1, -tau, tau, 1.0]); clip = np.array([-A, -A, A, A])
    ys, saw = zigzag(S_X, A)
    L = []
    L.append(('Pi lin +r p', True, (yl, R_U*lin), (yl, Z)))
    L.append(('Pi lin -r p', True, (yl, -R_U*lin), (yl, Z)))
    L.append(('X lin (r/w) p', True, (yl, Z), (yl, A*lin)))
    L.append(('X clip-sign, slope s_X [edge: norm+X slope]', True, (yl, Z), (yc, clip)))
    L.append(('X sawtooth amp r/w slope s_X [edge: norm+X slope]', True, (yl, Z), (ys, saw)))
    L.append(('Pi +r p & X clip [edge: norm+X slope]', True, (yl, R_U*lin), (yc, clip)))
    L.append(('Pi -r p & X clip [edge: norm+X slope]', True, (yl, -R_U*lin), (yc, clip)))
    L.append(('Pi +r p & X sawtooth [edge: norm+X slope]', True, (yl, R_U*lin), (ys, saw)))
    ysn = np.linspace(-1, 1, 249)
    L.append(('Pi sin(pi p) [edge: TV]', True, (ysn, scale_tv(ysn, np.sin(np.pi*ysn))), (yl, Z)))
    yk, vk = kinkpair(0.5); L.append(('Pi kink pair +-0.5 (+) [edge: TV]', True, (yk, scale_tv(yk, vk)), (yl, Z)))
    L.append(('Pi kink pair +-0.5 (-) [edge: TV]', True, (yk, scale_tv(yk, -vk)), (yl, Z)))
    yk2, vk2 = kinkpair(0.25); L.append(('Pi kink pair +-0.25 [edge: TV]', True, (yk2, scale_tv(yk2, vk2)), (yl, Z)))
    ym, vm = kinkm(4); L.append(('Pi zigzag m=4 [edge: TV]', True, (ym, scale_tv(ym, vm)), (yl, Z)))
    # corner: norm (Pi part) + TV + X slope and norm
    vkc = scale_tv(yk, vk); ycn, vcn = H.merge(yk, vkc, yl, 0*yl)
    def corner(c):
        yy, vv = H.merge(yk, vkc*(1-1e-3), yl, c*lin); return vv
    c = brentq(lambda c: np.abs(corner(c)).max()-R_U, 0, R_U)
    yy, vv = H.merge(yk, vkc*(1-1e-3), yl, c*lin)
    L.append(('corner: Pi lin+kink pair & X sawtooth [edge: norm+TV+X slope]', True, (yy, vv), (ys, saw)))
    # outside U
    yz, vz = zigzag(S_P, R_U); L.append(('OUTSIDE U (TV): Pi zigzag slope s_Pi amp r', True, (yz, vz), (yl, Z)))
    L.append(('OUTSIDE U (TV): Pi kink pair +-0.5, TV = 10 Ups', True, (yk, scale_tv(yk, vk, 10*UPS)), (yl, Z)))
    L.append(('OUTSIDE U (TV): Pi r sin(pi p)', True, (ysn, R_U*np.sin(np.pi*ysn)), (yl, Z)))
    # non-odd
    L.append(('Pi const +r (even)', False, (yl, R_U*np.ones(2)), (yl, Z)))
    ya = np.array([-1, 0, 1.0]); va = np.array([0.5, -0.5, 0.5])
    L.append(('Pi |p| kink (even) [edge: TV]', False, (ya, scale_tv(ya, va)), (yl, Z)))
    L.append(('X const r/w (even)', False, (yl, Z), (yl, A*np.ones(2))))
    return L

def evaluate(pool, bop, yvP, vP, yvX, vX, odd, base=None):
    yP, PP = H.merge(y32, P32, yvP, vP); yX, XX = H.merge(y32, X32, yvX, vX)
    pg = np.r_[np.arange(1, NG)/NG, 1-2*HFD]
    if not odd: pg = np.r_[-pg[::-1], pg]
    pts = np.r_[pg-HFD, pg+HFD]
    x128 = np.linspace(-1, 1, 128); pv = x128[x128 > 0] if odd else x128
    a, b, kinds = H.stage_many(pool, np.r_[pts, pv], yP, PP)
    ng = len(pg); sdP = (a[ng:2*ng]-a[:ng])/(2*HFD); sdX = (b[ng:2*ng]-b[:ng])/(2*HFD)
    Pu = a[2*ng:]; Xu = b[2*ng:]
    if odd: Pu = np.r_[-Pu[::-1], Pu]; Xu = np.r_[-Xu[::-1], Xu]
    pf = np.linspace(pg[0], pg[-1], 6000) if odd else np.r_[np.linspace(pg[0], -pg[ng//2], 3000), np.linspace(pg[ng//2], pg[-1], 3000)]
    pf = np.unique(np.r_[pf, pg])
    cd = np.array([H.certain_d(p, yP, PP, yX, XX) for p in pf])
    gP = q*cd[:, 0]+(1-q)*np.interp(pf, pg, sdP); gX = q*cd[:, 1]+(1-q)*np.interp(pf, pg, sdX)
    cert = np.array([H.certain(p, yP, PP, yX, XX) for p in x128])
    TP = q*cert[:, 0]+(1-q)*Pu; TX = q*cert[:, 1]+(1-q)*Xu
    gT = np.r_[TP-np.interp(x128, y32, P32), TX-np.interp(x128, y32, X32)]
    # P J_0 v with v exact: Pi part on its nodes, X part on its nodes
    zv = bop.K@(bop.PJ0(yvP, vP, 0*vP)) + bop.K@(bop.PJ0(yvX, 0*vX, vX))
    z = bop.K@(bop.PJ0(x128, gT[:128], gT[128:])) - zv
    h64 = bop.x64[1]-bop.x64[0]; sz = np.diff(z[:64])/h64; szX = np.diff(z[64:])/h64
    tvT = float(np.abs(np.diff(gP)).sum())*(2 if odd else 1)
    return dict(pf=pf, gP=gP, gX=gX, kinds=kinds, TV_T_Pi_prime=tvT, B_Lip_Pi=float(abs(sz).max()), B_Lip_X=float(abs(szX).max()),
                B_TV_Pi_prime=float(abs(np.diff(sz)).sum()), B_normw=float(max(abs(z[:64]).max(), W*abs(z[64:]).max())))

if __name__ == '__main__':
    t0 = time.time(); bop = H.Bop(); L = probes()
    if len(sys.argv) > 1 and sys.argv[1] == 'quick': L = L[:2]
    out = []
    with mp.Pool(4) as pool:
        b_odd = evaluate(pool, bop, np.array([-1., 1.]), np.zeros(2), np.array([-1., 1.]), np.zeros(2), True)
        b_full = evaluate(pool, bop, np.array([-1., 1.]), np.zeros(2), np.array([-1., 1.]), np.zeros(2), False)
        tvu0 = H.tvslope(y32, P32)
        base = dict(TV_uN_Pi_prime=tvu0, TV_TuN_Pi_prime_odd_grid=b_odd['TV_T_Pi_prime'], TV_TuN_Pi_prime_full_grid=b_full['TV_T_Pi_prime'],
                    B_delta=dict(Lip_Pi=b_odd['B_Lip_Pi'], Lip_X=b_odd['B_Lip_X'], TV_Pi_prime=b_odd['B_TV_Pi_prime']),
                    H6_sum_at_uN=b_odd['TV_T_Pi_prime']+b_odd['B_TV_Pi_prime'], secs=time.time()-t0)
        print(json.dumps(dict(base=base)), flush=True)
        for name, odd, (yvP, vP), (yvX, vX) in L:
            t1 = time.time(); bb = b_odd if odd else b_full
            m = H.inU(yvP, vP, yvX, vX, y32, P32)
            e = evaluate(pool, bop, yvP, vP, yvX, vX, odd)
            assert np.allclose(e['pf'], bb['pf'])
            MP = float(abs(e['gP']-bb['gP']).max()); MX = float(abs(e['gX']-bb['gX']).max())
            nv, ell = m['norm_w'], m['ell']
            o = dict(probe=name, odd=odd, **m, M_Pi=MP, M_X=MX,
                     Ls_alone=max(MP, MX)/nv, L1_alone=(max(MP/(S_P*ell), MX/(S_X*ell)) if ell > 0 else None),
                     Ls_needed_at_L1_0p8=max(0.0, (MP-0.8*S_P*ell)/nv, (MX-0.8*S_X*ell)/nv),
                     Ls_needed_at_L1_0p05=max(0.0, (MP-0.05*S_P*ell)/nv, (MX-0.05*S_X*ell)/nv),
                     L1_needed_at_Ls_10=(max(0.0, (MP-10*nv)/(S_P*ell), (MX-10*nv)/(S_X*ell)) if ell > 0 else (0.0 if max(MP, MX) <= 10*nv else float('inf'))),
                     H5_bound_at_thresholds=dict(Pi=10*nv+0.8*S_P*ell, X=10*nv+0.8*S_X*ell),
                     TV_T_Pi_prime=e['TV_T_Pi_prime'], dTV_T=e['TV_T_Pi_prime']-bb['TV_T_Pi_prime'], dTV_u=m['TV_uPi_prime']-tvu0,
                     c1_increment=((e['TV_T_Pi_prime']-bb['TV_T_Pi_prime'])/(m['TV_uPi_prime']-tvu0) if abs(m['TV_uPi_prime']-tvu0) > 1e-7 else None),
                     ratio_TVT_over_TVu=e['TV_T_Pi_prime']/m['TV_uPi_prime'],
                     B_Lip_Pi=e['B_Lip_Pi'], B_Lip_X=e['B_Lip_X'], B_TV_Pi_prime=e['B_TV_Pi_prime'], B_normw=e['B_normw'],
                     H6_sum=e['TV_T_Pi_prime']+e['B_TV_Pi_prime'], H6_margin=UPS/(e['TV_T_Pi_prime']+e['B_TV_Pi_prime']),
                     kinds_change=(e['kinds'] != bb['kinds']), secs=time.time()-t1)
            out.append(o); print(json.dumps(o), flush=True)
    inU = [o for o in out if o['in_U']]
    c1s = [o['c1_increment'] for o in inU if o['c1_increment'] is not None]
    c1m = max(c1s) if c1s else None
    summ = dict(n_probes=len(out), n_in_U=len(inU),
                Ls_needed_at_L1_0p8=max(o['Ls_needed_at_L1_0p8'] for o in inU), Ls_needed_at_L1_0p05=max(o['Ls_needed_at_L1_0p05'] for o in inU),
                L1_needed_at_Ls_10=max(o['L1_needed_at_Ls_10'] for o in inU), Ls_alone_max=max(o['Ls_alone'] for o in inU),
                L1_alone_max_inU=max([o['L1_alone'] for o in inU if o['L1_alone'] is not None]),
                L1_alone_outside=[(o['probe'], o['L1_alone']) for o in out if not o['in_U']],
                H5_ratio_to_threshold_bound_max=max(max(o['M_Pi']/o['H5_bound_at_thresholds']['Pi'], o['M_X']/o['H5_bound_at_thresholds']['X']) for o in inU),
                c1_increment_max_inU=c1m, c1_increment_outside=[(o['probe'], o['c1_increment']) for o in out if not o['in_U']],
                c0_for_c1max=(max(o['TV_T_Pi_prime']-c1m*o['TV_uPi_prime'] for o in inU+[dict(TV_T_Pi_prime=base['TV_TuN_Pi_prime_full_grid'], TV_uPi_prime=tvu0)]) if c1m is not None else None),
                b_max_probes=max(o['B_TV_Pi_prime'] for o in inU), B_Lip_Pi_max=max(o['B_Lip_Pi'] for o in inU), B_Lip_X_max=max(o['B_Lip_X'] for o in inU),
                H6_sum_max_inU=max(o['H6_sum'] for o in inU), H6_margin_min_inU=min(o['H6_margin'] for o in inU), secs=time.time()-t0)
    print(json.dumps(dict(summary=summ), indent=1), flush=True)
    json.dump(dict(base=base, summary=summ, probes=out), open(os.path.join(H.HERE, 'h56_probe%s.json' % ('_quick' if len(L) == 2 else '')), 'w'), indent=1)
