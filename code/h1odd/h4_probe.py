"""(H4) Z2 in floating point, by symmetric second differences of the continuous map T at u_N:
   Z2_est(v) = ||T(u_N+v) + T(u_N-v) - 2 T(u_N)||_w / ||v||_w^2      (w = 1/4; sup over the 64 nodes of V_N)
(H4) for +-v implies ||T(u+v)+T(u-v)-2T(u)||_w <= Z2 ||v||_w^2, so each Z2_est is a float LOWER estimate of Z2 at u_N,
along one direction; nothing here is uniform over U. u_N = exactly odd 32/40 certified centre (Theorem H).
Directions (Pi component unless noted), each scaled so ||v||_w = a:
  lin  v_Pi = a p           (odd)          const v_Pi = a          (even)
  cub  v_Pi = a p^3         (odd)          sin   v_Pi = a sin(pi p) (odd)
  Xlin v_X  = 4 a p         (X only; T is affine in X, so Z2_est should be ~0)
For each, the script reports whether u_N+v satisfies the slope-variation constraint TV(u_Pi') <= Upsilon_max = 5.86e-4 of U.
Usage: python3 -I h4_probe.py [amplitudes...]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mp
import tmap
W = 0.25; UMAX = 5.86e-4; R_U = 6e-4
def normw(dP, dX): return max(np.abs(dP).max(), W*np.abs(dX).max())
def tvslope(yn, v): s = np.diff(v)/np.diff(yn); return float(np.abs(np.diff(s)).sum())
if __name__ == '__main__':
    amps = [float(a) for a in sys.argv[1:]] or [1e-5, 1e-4, 6e-4]
    t0 = time.time()
    y32, P32, X32 = tmap.uN_odd()
    y125 = np.linspace(-1, 1, 125); P125 = np.interp(y125, y32, P32); X125 = np.interp(y125, y32, X32)   # same functions
    ev = np.linspace(-1, 1, 64)
    dirs = dict(lin=('P', 32, lambda p: p), const=('P', 32, lambda p: np.ones_like(p)), Xlin=('X', 32, lambda p: 4*p),
                cub=('P', 125, lambda p: p**3), sin=('P', 125, lambda p: np.sin(np.pi*p)))
    out = []
    with mp.Pool(3) as pool:
        base = {32: tmap.T(ev, y32, P32, X32, pool), 125: tmap.T(ev, y125, P125, X125, pool)}
        b32, b125 = base[32], base[125]
        print('base T on 32 vs 125 node representation: |dPi| %.2e |dX| %.2e' % (abs(b32[0]-b125[0]).max(), abs(b32[1]-b125[1]).max()), flush=True)
        for name, (comp, nn, fun) in dirs.items():
            yn, Pn, Xn = (y32, P32, X32) if nn == 32 else (y125, P125, X125)
            for a in amps:
                v = a*fun(yn); vP = v if comp == 'P' else 0*v; vX = v if comp == 'X' else 0*v
                Tp = tmap.T(ev, yn, Pn+vP, Xn+vX, pool); Tm = tmap.T(ev, yn, Pn-vP, Xn-vX, pool)
                d2P = Tp[0]+Tm[0]-2*base[nn][0]; d2X = Tp[1]+Tm[1]-2*base[nn][1]
                nv = normw(vP, vX); z = normw(d2P, d2X)/nv**2
                o = dict(dir=name, amp=a, norm_w_v=nv, Z2_est=z, Z2_Pi_part=float(abs(d2P).max()/nv**2), Z2_X_part=float(W*abs(d2X).max()/nv**2),
                         Lip_vPi=float(np.abs(np.diff(vP)/np.diff(yn)).max()), TV_uPi_prime_plus=tvslope(yn, Pn+vP),
                         in_U=bool(nv <= R_U and tvslope(yn, Pn+vP) <= UMAX and tvslope(yn, Pn-vP) <= UMAX), kinds_change=(Tp[2] != base[nn][2] or Tm[2] != base[nn][2]))
                out.append(o); print(json.dumps(o), flush=True)
    print('max Z2_est over all probes: %.3f ; over probes inside U: %s ; %.0fs' % (max(o['Z2_est'] for o in out),
          '%.3f' % max([o['Z2_est'] for o in out if o['in_U']]) if any(o['in_U'] for o in out) else 'none', time.time()-t0), flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'h4_probe.json'), 'w'), indent=1)
