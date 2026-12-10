"""Closed-form sufficient test that the backfiring-core profile is a D1 PBE (Proposition 13 in
A_sorting_beliefs_jumps.md).  Profile: w=u_- z on [z1,z2] (z1<0<z2), jumps at z1,z2 with
w_a+w_b=2 FI_w(z), local-IC branches outside.  Everything used here is exact (no ODE):

 (S) at every rate r of the upper gap (r_a2,r_b2) the jump type z1 is not deleted by D1:
     its weak-gain interval [al,be] lies inside [lo,hi] and meets
     Mx(z1)=[(r-w_a1)/C,(r-w_b1)/C]  (Lemma 7 of the note);
 (T) the point belief z1 deters every type:  L(r,z1,z) >= UB(z) for all z, where
     UB(z)=U(z) on the core and at the jump types (exact) and, on the outer branches,
     UB(z)=L(r_b2,z2,z) (z>z2) or L(r_b1,z1,z) (z<z1), which bound U(z) above by IC.
 and symmetrically on the lower gap with z2.
usage: python3 core_exact.py B C a z1 z2 [lo hi]   (prints margins)
       python3 core_exact.py scan                  (parameter scan)
"""
import sys
import numpy as np


def setup(B, C, a, z1, z2):
    D = B - C
    s = np.sqrt(a * (a + 4 * D * (1 - D)))
    um = ((2 * D + a) - s) / (2 * (1 + a))
    k = (D + a) / (1 + a)
    wa1, wb1 = um * z1, 2 * k * z1 - um * z1      # at z1: core side w_a1 (above), branch side w_b1 (below)
    wa2, wb2 = um * z2, 2 * k * z2 - um * z2
    return D, um, k, wa1, wb1, wa2, wb2


def L(B, C, a, r, m, z):
    return (B * m - r) ** 2 + a * (z + C * m - r) ** 2


def margins(B, C, a, z1, z2, lo, hi, nr=400, nz=2001):
    D, um, k, wa1, wb1, wa2, wb2 = setup(B, C, a, z1, z2)
    out = {}
    for side in ("upper", "lower"):
        if side == "upper":
            zs, wlo_, whi_ = z1, wb1, wa1           # surviving type z1: w jumps from wb1 (below) to wa1
            rg = np.linspace(wa2 + C * z2, wb2 + C * z2, nr + 2)[1:-1]
        else:
            zs, wlo_, whi_ = z2, wa2, wb2
            rg = np.linspace(wb1 + C * z1, wa1 + C * z1, nr + 2)[1:-1]
        Us = (D * zs - whi_) ** 2 + a * (zs - whi_) ** 2
        k2 = B * B + a * C * C
        worstS, worstT = np.inf, np.inf
        z = np.linspace(lo, hi, nz)
        UB = np.where((z >= z1) & (z <= z2), (D * z - um * z) ** 2 + a * (z - um * z) ** 2, 0.0)
        U1 = (D * z1 - wa1) ** 2 + a * (z1 - wa1) ** 2
        U2 = (D * z2 - wa2) ** 2 + a * (z2 - wa2) ** 2
        # envelope bound: on the outer branches w lies beyond the FI line, so
        # U(z) <= U(z_j) + a(1-k)(z^2 - z_j^2)
        UB = np.where(z > z2, U2 + a * (1 - k) * (z ** 2 - z2 ** 2), UB)
        UB = np.where(z < z1, U1 + a * (1 - k) * (z ** 2 - z1 ** 2), UB)
        for r in rg:
            cen = ((B + a * C) * r - a * C * zs) / k2
            gam = Us - a * (B * zs - D * r) ** 2 / k2
            if gam < 0:
                worstS = min(worstS, gam); continue
            rad = np.sqrt(gam / k2)
            al, be = cen - rad, cen + rad
            mx_lo, mx_hi = (r - whi_) / C, (r - wlo_) / C
            # S margin (Lemma 7): an untruncated endpoint lies in Mx, or both endpoints are
            # untruncated and [al,be] meets Mx
            s1 = min(al - lo, al - mx_lo, mx_hi - al)
            s2 = min(hi - be, be - mx_lo, mx_hi - be)
            s3 = min(al - lo, hi - be, be - mx_lo, mx_hi - al)
            sm = max(s1, s2, s3)
            worstS = min(worstS, sm)
            tm = (L(B, C, a, r, zs, z) - UB).min()
            worstT = min(worstT, tm)
        out[side] = (worstS, worstT)
    return out


if __name__ == "__main__":
    if sys.argv[1] != "scan":
        B, C, a, z1, z2 = [float(x) for x in sys.argv[1:6]]
        lo, hi = (float(sys.argv[6]), float(sys.argv[7])) if len(sys.argv) > 7 else (-1.0, 1.0)
        print(margins(B, C, a, z1, z2, lo, hi))
    else:
        rng = np.random.default_rng(1)
        rows = []
        for it in range(4000):
            B = rng.uniform(0.1, 1.5)
            C = rng.uniform(0.01, 0.99) * B
            D = B - C
            if D > 1: continue
            a = float(np.exp(rng.uniform(np.log(0.1), np.log(10))))
            sym = it % 2 == 0
            lo, hi = (-1.0, 1.0) if sym else (-rng.uniform(0.3, 1.0), rng.uniform(0.3, 1.5))
            z2 = rng.uniform(0.05, 0.95) * hi
            z1 = -z2 if (sym and it % 4 == 0) else rng.uniform(0.05, 0.95) * lo
            mg = margins(B, C, a, z1, z2, lo, hi, nr=60, nz=401)
            ok = min(mg['upper'][0], mg['upper'][1], mg['lower'][0], mg['lower'][1]) > 0
            rows.append((ok, B, C, D, a, lo, hi, z1, z2))
        rows = np.array(rows, dtype=float)
        okr = rows[rows[:, 0] == 1]
        print("draws", len(rows), "passing sufficient test:", len(okr))
        for x in okr[:25]:
            print("B=%.3f C=%.3f D=%.3f a=%.3f I=[%.2f,%.2f] z1=%.3f z2=%.3f" % tuple(x[1:]))
        if len(okr):
            print("D range of passes: [%.3f,%.3f]; C/D range [%.2f,%.2f]; a range [%.2f,%.2f]" % (
                okr[:, 3].min(), okr[:, 3].max(), (okr[:, 2] / okr[:, 3]).min(), (okr[:, 2] / okr[:, 3]).max(),
                okr[:, 4].min(), okr[:, 4].max()))
