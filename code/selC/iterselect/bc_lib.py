# Independent library for the BOUND.md check (CHECKS_32). Written from scratch; does not import project code.
# Model: stage loss L(r,m,z) = (B m - r)^2 + a (z + C m - r)^2, D = B - C, net rate v = r - C m,
# scaled inflation P = B m - r = D m - v, Q = z - v.
import numpy as np
from scipy.integrate import solve_ivp


def roots(D, a):
    s = np.sqrt(a * (a + 4 * D * (1 - D)))
    up = ((2 * D + a) + s) / (2 * (1 + a))
    um = ((2 * D + a) - s) / (2 * (1 + a))
    u0 = (D + a) / (1 + a)
    return um, u0, up


def loss(B, C, a, r, m, z):
    return (B * m - r) ** 2 + a * (z + C * m - r) ** 2


def build_pool(D, C, a, z1, z2, mp, lo=-1.0, hi=1.0, n=2001, npool=201, branch='larger'):
    """Conventional w = u+ z below z1, pool [z1,z2] at belief mp, Up local-IC branch above z2.
    Pool net rate v_p from z1's indifference (larger root), w_b from z2's indifference (larger root)."""
    B = D + C
    um, u0, up = roots(D, a)
    wa = up * z1
    U1 = (D * z1 - wa) ** 2 + a * (z1 - wa) ** 2
    A2 = 1 + a
    A1 = -2 * (D * mp + a * z1)
    A0 = (D * mp) ** 2 + a * z1 * z1 - U1
    dd = A1 * A1 - 4 * A2 * A0
    if dd < 0:
        return None
    vp = (-A1 + np.sqrt(dd)) / (2 * A2) if branch == 'larger' else (-A1 - np.sqrt(dd)) / (2 * A2)
    if vp < wa - 1e-14:
        return None
    Pp = D * mp - vp
    U2 = Pp ** 2 + a * (z2 - vp) ** 2
    b1 = -2 * (D + a) * z2
    b0 = (D * z2) ** 2 + a * z2 * z2 - U2
    d2 = b1 * b1 - 4 * A2 * b0
    if d2 < 0:
        return None
    wb = (-b1 + np.sqrt(d2)) / (2 * A2)
    if wb < vp or wb <= u0 * z2:
        return None
    f = lambda z, w: [D * (D * z - w[0]) / ((D * z - w[0]) + a * (z - w[0]))]
    so = solve_ivp(f, [z2, hi], [wb], dense_output=True, method='DOP853', rtol=1e-12, atol=1e-14)
    if not so.success:
        return None
    zs = np.unique(np.r_[np.linspace(lo, hi, n), np.linspace(z1, z2, npool),
                         z1 - np.geomspace(1e-9, 1e-2, 40), z2 + np.geomspace(1e-9, 1e-2, 40)])
    zs = zs[(zs >= lo) & (zs <= hi)]
    w = np.where(zs < z1, up * zs, np.where(zs <= z2, vp, so.sol(np.clip(zs, z2, hi))[0]))
    m = np.where((zs >= z1) & (zs <= z2), mp, zs)
    U = (D * m - w) ** 2 + a * (zs - w) ** 2
    r = w + C * m
    return dict(D=D, C=C, a=a, B=B, z1=z1, z2=z2, mp=mp, lo=lo, hi=hi, um=um, u0=u0, up=up,
                wa=wa, vp=vp, wb=wb, ra=wa + C * z1, rp=vp + C * mp, rb=wb + C * z2,
                Pa=D * z1 - wa, Pp=Pp, Pb=D * z2 - wb, Qa=z1 - wa, Qb=z2 - wb,
                zs=zs, w=w, m=m, U=U, r=r)


def ic_violation(o):
    B, C, a = o['B'], o['C'], o['a']
    offers = np.unique(np.c_[o['r'], o['m']], axis=0)
    worst = -np.inf
    zs, U = o['zs'], o['U']
    for i0 in range(0, len(zs), 1500):
        zz = zs[i0:i0 + 1500, None]
        L = loss(B, C, a, offers[None, :, 0], offers[None, :, 1], zz)
        worst = max(worst, (U[i0:i0 + 1500] - L.min(1)).max())
    return worst


def gain_intervals(B, C, a, zs, U, r):
    """g_z(m) = U(z) - L(r,m,z) >= 0 is {m : k2 m^2 - 2 b m + c0 <= 0}; returns (left, right, has) untruncated."""
    k2 = B * B + a * C * C
    bb = B * r + a * C * (r - zs)
    c0 = r * r + a * (zs - r) ** 2 - U
    disc = bb * bb - k2 * c0
    has = disc > 0
    sq = np.sqrt(np.maximum(disc, 0))
    return (bb - sq) / k2, (bb + sq) / k2, has


def d1_ok(B, C, a, zs, U, r, lo, hi, tol=1e-12):
    """One-round D1 (single-deleter form) at off-path rate r.  Returns (holds, info)."""
    Lw, Rw, has = gain_intervals(B, C, a, zs, U, r)
    A = np.maximum(Lw, lo)
    Z = np.minimum(Rw, hi)
    ne = has & (A <= Z)
    if not ne.any():
        return True, 'nobody gains'
    idx = np.where(ne)[0]
    # deletion: some z' with Lw' < A_z and Rw' > Z_z (strict gain on all of W_z)
    Li, Ri = Lw[idx], Rw[idx]
    surv = []
    for c0 in range(0, len(idx), 800):
        ii = idx[c0:c0 + 800]
        cov = (Li[None, :] < A[ii, None] - tol) & (Ri[None, :] > Z[ii, None] + tol) & (idx[None, :] != ii[:, None])
        surv.extend(ii[~cov.any(1)].tolist())
    # J2(b) survivors: owners of interior boundary points of the union of strict-gain intervals
    iv = sorted(zip(Lw[idx], Rw[idx], idx))
    merged = []
    for l, rr, i in iv:
        if merged and l < merged[-1][1]:
            if rr > merged[-1][1]:
                merged[-1][1] = rr
                merged[-1][3] = i
        else:
            merged.append([l, rr, i, i])
    for l, rr, il, ir in merged:
        if lo < l < hi:
            surv.append(il)
        if lo < rr < hi:
            surv.append(ir)
    if surv:
        sv = zs[np.array(surv)]
        mlo, mhi = sv.min(), sv.max()
    else:
        mlo, mhi = lo, hi
    cands = [mlo, mhi] + [x[0] for x in merged] + [x[1] for x in merged]
    for p in cands:
        if mlo - 1e-15 <= p <= mhi + 1e-15 and not any(l + tol < p < rr - tol for l, rr, _, _ in merged):
            return True, (mlo, mhi, p)
    return False, (mlo, mhi)


def off_rates(o, k=60, nout=30):
    ra, rp, rb = o['ra'], o['rp'], o['rb']
    g = np.r_[np.geomspace(1e-7, 0.5, k), 1 - np.geomspace(1e-7, 0.5, k)]
    g1 = ra + (rp - ra) * g
    g2 = rp + (rb - rp) * g
    rmax, rmin = o['r'].max(), o['r'].min()
    out = np.r_[rmax + np.geomspace(1e-7, 2, nout), rmin - np.geomspace(1e-7, 2, nout)]
    return g1, g2, out


def d1_profile(o, k=60, nout=30):
    g1, g2, out = off_rates(o, k, nout)
    fails = [x for x in np.r_[g1, g2, out] if not d1_ok(o['B'], o['C'], o['a'], o['zs'], o['U'], x, o['lo'], o['hi'])[0]]
    return len(fails), len(g1) + len(g2) + len(out)
