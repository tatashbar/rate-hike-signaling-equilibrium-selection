"""Shared tools for G(B,C,a): L(r,m,z)=(Bm-r)^2+a(z+Cm-r)^2.

Conventions (see A_sorting_beliefs_jumps.md):
  w = r - C m,  P = D m - w (= B m - r, scaled inflation),  L = (D m - w)^2 + a (z - w)^2.
  For an off-path rate r and type z with equilibrium loss U(z), the weak-gain set is the
  interval {m in [lo,hi] : L(r,m,z) <= U(z)} (L is a convex quadratic in m).
  D1 (Cho-Kreps form, used by Ramey 1996): z is deleted at r iff some z' != z strictly gains
  at every m in z's weak-gain set.  Because every strict-gain set is an interval, z' covers
  the interval [al,be] iff g(z',al)>0 and g(z',be)>0.
"""
import numpy as np


def roots_u(D, a):
    disc = a * (a + 4 * D * (1 - D))
    s = np.sqrt(disc)
    return ((2 * D + a) - s) / (2 * (1 + a)), ((2 * D + a) + s) / (2 * (1 + a))


def Lfun(B, C, a, r, m, z):
    return (B * m - r) ** 2 + a * (z + C * m - r) ** 2


def weak_intervals(B, C, a, r, z, U, lo, hi):
    """Untruncated weak-gain interval [al,be] in m of each type (nan if empty) and truncated one."""
    k2 = B * B + a * C * C
    cen = ((B + a * C) * r - a * C * z) / k2
    gam = U - a * (B * z - (B - C) * r) ** 2 / k2   # U minus min_m L
    ok = gam >= 0
    rad = np.sqrt(np.maximum(gam, 0) / k2)
    al = np.where(ok, cen - rad, np.nan)
    be = np.where(ok, cen + rad, np.nan)
    alt = np.maximum(al, lo)
    bet = np.minimum(be, hi)
    nonempty = ok & (alt <= bet)
    return al, be, alt, bet, nonempty


def d1_survivors(B, C, a, r, z, U, lo, hi, tol=0.0):
    """Indices of types not deleted by D1 at off-path rate r (grid version of a continuum).

    Returns (surv_idx, nonempty_mask).  Uses the endpoint criterion: z_i deleted iff some j!=i
    has g_j(alt_i)>tol and g_j(bet_i)>tol.
    """
    al, be, alt, bet, ne = weak_intervals(B, C, a, r, z, U, lo, hi)
    idx = np.where(ne)[0]
    if len(idx) == 0:
        return np.array([], dtype=int), ne
    # gains of all types (only those with nonempty sets can strictly gain anywhere) at endpoints
    J = idx
    gA = U[J][:, None] - Lfun(B, C, a, r, alt[idx][None, :], z[J][:, None])
    gB = U[J][:, None] - Lfun(B, C, a, r, bet[idx][None, :], z[J][:, None])
    cov = (gA > tol) & (gB > tol)
    np.fill_diagonal(cov, False)
    deleted = cov.any(axis=0)
    return idx[~deleted], ne


def deterring_beliefs(B, C, a, r, z, U, mlo, mhi, lo, hi):
    """Points m in [mlo,mhi] at which no type strictly gains (exact union of open intervals)."""
    al, be, alt, bet, ne = weak_intervals(B, C, a, r, z, U, lo, hi)
    iv = sorted(zip(al[ne], be[ne]))
    merged = []
    for l, h in iv:
        if merged and l < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], h)
        else:
            merged.append([l, h])
    # complement of union of OPEN intervals within [mlo,mhi]
    free = []
    cur = mlo
    for l, h in merged:
        if h <= cur:
            continue
        if l >= mhi:
            break
        if l >= cur:
            free.append((cur, min(l, mhi)))
        cur = max(cur, h)
        if cur > mhi:
            break
    if cur <= mhi:
        free.append((cur, mhi))
    return free


def offpath_rates(r_onpath, lo_pad=1.0, hi_pad=1.0, gap_tol=None, n_out=40, n_gap=25):
    """Sample off-path rates: below/above the on-path range and inside every gap of the
    sorted on-path rate set larger than gap_tol."""
    rs = np.unique(np.round(np.asarray(r_onpath), 13))
    if gap_tol is None:
        gap_tol = 20 * np.median(np.diff(rs)) if len(rs) > 2 else 1e-9
    out = list(np.linspace(rs[0] - lo_pad, rs[0], n_out, endpoint=False))
    out += list(np.linspace(rs[-1], rs[-1] + hi_pad, n_out + 1)[1:])
    gaps = []
    for x, y in zip(rs[:-1], rs[1:]):
        if y - x > gap_tol:
            gaps.append((x, y))
            out += list(np.linspace(x, y, n_gap + 2)[1:-1])
    return np.array(out), gaps


def check_profile(B, C, a, z, r, m, lo, hi, rates, verbose=False):
    """z: type grid; (r,m): each type's on-path pair.  Returns dict with IC violation and
    the list of off-path rates at which no D1-admissible belief deters (D1 failures) and at
    which no belief at all deters (PBE failures)."""
    U = Lfun(B, C, a, r, m, z)
    pairs = np.unique(np.round(np.c_[r, m], 13), axis=0)
    Lmat = Lfun(B, C, a, pairs[None, :, 0], pairs[None, :, 1], z[:, None])
    icv = (U - Lmat.min(axis=1)).max()
    pbe_fail, d1_fail = [], []
    for rr in rates:
        free_all = deterring_beliefs(B, C, a, rr, z, U, lo, hi, lo, hi)
        if not free_all:
            pbe_fail.append(rr)
            continue
        surv, ne = d1_survivors(B, C, a, rr, z, U, lo, hi)
        if len(surv) == 0:
            continue
        free = deterring_beliefs(B, C, a, rr, z, U, z[surv].min(), z[surv].max(), lo, hi)
        if not free:
            d1_fail.append(rr)
        elif verbose:
            print(f"  r={rr:.5f} surv hull [{z[surv].min():.4f},{z[surv].max():.4f}] deter {free[:2]}")
    return dict(ic=icv, pbe_fail=pbe_fail, d1_fail=d1_fail, U=U)


def d2_survivors(B, C, a, r, z, U, lo, hi):
    """D2 (Banks-Sobel universal divinity style): z deleted iff its weak-gain set is contained
    in the union of the other types' strict-gain sets.  Grid version."""
    al, be, alt, bet, ne = weak_intervals(B, C, a, r, z, U, lo, hi)
    idx = np.where(ne)[0]
    surv = []
    for i in idx:
        # union of open intervals of others restricted to [alt_i,bet_i]
        oth = [(al[j], be[j]) for j in idx if j != i and be[j] > al[j]]
        oth.sort()
        cur = alt[i]; covered = False
        # need every point of [alt_i,bet_i] inside some open interval
        for l, h in oth:
            if l < cur and h > cur:
                cur = h
                if cur > bet[i]:
                    covered = True; break
        if not covered:
            surv.append(i)
    return np.array(surv, dtype=int), ne


def iterated_d1(B, C, a, r, z, U, lo, hi, maxit=20):
    """Iterated D1: responses restricted to conv(survivors) at each round."""
    mlo, mhi = lo, hi
    for _ in range(maxit):
        surv, ne = d1_survivors(B, C, a, r, z, U, mlo, mhi)
        if len(surv) == 0:
            return surv, (mlo, mhi)
        nlo, nhi = z[surv].min(), z[surv].max()
        if (nlo == mlo and nhi == mhi) or nlo == nhi:
            mlo, mhi = nlo, nhi
            break
        mlo, mhi = nlo, nhi
    return surv, (mlo, mhi)
