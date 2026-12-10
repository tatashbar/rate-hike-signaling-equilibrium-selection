import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
"""Two-pool profiles: [lower part] pool A [za,zb] -- middle orbit (zb,zc) -- pool B [zc,zd] -- [upper part].
lower part: 'riley' (gamma_lo below za) or 'none' (pool A starts at lo).
upper part: 'riley' (gamma_hi above zd) or 'none' (pool B reaches hi).
Middle orbit: through (rc, zc), rc a root (lo/hi) of L(.,zc,zc)=L(rB,mB,zc) with rc<rB, followed down to zb,
where zb is the indifference point with pool A on that orbit."""
import numpy as np, bandlib as bl
def two_pool(g, lo, hi, rA, mA, rB, mB, zc, root, low, up, GH, GL):
    if not (mA < zc < mB): return []
    # upper part
    if up == 'riley':
        zds = [z for z in bl.indiff_points(g, GH, rB, mB, mB, hi) if np.interp(z, GH[1], GH[0]) > rB]
        ups = [(z, ('sep', z, hi, GH)) for z in zds]
    else: ups = [(hi, None)]
    rr = bl.roots_r(g, zc, g.L(rB, mB, zc))
    if rr is None: return []
    rc = rr[0] if root == 'lo' else rr[1]
    if rc >= rB: return []
    Mo = bl.through(g, rc, zc, lo)
    if Mo is None: return []
    zbs = [z for z in bl.indiff_points(g, Mo, rA, mA, mA, zc) if np.interp(z, Mo[1], Mo[0]) > rA]
    out = []
    for zb in zbs:
        if low == 'riley':
            zas = [z for z in bl.indiff_points(g, GL, rA, mA, lo, mA) if np.interp(z, GL[1], GL[0]) < rA]
            lows = [(z, ('sep', lo, z, GL)) for z in zas]
        else: lows = [(lo, None)]
        for za, pl in lows:
            for zd, pu in ups:
                if not (za < mA < zb < zc < mB < zd): continue
                pieces = ([pl] if pl else []) + [('pool', za, zb, rA, mA), ('sep', zb, zc, Mo), ('pool', zc, zd, rB, mB)] + ([pu] if pu else [])
                out.append(bl.Profile(g, lo, hi, pieces, name=f'2pool[{low},{root},{up}]'))
    return out
