import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
"""Single-pool D>1 profiles of every side type, plus separating profiles.
Pool (rp, mp) on [za, zb]. Each side of the pool is one of:
  'riley': the Riley orbit of that end (gamma_hi above / gamma_lo below), possibly continued through z=0; z_b (z_a) from indifference;
  'lo'/'hi': z_b (z_a) chosen; r_b = lower/upper root of L(., zb, zb) = L(rp, mp, zb); orbit followed to the end (must stay monotone);
  'none': the pool reaches the end.
"""
import numpy as np, bandlib as bl
def side(g, rp, mp, zedge, end, kind, orbR):
    """Returns list of (zedge, piece) for the side toward `end` (hi if end>zedge)."""
    up = end > mp
    if kind == 'none': return [(end, None)]
    if kind == 'riley':
        zs = bl.indiff_points(g, orbR, rp, mp, mp if up else end, end if up else mp)
        out = []
        for z in zs:
            rz = np.interp(z, orbR[1], orbR[0])
            if (rz > rp) if up else (rz < rp):
                # orbR must cover [z, end] (or [end, z])
                if (orbR[1].min() <= z + 1e-12) if up else (orbR[1].max() >= z - 1e-12):
                    out.append((z, ('sep', z, end, orbR) if up else ('sep', end, z, orbR)))
        return out
    rr = bl.roots_r(g, zedge, g.L(rp, mp, zedge))
    if rr is None: return []
    rz = rr[0] if kind == 'lo' else rr[1]
    if (rz <= rp) if up else (rz >= rp): return []
    orb = bl.through(g, rz, zedge, end)
    if orb is None: return []
    if up and orb[1].max() < end - 1e-9: return []
    if (not up) and orb[1].min() > end + 1e-9: return []
    return [(zedge, ('sep', zedge, end, orb) if up else ('sep', end, zedge, orb))]
def single_pool(g, lo, hi, rp, mp, kup, kdn, zb=None, za=None, GH=None, GL=None):
    GH = GH if GH is not None else bl.gamma(g, hi); GL = GL if GL is not None else bl.gamma(g, lo)
    ups = side(g, rp, mp, zb, hi, kup, GH); dns = side(g, rp, mp, za, lo, kdn, GL)
    out = []
    for zb_, pu in ups:
        for za_, pd in dns:
            if not (za_ < mp < zb_) and not (kup == 'none' and kdn == 'none'): continue
            if za_ >= zb_: continue
            pieces = ([pd] if pd else []) + [('pool', za_, zb_, rp, mp)] + ([pu] if pu else [])
            out.append(bl.Profile(g, lo, hi, pieces, name=f'pool[{kdn},{kup}]'))
    return out
def double_riley(g, lo, hi):
    GH = bl.gamma(g, hi); GL = bl.gamma(g, lo)
    GH = (np.r_[0.0, GH[0]], np.r_[0.0, GH[1]]); GL = (np.r_[GL[0], 0.0], np.r_[GL[1], 0.0])
    return bl.Profile(g, lo, hi, [('sep', lo, 0.0, GL), ('sep', 0.0, hi, GH)], name='double-Riley')
def riley_one(g, lo, hi, which):
    O = bl.gamma(g, lo if which == 'bottom' else hi)
    if O[1].min() > lo + 1e-9 or O[1].max() < hi - 1e-9: return None
    return bl.Profile(g, lo, hi, [('sep', lo, hi, O)], name='Riley-' + which)
