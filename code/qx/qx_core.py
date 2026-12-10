"""qx_core: shared pieces of the qx_* chain (QX.md).  Imported, never run; writes nothing.

rmt_only(D, d0max): the defect density bound RmT >= sup_{0 < d0 <= d0max} (R - T(d0)) of QM.md Lemma DEF for the
linear anchored field at constant field D, WITHOUT the other BOUND2 data.  The code is the 'defect' part of
qm_b2.b2_data, copied verbatim (same profile table, same tail constants, same cells: default_edges(d0max, 40)), so
that rmt_only(D, d0max) equals qm_b2.rows_upto(qm_b2.b2_data(D, default_edges(d0max, 40), h), d0max)['RmT'] (checked
in qx_rmt_check.py).  Used for the midpoint glue (QX.md Lemma MG).
All arithmetic outward-rounded (l4_rig, l4_b2_core.up/dn), as in qm_b2.
"""
import os, sys
import numpy as np
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import l4_rig as RIG
from l4_b2_core import I, Profile, dn, up, FHMAX, sum_up
from l4_b3_core import CalibD, fhat_up_on_loc
import qm_b2


def expu(x): return RIG.exp_hi(x)
def expl(x): return RIG.exp_lo(x)
mu = qm_b2.mu


def rmt_only(Dfr, d0max, h=2e-3):
    C = CalibD(Fr(Dfr))
    SC = min(1.0, 19.7045 / float(C.gam.lo))
    P = Profile(C, s_end=4.5 * SC, h=h * SC, s_geo1=6e-3 * SC)
    N = P.N
    rN = float(P.r.hi[N]); xN = I(P.x.lo[N], P.x.hi[N]); lN = P.l[N]
    cLam = (P.r[N] * (C.R - C.r2) * 2.0 / xN).hi
    kap1 = float(((lN - C.r2) * 2.0 / C.xR).lo)
    g1 = float(C.gm1.lo)
    assert kap1 > g1 + 0.5 and kap1 > 2
    em1 = RIG.expm1_hi(P.shi[1:N + 1])
    esh = expu(P.shi[1:N + 1])
    esl = expl(P.slo[:N])
    rk = P.r.hi[:N]
    dLk = P.dL
    eN = expu(P.shi[N])
    tailDef = up(mu(FHMAX, up(mu(rN, eN) / dn(kap1 - 1.0))) + mu(FHMAX, up(mu(cLam, eN, eN) / dn(kap1 - 2.0))))

    def defect(d0a, d0b):
        zlo = dn(d0a * RIG.expm1_lo(P.slo[:N])); zhi = up(d0b * em1)
        keep = zlo < 2.0
        fu = fhat_up_on_loc(np.minimum(zlo, 2.0), np.minimum(zhi, 2.0))
        t_a = mu(fu, rk, np.maximum(up(esh - esl), 0.0))
        t_b = mu(fu, em1, esh, dLk)
        s = sum_up(np.where(keep, up(t_a + t_b), 0.0))
        return float(up(mu(d0b, up(s + tailDef))))
    edges = qm_b2.default_edges(d0max, 40)
    vals = [defect(float(edges[c]), float(edges[c + 1])) for c in range(len(edges) - 1)]
    assert edges[-1] >= d0max
    return max(vals)
