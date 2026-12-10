"""V2u: Low stretch ending at z_e (net rate w_e = v_e z_e, u_- <= v_e <= D), pool [z_e, z4] with belief y = 1
(homogeneity), separated play above from the upper root w_b.  Pool rate from z_e's indifference (lowest root above r_e).
Compare r_b with the pool-2 thresholds rbar2 = w_p + C max(1, (2w_p - D)/D) and rtil2 = (kap w_p - aC^2 z_e)/(BD)."""
import numpy as np, sys
D = 17/24; C = 55/432; a = 4.0; B = D + C; kap = B*B + a*C*C
S = np.sqrt(a*(a + 4*D*(1 - D))); um = ((2*D + a) - S)/(2*(1 + a)); up = ((2*D + a) + S)/(2*(1 + a)); u0 = (D + a)/(1 + a)
def prof(xe, ve, x4):
    we = ve*xe; re = we + C*xe; Ue = (D*xe - we)**2 + a*(xe - we)**2
    A1 = -2*(B + a*(xe + C)); A0 = B**2 + a*(xe + C)**2 - Ue; disc = A1*A1 - 4*(1 + a)*A0
    if disc < 0: return None
    cands = sorted(r for r in ((-A1 + s*np.sqrt(disc))/(2*(1 + a)) for s in (1, -1)) if r > re + 1e-12)
    if not cands: return None
    out = []
    for rp in cands:
        wp = rp - C
        U4 = (B - rp)**2 + a*(x4 + C - rp)**2
        g = U4 - a*(1 - D)**2/(1 + a)*x4**2
        if g < 0: continue
        wb = u0*x4 + np.sqrt(g/(1 + a))
        if wb <= wp: continue
        rb = wb + C*x4
        rbar = wp + C*max(1, (2*wp - D)/D); rtil = (kap*wp - a*C*C*xe)/(B*D)
        out.append(dict(rp=rp, wp=wp, rb=rb, rbar=rbar, rtil=rtil, m=rb - max(rbar, rtil), m_rel=(rb - max(rbar, rtil))/(rb - rp)))
    return out
if __name__ == '__main__':
    worst = None; n = 0; pos = 0
    for xe in np.linspace(0.02, 0.999, 120):
        for ve in np.linspace(um, D, 40):
            for x4 in np.linspace(1.0005, 3, 160):
                o = prof(xe, ve, x4)
                if not o: continue
                for k, d in enumerate(o):
                    n += 1; pos += d['m'] > 0
                    if worst is None or d['m_rel'] < worst[0]: worst = (d['m_rel'], xe, ve, x4, k, d)
    print('profiles', n, 'with r_b above both pool-2 thresholds', pos); print('smallest relative margin', worst)
