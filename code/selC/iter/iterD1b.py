"""Iterated D1 at the gap rates of the pools of Prop noselCall (numerical).  Run: python3 -I iterD1b.py > iterD1b.out
Types z on a grid of I=[-1,1]; at a gap rate r the weak-gain set of z in m is a closed interval [l,h] (L is convex in m).
Round k: responses M_k = conv(Theta_{k-1}) (round 1: conv(I)).  Weak set W_z = [l,h] cap M_k; strict set S_z = (l,h) cap M_k.
D1 deletes z if W_z is inside S_z' for one z' != z (empty W_z included).  If every type is deleted, Theta_k = Theta_{k-1}.
Reports, for each gap rate: whether the paper's belief theta*r/c and the alternative belief r/c lie in the limit hull,
and whether some type strictly gains at that belief (an equilibrium belief must deter every type)."""
import numpy as np
def setup(B, C, a, y, eps, lo=-1.0, hi=1.0):
    D = B - C; u = ((2*D+a) + np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a)); c = u + C
    den = D*D + C*((1+a)*u - a); th = D*D*c/(u*den)
    Lam = (u-D)*y; mp = y + (Lam - np.sqrt(Lam**2 - a*u*eps**2))/D; rp = u*y + C*mp
    z1, z2 = y-eps, y+eps
    Ustar = lambda z: np.where((z >= z1) & (z <= z2), (D*mp-u*y)**2 + a*(z-u*y)**2, ((D-u)**2 + a*(1-u)**2)*z**2)
    return dict(D=D, u=u, c=c, th=th, mp=mp, rp=rp, z1=z1, z2=z2, Ustar=Ustar, lo=lo, hi=hi, B=B, C=C, a=a)
def intervals(P, r, z):
    B, C, a = P['B'], P['C'], P['a']
    al = B*B + a*C*C; b1 = B*r + a*C*(r-z); g = r*r + a*(z-r)**2 - P['Ustar'](z)
    disc = b1*b1 - al*g; ok = disc >= 0; sq = np.sqrt(np.where(ok, disc, 0))
    return np.where(ok, (b1-sq)/al, np.inf), np.where(ok, (b1+sq)/al, -np.inf)
def gains_at(P, r, z, m):
    B, C, a = P['B'], P['C'], P['a']
    return (P['Ustar'](z) - ((B*m-r)**2 + a*(z+C*m-r)**2)).max()
def d1_round(l, h, alive, M):
    wl = np.maximum(l, M[0]); wh = np.minimum(h, M[1])
    nonempty = alive & (wl <= wh)
    # strict set of z' within M is nonempty iff l' < M1, h' > M0, l' < h'
    sne = alive & (l < M[1]) & (h > M[0]) & (l < h)
    if not sne.any(): return None
    keep = np.zeros(len(l), bool)
    idx = np.where(nonempty)[0]
    if len(idx) == 0: return keep
    # z (nonempty W) deleted iff exists alive z' != z with l' < wl(z) and h' > wh(z)
    cand = np.where(sne)[0]; cl, ch = l[cand], h[cand]
    order = np.argsort(cl); cls, chs = cl[order], ch[order]; runmax = np.maximum.accumulate(chs)
    k = np.searchsorted(cls, wl[idx], side='left')          # candidates with l' < wl
    best = np.where(k > 0, runmax[np.maximum(k-1, 0)], -np.inf)
    keep[idx] = ~(best > wh[idx])
    return keep
def iterate(P, r, z, maxit=30):
    l, h = intervals(P, r, z); alive = np.ones(len(z), bool); M = (P['lo'], P['hi']); rounds = 0
    for _ in range(maxit):
        keep = d1_round(l, h, alive, M)
        if keep is None or not keep.any(): break          # nobody gains in M, or all deleted: no further restriction
        rounds += 1
        zs = z[keep]; newM = (zs.min(), zs.max())
        if keep.sum() == alive.sum() and newM == M: break
        alive, M = keep, newM
    return M, rounds
if __name__ == '__main__':
    s, beta, kappa, sigma = .5, .99, .1, 1.
    def modelpt(D, rho, a):
        psi = kappa*(D/s-1)/(beta*rho); chi = psi*(1-beta*rho)/kappa; C = s*rho*(chi+sigma*psi); return D+C, C, a
    cases = [('Remark', (0.98, 0.196, 5.0), 0.64, 0.0205), ('model point D=17/24', modelpt(17/24, .5, 4.), 0.2, 1/125)]
    for (B, C, a) in [(.5,.3,1),(.5,.1,1),(.7,.6,20),(.95,.05,2),(.2,.19,.05)]:
        D = B-C; u = ((2*D+a)+np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a)); c = u+C; b = (1+a)*u-D-a
        den = D*D+C*((1+a)*u-a); xi = 2*b*u/den; th = D*D*c/(u*den); y = 0.6/(1+xi); Lam = (u-D)*y
        e = 0.5*min((1-th)/(1+th)*y, D*Lam/(a*u), Lam/np.sqrt(a*u), 1/(1+xi)-y)
        cases.append(('grid B=%s C=%s a=%s' % (B, C, a), (B, C, a), y, e))
    z = np.linspace(-1, 1, 200001)
    summary = {'below': [0, 0, 0], 'above': [0, 0, 0]}
    for name, (B, C, a), y, eps in cases:
        P = setup(B, C, a, y, eps)
        print('\n%s: B=%.4f C=%.4f a=%g y=%.5f eps=%.6f pool [%.5f,%.5f], r_p/c=%.6f, theta=%.5f' % (name, B, C, a, y, eps, P['z1'], P['z2'], P['rp']/P['c'], P['th']))
        for frac in np.linspace(0.05, 0.95, 19):
            r = P['c']*(P['z1'] + frac*(P['z2']-P['z1']))
            if abs(r-P['rp']) < 1e-12: continue
            M, rounds = iterate(P, r, z)
            tol = 2*(z[1]-z[0])
            b1, b2 = P['th']*r/P['c'], r/P['c']
            in1 = M[0]-tol <= b1 <= M[1]+tol; in2 = M[0]-tol <= b2 <= M[1]+tol
            g1, g2 = gains_at(P, r, z, b1), gains_at(P, r, z, b2)
            side = 'below' if r < P['rp'] else 'above'
            summary[side][0] += 1; summary[side][1] += (in1 and g1 <= 1e-12); summary[side][2] += (in2 and g2 <= 1e-12)
            print('  %s r_p, y\'=%.5f: limit hull [%.5f,%.5f] after %d rounds | theta r/c=%.5f in hull %s, max gain %.2e | r/c in hull %s, max gain %.2e' % (
                side, r/P['c'], M[0], M[1], rounds, b1, in1, g1, in2, g2))
    print('\nSUMMARY (gap rates tested, paper belief survives iterated D1 and deters, belief r/c survives and deters):', summary)
