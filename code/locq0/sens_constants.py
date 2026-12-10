# Explicit constants of the proof of Lemma lem:sens (restated), in outward-rounded interval arithmetic (mpmath.iv).
# Computed model: a=1, s=1/2, beta=99/100, kappa=1/10, so b=beta/kappa=99/10.
# Run: python3 -I constants.py
import mpmath as mp
iv = mp.iv; iv.dps = 40
mpf = iv.mpf
beta = mpf(99)/100; kappa = mpf(1)/10; b = beta/kappa; s = mpf(1)/2
r2 = iv.sqrt(2)
lam0 = 1/r2; gam0 = 2+r2; PhiD = r2; k = 4+2*r2

def lstar(D):
    return (1-2*D+iv.sqrt(1+4*D-4*D**2))/(4*(1-D))

def negPhiL(l, D):            # -Phi_lambda(l,D) = D/(2l-1)^2 + 1 - D
    return D/(2*l-1)**2 + 1 - D

def constants(eps):
    eps = mpf(eps)
    e1 = b*eps/2                       # |D_l - s| <= e1
    th = e1/(1-s)                      # |Delta/((1-s)(m-m0)) - 1| <= th
    M = b*eps/(1-s)                    # |m0| <= M (uses ||phi||_inf <= eps)
    llo, lhi = lstar(s-e1), lstar(s+e1)
    Gm = negPhiL(lhi, s-e1); Gp = negPhiL(llo, s+e1)          # gamma in [Gm, Gp]
    cg = max((Gp-gam0).b, (gam0-Gm).b); cg = mpf(cg)        # |gamma - gamma0| <= cg (upper end taken)
    plo = (Gm-2*(1-s)-2*e1)/(1-s+e1); phi_ = (Gp-2*(1-s)+2*e1)/(1-s-e1)
    F2 = (mpf(1)/2 + M/2)/(1-s)                              # int_{m0}^2 f/(1-s) <= F2
    Vt = F2/(k-1)                                            # ||v~||_1
    Dv = F2*(th/((1-th)*(plo+1)) + 1/(plo+1) - 1/(phi_+1))   # ||v - v~||_1
    Dsh = (M/(4*(1-s)))*(2+M)/(k-1) + M*2/(k-2)              # ||v~ - v0||_1
    Xi = (cg+e1)*(Vt+Dv) + (gam0-(1-s))*(Dv+Dsh) + M/2       # ||E_phi' - calE'||_1 (extended by zero)
    sig = 2*PhiD*beta*Xi                                     # varsigma(eps)
    L = beta*lam0 + sig
    conds = dict(band=(llo.a > 0.5 and lhi.b < 1), plo_pos=plo.a > 0, th_lt1=th.b < 1, M_lt2=M.b < 2, e1_lt_half=e1.b < 0.5)
    return dict(eps=eps, e1=e1, th=th, M=M, llo=llo, lhi=lhi, Gm=Gm, Gp=Gp, cg=cg, plo=plo, phi=phi_,
                Vt=Vt, Dv=Dv, Dsh=Dsh, Xi=Xi, sig=sig, L=L, conds=conds)

def show(c):
    f = lambda x: mp.nstr(mp.mpf(x.b), 8)
    print(f"eps={mp.nstr(mp.mpf(c['eps'].a),6)}: e1={f(c['e1'])} theta={f(c['th'])} M={f(c['M'])} "
          f"lam in [{mp.nstr(mp.mpf(c['llo'].a),8)},{f(c['lhi'])}] gamma in [{mp.nstr(mp.mpf(c['Gm'].a),8)},{f(c['Gp'])}] c_gamma={f(c['cg'])}")
    print(f"   p in [{mp.nstr(mp.mpf(c['plo'].a),8)},{f(c['phi'])}] ||v~||<={f(c['Vt'])} ||v-v~||<={f(c['Dv'])} ||v~-v0||<={f(c['Dsh'])}")
    print(f"   Xi<={f(c['Xi'])}  varsigma<={f(c['sig'])}  varsigma/eps<={mp.nstr(mp.mpf(c['sig'].b)/mp.mpf(c['eps'].a),6)}  beta/sqrt2+varsigma<={f(c['L'])}  conds={c['conds']}")

if __name__ == '__main__':
    print('beta/sqrt2 in', beta*lam0)
    for e in ['1e-6', '1e-5', '1e-4', '5e-4', '1e-3', '1.2e-3']:
        show(constants(mp.mpf(e)))

    # largest eps (to 3 digits) with beta/sqrt2 + varsigma(eps) < 1 and all conditions met
    lo, hi = mp.mpf('1e-5'), mp.mpf('0.01')
    for _ in range(60):
        mid = (lo+hi)/2; c = constants(mid)
        if c['L'].b < 1 and all(c['conds'].values()): lo = mid
        else: hi = mid
    print('largest admissible eps (bisection):', mp.nstr(lo, 6))
    c = constants(mp.mpf('1e-3'))
    print('at eps0=1e-3: certified beta/sqrt2+varsigma <', mp.nstr(mp.mpf(c['L'].b), 10), ' conditions', c['conds'])

    # --- Monotonicity in eps: each ingredient is monotone, checked on a grid of 400 points (also proved in the text)
    prev = None; mono = True
    for j in range(1, 401):
        e = mp.mpf('1e-3')*j/400; c = constants(e)
        cur = mp.mpf(c['sig'].b)
        if prev is not None and cur < prev: mono = False
        prev = cur
    print('varsigma increasing on the grid (0,1e-3]:', mono)

    # --- K0 >= 0.22: closed forms of J(1), J(2) with interval enclosures of the series tails
    q = k-2
    alpha2 = (k-1)/(2*(k-2)*(k-3))        # alpha*2^{k-2}
    c1 = -1/(2*(k-3))
    def Iser(X, J=400):                   # int_0^X (1-x^q)/(1-x) dx = sum_j X^{j+1}/(j+1) - X^{j+q+1}/(j+q+1)
        S = mpf(0)
        for j in range(J):
            S += X**(j+1)/(j+1) - X**(j+q+1)/(j+q+1)
        if X == 1:
            tail = iv.mpf([0, 1])*q/J
        else:
            tail = iv.mpf([0, 1])*X**(J+1)/((J+1)*(1-X))
        return S + tail
    J1 = -c1*1 - alpha2*Iser(mpf(1)/2)
    J2 = -c1*2 - alpha2*Iser(mpf(1), J=20000)
    print('J(1) in', J1); print('J(2) in', J2)
    Kmin = lam0/2 + PhiD*J2
    print('K0(e) >= lam0/2 + Phi_D J(2) in', Kmin, ' positive:', Kmin.a > 0)
    # calE'(0) > 0 and convexity of calE' (k-2>1)
    print('calE\'(0) = 1/(2(k-2)) =', 1/(2*(k-2)), '; k-2 =', k-2, '> 1 so calE\' is convex')
