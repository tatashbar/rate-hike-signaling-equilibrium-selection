"""Closed forms of Section 5 of the paper (Theorems 5-6, Corollary 4, Table 2).
q*  : zero-response threshold of the Gaussian linear branch (Theorem 5)
D_M, q_M : bounded-shock threshold (Theorem 6)
rho_bar  : persistence below which q_M = +inf (Corollary 4)
Computed with mpmath at 30 digits. Baseline beta=0.99, kappa=0.1, sigma=1.
"""
from mpmath import mp, mpf, sqrt, findroot
mp.dps = 30
beta, kappa, sigma = mpf('0.99'), mpf('0.1'), mpf(1)

def u_conv(D, a):
    # conventional root u_+ of (1+a)u^2-(2D+a)u+D^2=0
    return ((2*D + a) + sqrt(a*(a + 4*D*(1 - D))))/(2*(1 + a))

def qstar(s, rho):
    return (1-s)*(1-beta*rho)/(rho*(s*beta + (1-s)*(1-beta*rho+sigma*kappa)))

def G0(D, s, rho, a):
    psi = kappa*(D/s - 1)/(beta*rho)
    u = u_conv(D, a)
    R = (D - u)/(D - 1)
    return psi*(1 - beta*rho*R)

def G1(D, s, rho):
    psi = kappa*(D/s - 1)/(beta*rho)
    return psi*((1-rho)*(1-beta*rho) - sigma*kappa*rho) - kappa

def qM(s, rho, a):
    DM = 1 - rho*(1-s)
    g0, g1 = G0(DM, s, rho, a), G1(DM, s, rho)
    return DM, (g0/(g0-g1) if g1 < 0 else mp.inf)

def ratio(s, rho, a):
    DM, _ = qM(s, rho, a)
    return (DM - u_conv(DM, a))/(s - u_conv(s, a))

def rhobar(s):
    f = lambda r: (1-r)**2*(1-s)*(1-beta*r) - r*(s*beta + sigma*kappa*(1-s)*(1-r))
    return findroot(f, mpf('0.3'))

if __name__ == '__main__':
    print('s    rho  a    q*       D_M     q_M      response ratio at q_M')
    for s, rho in [('0.5','0.5'),('0.8','0.5'),('0.5','0.8'),('0.8','0.8'),('0.95','0.5')]:
        for a in ['1','10']:
            s_, r_, a_ = mpf(s), mpf(rho), mpf(a)
            DM, q = qM(s_, r_, a_)
            print(f'{s:4} {rho:4} {a:3} {float(qstar(s_,r_)):.4f}  {float(DM):.4f}  {float(q):.4f}   {float(ratio(s_,r_,a_)):.3f}')
    for rho in ['0.7','0.9']:
        print('q* (s=0.5, rho=%s) = %.4f' % (rho, float(qstar(mpf('0.5'), mpf(rho)))))
    for s in ['0.3','0.5','0.8','0.95']:
        print('rho_bar(s=%s) = %.4f' % (s, float(rhobar(mpf(s)))))
    # canonical case B=1/2, a=1: k = 2 -+ sqrt2
    print('k_c, k_b at B=1/2, a=1:', float(2-sqrt(2)), float(2+sqrt(2)))
    # expectation-trap example: a=1, s=0.5, rho=0.8, q=0: psi = beta rho psi R(D) with D>1
    s_, r_, a_ = mpf('0.5'), mpf('0.8'), mpf(1)
    f = lambda D: 1 - beta*r_*(D - u_conv(D, a_))/(D - 1)
    D = findroot(f, (mpf('1.05'), mpf('1.2')), solver='bisect')
    psi = kappa*(D/s_ - 1)/(beta*r_)
    print('expectation trap: D=%.4f u+=%.4f psi=%.3f' % (D, u_conv(D, a_), psi))

def write_qM_figure(path='../figures/qM_s05_a1.dat'):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write('rho qM\n')
        for i in range(0, 66):
            rho = mpf('0.31') + mpf(i)/100
            if rho > mpf('0.95'): break
            _, q = qM(mpf('0.5'), rho, mpf(1))
            if q != mp.inf and q <= 1:
                fh.write(f'{float(rho):.2f} {float(q):.6f}\n')

if __name__ == '__main__':
    write_qM_figure()
    print('wrote ../figures/qM_s05_a1.dat')
