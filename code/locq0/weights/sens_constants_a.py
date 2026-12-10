# The constants of locq0/sens_constants.py (outward-rounded mpmath.iv, 40 digits) carried over from a = 1
# to a general output weight a. Changes against the original, and nothing else:
#   lam0 = sqrt(a/(1+a)); gam0 = (sqrt(1+a)+sqrt(a))^2/2 + 1/2; PhiD = a(1-lam0)/((1+a)lam0-a) + lam0; k = 2 gam0
#   lstar(D) = root in the band of (1+a)(1-D) l^2 - a(1-2D) l - aD = 0
#   negPhiL(l, D) = a D/((1+a) l - a)^2 + 1 - D; its range over the D-interval is taken at both ends of D
#   band condition: llo > a/(1+a)
# Usage: python -I sens_constants_a.py            (prints the table for the twelve output weights)
import sys
import mpmath as mp
iv = mp.iv; iv.dps = 40
mpf = iv.mpf
beta = mpf(99)/100; kappa = mpf(1)/10; b = beta/kappa; s = mpf(1)/2

def setup(a):
    a = mpf(a)
    lam0 = iv.sqrt(a/(1+a)); gam0 = (iv.sqrt(1+a)+iv.sqrt(a))**2/2 + mpf(1)/2
    PhiD = a*(1-lam0)/((1+a)*lam0-a) + lam0; k = 2*gam0
    return a, lam0, gam0, PhiD, k

def hull(x, y):
    return mpf([min(x.a, y.a), max(x.b, y.b)])

def constants(a_, eps):
    a, lam0, gam0, PhiD, k = setup(a_)
    def lstar(D):
        return (a*(1-2*D)+iv.sqrt(a*a*(1-2*D)**2+4*a*D*(1+a)*(1-D)))/(2*(1+a)*(1-D))
    def negPhiL(l, D):
        return a*D/((1+a)*l-a)**2 + 1 - D
    eps = mpf(eps)
    e1 = b*eps/2
    th = e1/(1-s)
    M = b*eps/(1-s)
    llo, lhi = lstar(s-e1), lstar(s+e1)
    Gm = mpf(min(negPhiL(lhi, s-e1).a, negPhiL(lhi, s+e1).a))        # lower end of gamma
    Gp = mpf(max(negPhiL(llo, s-e1).b, negPhiL(llo, s+e1).b))        # upper end of gamma
    cg = mpf(max((Gp-gam0).b, (gam0-Gm).b))
    plo = (Gm-2*(1-s)-2*e1)/(1-s+e1); phi_ = (Gp-2*(1-s)+2*e1)/(1-s-e1)
    F2 = (mpf(1)/2 + M/2)/(1-s)
    Vt = F2/(k-1)
    Dv = F2*(th/((1-th)*(plo+1)) + 1/(plo+1) - 1/(phi_+1))
    Dsh = (M/(4*(1-s)))*(2+M)/(k-1) + M*2/(k-2)
    Xi = (cg+e1)*(Vt+Dv) + (gam0-(1-s))*(Dv+Dsh) + M/2
    sig = 2*PhiD*beta*Xi
    L = beta*lam0 + sig
    conds = dict(band=(llo.a > (a/(1+a)).b and lhi.b < 1), plo_pos=plo.a > 0, th_lt1=th.b < 1, M_lt2=M.b < 2, e1_lt_half=e1.b < 0.5)
    return dict(L=L, sig=sig, conds=conds, plo=plo, cg=cg, llo=llo, lhi=lhi)

def kernel(a_):
    a, lam0, gam0, PhiD, k = setup(a_)
    q = k-2
    alpha2 = (k-1)/(2*(k-2)*(k-3))
    c1 = -1/(2*(k-3))
    def Iser(X, J=400):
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
    Kmin = lam0/2 + PhiD*(mpf(min(J1.a, 0)) + mpf(min(J2.a, 0)))
    return k, J1, J2, Kmin

if __name__ == '__main__':
    print("a | k > 3 | J(1) >= | J(2) in | K_min >= | largest certified radius (bisection, rounded down to 3 digits) | factor at that radius <")
    for a_ in ['0.2', '0.25', '0.5', '1', '2', '4', '5', '10', '18', '50', '100', '1000']:
        k, J1, J2, Kmin = kernel(a_)
        lo, hi = mp.mpf('1e-7'), mp.mpf('0.02')
        for _ in range(60):
            mid = (lo+hi)/2; c = constants(a_, mid)
            if c['L'].b < 1 and all(c['conds'].values()): lo = mid
            else: hi = mid
        e10 = int(mp.floor(mp.log10(lo)))                      # printed radius = lo rounded DOWN to 3 significant digits
        from fractions import Fraction as _Fr
        radF = _Fr(int(mp.floor(lo/mp.mpf(10)**(e10-2))))*_Fr(10)**(e10-2)
        rad = iv.mpf([mp.mpf(radF.numerator)/radF.denominator, mp.mpf(radF.numerator)/radF.denominator]).b
        assert rad <= lo
        c = constants(a_, rad)                                 # certified AT the printed radius; a_ is a decimal string, enclosed exactly
        ok = c['L'].b < 1 and all(c['conds'].values()) and k.a > 3 and Kmin.a > 0
        print("%s | %s | %s | [%s, %s] | %s | %s | %s | %s" % (a_, k.a > 3, mp.nstr(mp.mpf(J1.a), 6), mp.nstr(mp.mpf(J2.a), 6), mp.nstr(mp.mpf(J2.b), 6),
              mp.nstr(mp.mpf(Kmin.a), 6), str(float(radF)), mp.nstr(mp.mpf(c['L'].b), 8), "CERTIFIED" if ok else "NOT certified"))
    c = constants(mp.mpf(1), mp.mpf('1e-3'))
    print("check against the original at a = 1, eps = 1e-3: factor <", mp.nstr(mp.mpf(c['L'].b), 10), "(the original prints 0.9975701...)")
