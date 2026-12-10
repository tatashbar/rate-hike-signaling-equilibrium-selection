import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from closed_forms import G0, G1
from mpmath import mpf, findroot
def zero(s, rho, a, q, n=4000):
    f = lambda D: (1-q)*G0(D, s, rho, a) + q*G1(D, s, rho)
    top = 1-mpf('1e-9'); xs = [s+(top-s)*k/n for k in range(1, n+1)]; v = [f(x) for x in xs]
    for k in range(n-1):
        if v[k]*v[k+1] <= 0: return findroot(f, (xs[k], xs[k+1]), solver='bisect')
