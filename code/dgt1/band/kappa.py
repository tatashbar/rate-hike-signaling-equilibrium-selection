import numpy as np
from scipy.integrate import quad
def kappa(B,C,a):
    s=1+C; c=(B+a*(1+C))/(1+a)
    Q=lambda p: B*B+a*C*C+a*C+(1+a)*p*p-(2*B+2*a*C+a)*p
    I,_=quad(lambda p:(1+a)*(c-p)/Q(p),s,c,epsabs=1e-14,epsrel=1e-12)
    return np.exp(-I)
if __name__=='__main__':
    for p in [(1.6,.1,1),(1.3,.1,.3),(1.8,.5,.5),(2.5,.3,3),(1.15,.05,1)]: print(p,kappa(*p))
