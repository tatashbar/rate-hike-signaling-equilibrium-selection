# Choose y and epsilon exactly as in Proposition noselCall (epsilon = half the bound) and run the exact checks.
import numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_allC import check
pts=[(.5,.3,1),(.5,.1,1),(.5,.001,1),(.5,.45,1),(.9,.2,.1),(.3,.05,5),(.7,.6,20),(.2,.19,.05),(.8,.76,.25),(.95,.05,2)]
for (B,C,a) in pts:
    D=B-C; u=((2*D+a)+np.sqrt((2*D+a)**2-4*(1+a)*D*D))/(2*(1+a)); c=C+u; b=(1+a)*u-D-a
    den=D*D+C*((1+a)*u-a); xi=2*b*u/den; zeta=D*D*c/(u*den)
    y=0.6/(1+xi); A=(u-D)*y
    eb=min((1-zeta)/(1+zeta)*y, D*A/(a*u), A/np.sqrt(a*u), 1/(1+xi)-y); e=0.5*eb
    r=check(B,C,a,y,e,n=6001)
    print("B=%.2f C=%.3f a=%.2f C/D=%.2f y=%.4f eps=%.2e | in_pool %s icv %.1e witness %.2e D1 %s D2 %s"%(B,C,a,C/D,y,e,r['in_pool'],r['icv'],r['witness_margin'],r['D1'],r['D2']),flush=True)
