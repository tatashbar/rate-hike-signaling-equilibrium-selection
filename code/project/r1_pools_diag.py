import numpy as np
from scipy.optimize import brentq
B,a=0.5,1.0
km=((2*B+a)-np.sqrt(a*a+4*a*B*(1-B)))/(2*B)
L=lambda r,m,z:(B*m-r)**2+a*(z-r)**2
FI=lambda z:(B+a)*z/(1+a)
cnt={'no_rp':0,'no_r2':0,'r2>FI':0,'ok_local':0}
for z1 in np.linspace(0.05,0.8,40):
  for z2 in np.linspace(z1+0.01,0.99,40):
    mp=(z1+z2)/2; r1=B*z1/km; U1=L(r1,z1,z1)
    # z1 indifferent: L(rp,mp,z1)=U1, rp>r1 ; L quadratic in rp
    # (1+a) rp^2 -2(B mp + a z1) rp + (B mp)^2 + a z1^2 - U1 = 0
    A2=1+a; B2=-2*(B*mp+a*z1); C2=(B*mp)**2+a*z1**2-U1
    d=B2*B2-4*A2*C2
    rps=[x for x in ([(-B2+np.sqrt(d))/(2*A2),(-B2-np.sqrt(d))/(2*A2)] if d>=0 else []) if x>r1+1e-12]
    if not rps: cnt['no_rp']+=1; continue
    any_r2=False; fi_fail=True
    for rp in rps:
        U2=L(rp,mp,z2)
        A3=1+a; B3=-2*(B*z2+a*z2); C3=(B*z2)**2+a*z2**2-U2; d3=B3*B3-4*A3*C3
        r2s=[x for x in ([(-B3+np.sqrt(d3))/(2*A3),(-B3-np.sqrt(d3))/(2*A3)] if d3>=0 else []) if x>rp+1e-12]
        if r2s: any_r2=True
        if any(x<=FI(z2)+1e-12 for x in r2s): fi_fail=False
    if not any_r2: cnt['no_r2']+=1
    elif fi_fail: cnt['r2>FI']+=1
    else: cnt['ok_local']+=1
print(cnt)
