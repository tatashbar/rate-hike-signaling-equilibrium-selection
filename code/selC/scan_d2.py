import numpy as np, sys
from d1exact import d1_rate,d2_rate
B,a=float(sys.argv[1]),float(sys.argv[2])
L=lambda C,r,m,z:(B*m-r)**2+a*(z+C*m-r)**2
for C in [0.01,0.1,0.2,0.3,0.4]:
    if C>=B: continue
    D=B-C; up=((2*D+a)+np.sqrt((2*D+a)**2-4*(1+a)*D*D))/(2*(1+a)); cp=C+up
    res=[]
    for zc in [0.1,0.3,0.5,0.7,-0.5]:
        for wd in [0.002,0.01,0.05,0.1]:
            z1,zh=zc-wd/2,zc+wd/2; s=zc; wp=up*s; rhs=a*up*z1*zh-a*up**2*s**2
            if rhs<0: continue
            for sg in (-1,1):
                mp=(wp+sg*np.sqrt(rhs))/D
                if not (z1<mp<zh): continue
                rp=wp+C*mp
                zs=np.unique(np.r_[np.linspace(-1,1,8001),np.linspace(z1,zh,801)]); inn=(zs>=z1)&(zs<=zh)
                U=np.where(inn,L(C,rp,mp,zs),a*(1-up)*zs**2)
                off=np.r_[cp*z1+(rp-cp*z1)*np.r_[1e-7,np.linspace(0,1,60)[1:-1],1-1e-7],rp+(cp*zh-rp)*np.r_[1e-7,np.linspace(0,1,60)[1:-1],1-1e-7]]
                d1=all(d1_rate(B,C,a,zs,U,r,-1,1)['deterred'] for r in off)
                d2=all(d2_rate(B,C,a,zs,U,r,-1,1)['deterred'] for r in off)
                res.append("[%.3f,%.3f]%s/%s"%(z1,zh,'S' if d1 else 'k','S' if d2 else 'k'))
    print("C=%.2f"%C," ".join(res))
