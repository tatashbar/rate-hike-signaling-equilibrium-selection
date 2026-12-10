# Brute-force D1 test of shape-I profiles (one jump, no origin reversal): Low = c_+ ray on z<0, c_- ray on (0,zh),
# jump at zh (w_a=u_- zh, w_b=2k zh - w_a), local-IC branch above (Up). Claim: D1 fails at every gap rate, any C>0.
import numpy as np, sys
def run(B,C,a,zh,lo=-1.0,hi=1.0,nz=1201,nr=60,nm=1201):
    D=B-C; s=np.sqrt(a*(a+4*D*(1-D))); up=((2*D+a)+s)/(2*(1+a)); um=((2*D+a)-s)/(2*(1+a)); k=(D+a)/(1+a)
    z=np.linspace(lo,hi,nz); w=np.where(z<0,up*z,um*z)
    wa=um*zh; wb=2*k*zh-wa
    # branch above zh: integrate w'=D(Dz-w)/((Dz-w)+a(z-w)) (Lemma 10(iv))
    zz=z[z>zh]; wbr=[]; wc=wb; zc=zh
    for zn in zz:
        h=(zn-zc)/20
        for _ in range(20):
            f=lambda Z,W: D*(D*Z-W)/((D*Z-W)+a*(Z-W))
            k1=f(zc,wc);k2=f(zc+h/2,wc+h*k1/2);k3=f(zc+h/2,wc+h*k2/2);k4=f(zc+h,wc+h*k3)
            wc+=h*(k1+2*k2+2*k3+k4)/6; zc+=h
        wbr.append(wc)
    w[z>zh]=wbr
    U=(D*z-w)**2+a*(z-w)**2
    m=np.linspace(lo,hi,nm); fails=0; tested=0; k2=B*B+a*C*C
    for r in np.linspace(wa+C*zh,wb+C*zh,nr+2)[1:-1]:
        tested+=1
        # exact weak-gain intervals W(z) (Lemma S2 / note 3): L = k2 (m-mu)^2 + a(Dr-Bz)^2/k2
        mu=((B+a*C)*r-a*C*z)/k2; gam=(U-a*(D*r-B*z)**2/k2)/k2
        ne=gam>=0; rad=np.sqrt(np.maximum(gam,0)); al=np.maximum(mu-rad,lo); be=np.minimum(mu+rad,hi); ne&=al<=be
        gfun=lambda mm: U-((B*mm-r)**2+a*(z+C*mm-r)**2)   # gains of all types at belief mm
        alive=np.zeros(nz,bool)
        for i in np.where(ne)[0]:
            cov=(gfun(al[i])>0)&(gfun(be[i])>0); cov[i]=False      # endpoint test (3.1), concavity in m
            alive[i]=not cov.any()
        L=(B*m[None,:]-r)**2+a*(z[:,None]+C*m[None,:]-r)**2; g=U[:,None]-L
        if alive.any():
            cand=(m>=z[alive].min()-1e-12)&(m<=z[alive].max()+1e-12)
            mm=np.concatenate([m[cand],z[alive]])
        else: mm=m
        G=U[:,None]-((B*mm[None,:]-r)**2+a*(z[:,None]+C*mm[None,:]-r)**2)
        deter=(G<=1e-12).all(axis=0)
        if not deter.any(): fails+=1
    return tested,fails
rng=np.random.default_rng(int(sys.argv[1])); tot=0
for i in range(int(sys.argv[2])):
    D=rng.uniform(0.02,0.9); a=10**rng.uniform(-1,1); C=10**rng.uniform(-1,1.3)*D; zh=rng.uniform(0.1,0.7)
    t,f=run(D+C,C,a,zh); tot+=(f==0)
    print('D=%.3f C/D=%.2f a=%.3g zh=%.2f: gap rates %d, D1 fails at %d'%(D,C/D,a,zh,t,f),flush=True)
print('profiles passing D1 at all tested gap rates:',tot)
