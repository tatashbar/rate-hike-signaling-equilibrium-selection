"""Check (imports no other program of the archive): build PBE profiles of three shapes with an Up local-IC branch above the
highest discontinuity b>=0 and test, at rates just below the top of the gap at b, the steps of the proof and an
own implementation of iterated D1 / D2 (deleters over survivors)."""
import numpy as np
from scipy.integrate import solve_ivp
def roots(D,a):
    disc=a*(a+4*D*(1-D)); um=((2*D+a)-np.sqrt(disc))/(2*(1+a)); up=((2*D+a)+np.sqrt(disc))/(2*(1+a)); return um,(D+a)/(1+a),up
def F(z,w,m,D,a): return (D*m-w)**2+a*(z-w)**2
def branch(D,a,z0,w0,z1):
    f=lambda z,w:[D*(D*z-w[0])/((D*z-w[0])+a*(z-w[0]))]
    s=solve_ivp(f,[z0,z1],[w0],dense_output=True,method='DOP853',rtol=1e-12,atol=1e-14); assert s.status==0; return s.sol
def build(kind,D,C,a,lo,hi,z1=None,z2=None,mp=None,n=40001):
    um,u0,up=roots(D,a); K=a*(1-up)
    z=np.linspace(lo,hi,n)
    if kind=='spool':   # Low branch below z1 (mirror of J8(iii)), pool [z1,z2] at (wp,mp) straddling 0, Up branch above
        wp=mp[1]; mp=mp[0]
        U1=F(z1,wp,mp,D,a); A=1+a; Bq=-2*(D*z1+a*z1); Cq=(D*z1)**2+a*z1**2-U1
        wl1=(-Bq-np.sqrt(Bq*Bq-4*A*Cq))/(2*A)
        sl=branch(D,a,-z1,-wl1,-lo)   # mirror: solve for -z
        Ub=F(z2,wp,mp,D,a); Cq=(D*z2)**2+a*z2**2-Ub; Bq=-2*(D*z2+a*z2)
        wR=(-Bq+np.sqrt(Bq*Bq-4*A*Cq))/(2*A)
        sp=branch(D,a,z2,wR,hi)
        z=np.unique(np.concatenate([z,[z1,z2]]))
        w=np.where(z<z1,-sl(np.clip(-z,-z1,-lo))[0],np.where(z<=z2,wp,sp(np.clip(z,z2,hi))[0])); m=np.where((z>=z1)&(z<=z2),mp,z)
        b=z2; wL,mL=wp,mp
    elif kind=='jump0':   # odd: mirrored Up branch below 0, jump at 0 with w(0+)=wR>0, Up branch above
        wR=z1  # parameter: right limit at 0
        sp=branch(D,a,0.0,wR,hi)
        z=np.unique(np.concatenate([z,[0.0]]))
        w=np.where(z>0,sp(np.clip(z,0,hi))[0],-sp(np.clip(-z,0,hi))[0]); m=z.copy()
        w[z==0]=wR; b=0.0; wL,mL=-wR,0.0
    else:               # conventional below z1, pool [z1,z2] at (wp,mp), Up branch above z2
        # indifference of z1: F_{z1}(wp,mp)=K z1^2, take root wp >= up*z1
        A=1+a; Bq=-2*(D*mp+a*z1); Cq=(D*mp)**2+a*z1**2-K*z1**2
        wp=(-Bq+np.sqrt(Bq*Bq-4*A*Cq))/(2*A); assert wp>=up*z1-1e-12
        Ub=F(z2,wp,mp,D,a)
        A=1+a; Bq=-2*(D*z2+a*z2); Cq=(D*z2)**2+a*z2**2-Ub
        wR=(-Bq+np.sqrt(Bq*Bq-4*A*Cq))/(2*A)
        sp=branch(D,a,z2,wR,hi)
        z=np.unique(np.concatenate([z,[z1,z2]]))
        w=np.where(z<z1,up*z,np.where(z<=z2,wp,sp(np.clip(z,z2,hi))[0])); m=np.where(z<z1,z,np.where(z<=z2,mp,z))
        b=z2; wL,mL=wp,mp
    U=F(z,w,m,D,a)
    assert np.all(np.diff(w)>=-1e-12), 'net rate not monotone'
    # on-path IC spot check: each type vs a sample of options
    opts=np.unique(np.round(np.c_[w,m],15),axis=0)[::50]
    ic=max((U[i]-F(z[i],opts[:,0],opts[:,1],D,a).min()) for i in range(0,len(z),97))
    return dict(z=z,w=w,m=m,U=U,b=b,wL=wL,mL=mL,wR=wR,D=D,C=C,a=a,lo=lo,hi=hi,ic=ic,u0=u0,up=up)
def wset(P,r):
    """weak-gain interval [l,h] in m (before cap to I), from Lemma intervals"""
    B=P['D']+P['C']; C,a,z,U=P['C'],P['a'],P['z'],P['U']; kap=B*B+a*C*C
    mu=((B+a*C)*r-a*C*z)/kap; rho2=(U-a*(P['D']*r-B*z)**2/kap)/kap
    ok=rho2>=0; rho=np.sqrt(np.where(ok,rho2,0))
    return np.where(ok,mu-rho,np.inf),np.where(ok,mu+rho,-np.inf)
def gain(P,r,mm):
    B=P['D']+P['C']; return P['U']-((B*mm-r)**2+P['a']*(P['z']+P['C']*mm-r)**2)
def iterate(P,r,rule='D1',maxit=20):
    l,h=wset(P,r); n=len(l); alive=np.ones(n,bool); M=(P['lo'],P['hi'])
    for k in range(maxit):
        wl=np.maximum(l,M[0]); wh=np.minimum(h,M[1]); ne=alive&(wl<=wh)
        dele=alive&~ne
        idx=np.where(alive)[0]
        # strict sets of alive others (deleters over survivors)
        sl,sh=l[idx],h[idx]
        if rule=='D1':
            o=np.argsort(sl); sls=sl[o]; shs=sh[o]; ids=idx[o]
            # top-2 prefix max of h with ids
            best1=np.full(len(o),-np.inf); id1=np.full(len(o),-1); best2=np.full(len(o),-np.inf)
            b1=-np.inf;i1=-1;b2=-np.inf
            for j in range(len(o)):
                if shs[j]>b1: b2=b1; b1=shs[j]; i1=ids[j]
                elif shs[j]>b2: b2=shs[j]
                best1[j]=b1; id1[j]=i1; best2[j]=b2
            for i in np.where(ne)[0]:
                q=np.searchsorted(sls,wl[i],side='left')-1
                if q<0: continue
                hb=best1[q] if id1[q]!=i else best2[q]
                if hb>wh[i]: dele[i]=True
        else:  # D2: union of open intervals of others covers [wl,wh]
            o=np.argsort(sl); sls=sl[o]; shs=shs_=sh[o]; ids=idx[o]
            for i in np.where(ne)[0]:
                cur=wl[i]; covered=False; j=0
                # greedy: extend coverage using intervals with left < cur
                reach=-np.inf; jj=0
                while True:
                    while jj<len(o) and sls[jj]<cur:
                        if ids[jj]!=i: reach=max(reach,shs[jj])
                        jj+=1
                    if reach>wh[i]: covered=True; break
                    if reach<=cur: break
                    cur=reach
                if covered: dele[i]=True
        keep=alive&~dele
        if not keep.any(): break
        newM=(P['z'][keep].min(),P['z'][keep].max())
        if keep.sum()==alive.sum(): break
        alive,M=keep,newM
    ms=np.linspace(M[0],M[1],400) if M[1]>M[0] else np.array([M[0]])
    best=min(gain(P,r,mm).max() for mm in ms)
    return M,k+1,best
def run(name,P,fs=(1e-2,1e-3)):
    b,C=P['b'],P['C']; rL=P['wL']+C*P['mL']; rR=P['wR']+C*b; z=P['z']
    print('%s: b=%.4f  m_L=%.4f  P_R=%.4f  P_R+aQ_R=%.4f  IC viol=%.1e'%(name,b,P['mL'],P['D']*b-P['wR'],(1+P['a'])*(P['u0']*b-P['wR']),P['ic']))
    for f in fs:
        r=rR-f*(rR-(P['wL']+C*b))
        mmin=(r-P['wR'])/C; mplus=(r-P['wL'])/C
        l,h=wset(P,r); ib=np.argmin(abs(z-b)); lb=l[ib]
        g_lo=gain(P,r,P['lo'])[ib]; g_bb=gain(P,r,b)[ib]
        far=abs(z-b)>1e-7
        gl=gain(P,r,lb); worst=gl[far].max()
        # types above b deleted? check J3 sign condition P(t)(r-r_t)>=0 for t>b
        above=z>b; Pt=P['D']*z-P['w']; rt=P['w']+C*z
        j3=np.all((Pt[above]*(r-rt[above]))>=0)
        res=[iterate(P,r,rule) for rule in ('D1','D2')]
        print('  f=%g: (I1) g_b(b)=%.2e  (I2) g_b(lo)=%.2e  m-=%.4f < l=%.4f < m+=%.4f: %s  max_{t!=b} g_t(l)=%.2e  J3 deletes all t>b: %s'%(
            f,g_bb,g_lo,mmin,lb,mplus,mmin<lb<mplus,worst,j3))
        for rule,(M,k,best) in zip(('D1','D2'),res):
            print('     iterated %s: hull [%.6f,%.6f] after %d rounds, min over hull of max gain %.2e -> %s'%(rule,M[0],M[1],k,best,'FAILS' if best>0 else 'deters'))
if __name__=='__main__':
    run('pool, conv below, Up above (noselCall-like)', build('pool',0.2,0.3,1.0,-1,1,z1=0.25,z2=0.35,mp=0.3))
    run('pool straddling 0, Low branch below', build('spool',0.6,0.25,2.0,-1,1,z1=-0.05,z2=0.12,mp=(0.04,0.02)))
    run('jump at b=0, odd', build('jump0',0.3,0.4,1.0,-1,1,z1=0.15))
    run('pool, large C/D', build('pool',0.1,0.8,0.5,-0.5,1,z1=0.3,z2=0.36,mp=0.33))
    run('pool, small C/D', build('pool',0.7,0.02,3.0,-1,1,z1=0.4,z2=0.46,mp=0.43))
