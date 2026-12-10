# Self-consistent integer step counts for the Krawczyk certificates of M_N.
#
# Definition certified here: the step counts of every through-zero lambda path are the ones the formula gives
# AT THE STATE x, i.e. ceil(K|m0(x)|/2) and ceil(K(2-|m0(x)|)/2) (both clamped below by 1, as in Disc.path_nodes),
# with m0(x) the zero of Delta at the prior node.  For every case:
#   1. start from the saved certified centre; repeat {counts := formula at x; Newton for the map with those
#      counts frozen} until the counts at the Newton fixed point equal the counts used (report a cycle);
#   2. Krawczyk test (r13_krawczyk.krawczyk) around that fixed point, same radius as cert_all.py, those counts;
#   3. rigorous count constancy on the certified box X = xbar +- r: the zero m0 of Delta is enclosed over the
#      whole box by the sign check Delta(m0-dl) < 0 < Delta(m0+dl) (as in Disc.stage); t = K|M0|/2 is
#      evaluated in outward-rounded IA; the counts are constant on X iff [t.lo,t.hi] contains no integer
#      (ceil t and ceil(K-t) = K - floor t both constant).  Reported: min over nodes of the distance of the
#      enclosure of t from the nearest integer.  It is also checked that the counts so obtained are exactly
#      the frozen counts used in the Krawczyk test, and that path kinds and the sign of m0 are constant on X.
#      Extra (all-zeros check): Delta < 0 on [-2, M0'.lo] and Delta > 0 on [M0'.hi, 2] over the box, by adaptive
#      bisection, with M0' = M0 widened on each side by max(1e-9, width of M0); so every zero of Delta on [-2,2] lies in M0' and the counts are
#      the same whichever zero is meant; the distance is also reported for M0'.
#   4. if 1-3 pass: re-read every quantity cert_all.py reports, on the new certified box.
# Also, step 3 is run on the EXISTING certified box (saved centre, cert_all radius, counts at the saved centre).
#
# Run:  python3 -I mn_selfcons.py [all|grids|batch|<label substring>] [NPROC]
import sys,os,json,time,hashlib
HERE=os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0,HERE)
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA, Dual
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import krawczyk, read_off
from r13_post import iii_fine
SUB=32; EPS_ABS=1e-9

GRIDS=[(32,40,1e-9,'r13_x_32_40.npy'),(32,80,1e-9,'r13_x_32_80.npy'),(48,60,1e-10,'r13_x_48_60.npy'),
       (64,40,1e-10,'r13_x_64_40.npy'),(64,80,1e-10,'r13_x_64_80.npy'),(64,160,1e-10,'r17_x_64_160.npy')]
BATCH_R={(0.5,0.1):1e-9,(0.5,0.4):1e-10,(0.5,0.7):1e-10,(0.5,0.95):1e-10}
CASES=[('grid %d/%d'%(Np,K),0.5,0.1,Np,K,r0,xf) for Np,K,r0,xf in GRIDS]
CASES+=[('rho=%s f=%s'%(rho,f),rho,f,32,40,BATCH_R.get((rho,f),1e-9),'r14_x_%s_%s.npy'%(rho,f))
        for rho in (0.5,0.7,0.9) for f in (0.1,0.4,0.7,0.95)]

def mk(rho,f,Np,K): rr=Fr(str(rho)); return Disc(rho=rr,q=qof(rho,f),Np=Np,K=K,Na=2*K+1)
def segs_key(M):
    return {int(j):tuple(tuple(tuple(t) for t in seg) for seg in v) for j,v in M.segs.items()}
def tz_counts(M):
    """through-zero nodes -> (count on side +1, count on side -1)"""
    out={}
    for j,v in M.segs.items():
        if not isinstance(v[0][0][0],str): continue
        out[int(j)]=tuple(sum(int(t[2]) for t in seg if isinstance(t[0],str)) for seg in v)
    return out
def counts_at(rho,f,Np,K,x):
    M=mk(rho,f,Np,K); M.segs={}; Fv,J,k=M.F(IA.c(x)); return M,Fv,J,k

# ---------------- step 1 ----------------
def selfconsistent(rho,f,Np,K,x,maxouter=10,tol=1e-14,log=None):
    hist=[]; x=x.copy(); newton_total=0
    for outer in range(maxouter):
        M,Fv,J,k=counts_at(rho,f,Np,K,x); key=segs_key(M); c=tz_counts(M)
        if hist and key==hist[-1][0]:
            return dict(converged=True,outer=outer,newton_steps=newton_total,history=[h[1] for h in hist]),M,x
        if any(key==h[0] for h in hist):
            return dict(converged=False,cycle=True,outer=outer,newton_steps=newton_total,history=[h[1] for h in hist]+[c]),M,x
        hist.append((key,c))
        # Newton with these counts frozen (M.segs stays as set at x)
        r=Fv.mid; res=[float(abs(r).max())]
        for i in range(12):
            if res[-1]<tol: break
            x=x-np.linalg.solve(J.mid,r); newton_total+=1
            Fv,J,_=M.F(IA.c(x)); r=Fv.mid; res.append(float(abs(r).max()))
        if log: log('    outer %d: counts used differ from start at %s; Newton residuals %s'%(outer,
                    {j:v for j,v in c.items() if hist[0][1].get(j)!=v} if outer else '-', ['%.1e'%v for v in res]))
    return dict(converged=False,cycle=False,outer=maxouter,newton_steps=newton_total,history=[h[1] for h in hist]),M,x

# ---------------- step 3 ----------------
def delta_on(M,Pd,sl,p,lo,hi,side):
    """IA enclosure of Delta over m in [lo_i,hi_i] (arrays, all on one side) and over the box: the intersection of
    the natural extension and the mean-value form Delta(c) + Delta_m([lo,hi]) ([lo,hi]-c), with Delta_m enclosed by
    forward differentiation in m (Pi held as the box, its gradient set to zero; clip01 kinks give the hull with 0)"""
    a=np.asarray(lo,float); b=np.asarray(hi,float); n=M.n; mI=IA(a,b)
    nat=M.WG(Pd,sl,p,Dual.const(mI,n),side)[3].v
    c=0.5*(a+b); c=np.minimum(np.maximum(c,a),b)
    Dc=M.WG(Pd,sl,p,Dual.const(IA(c,c),n),side)[3].v
    z=lambda D: Dual(D.v,IA(np.zeros(D.v.lo.shape+(1,)),np.zeros(D.v.lo.shape+(1,))))
    one=np.ones(a.shape+(1,))
    g=M.WG(z(Pd),z(sl),p,Dual(mI,IA(one,one)),side)[3].g; g=IA(g.lo[...,0],g.hi[...,0])
    mv=Dc+g*(mI-IA(c,c))
    return IA(np.maximum(nat.lo,mv.lo),np.minimum(nat.hi,mv.hi))
def m0_enclosure(M,X,j):
    """as Disc.stage: float zero at the box midpoint, then the sign check over the box"""
    n=M.n; Pd=M.PiD(X[:n]); sl=M.slopes(Pd); p=M.pc[j]
    M.PiDmid=M.PiD(IA.c(X[:n].mid)); M.slmid=M.slopes(M.PiDmid)
    d2,dm2=M.edges(Pd,p)
    if not (dm2.v.hi<0 and d2.v.lo>0): return None,'kind not tz on whole box'
    f=lambda mv: float(M.WG(M.PiDmid,M.slmid,IA.c(float(p.mid)),Dual.const(np.array([mv]),n))[3].v.mid[0])
    if f(1e-12)<0: a_,b_=1e-12,2-1e-9
    elif f(-1e-12)>0: a_,b_=-2+1e-9,-1e-12
    else: return None,'m0 at 0'
    fa=f(a_)
    for _ in range(100):
        c_=(a_+b_)/2
        if (f(c_)<0)==(fa<0): a_=c_
        else: b_=c_
    m0=(a_+b_)/2; dl=1e-15
    for _ in range(200):
        lo_=M.WG(Pd,sl,p,Dual.const(np.array([m0-dl]),n))[3].v.hi[0]
        hi_=M.WG(Pd,sl,p,Dual.const(np.array([m0+dl]),n))[3].v.lo[0]
        if lo_<0<hi_: break
        dl*=1.5
    else: return None,'bracket failed'
    if (m0-dl)*(m0+dl)<=0: return None,'enclosure straddles 0'
    return (m0-dl,m0+dl,Pd,sl,p),None
def all_zeros_in(M,Pd,sl,p,a,b,maxdepth=60):
    """rigorous: Delta<0 on [-2,a] and Delta>0 on [b,2] over the box (adaptive bisection, sides split at 0)"""
    todo=[]
    w0=max(b-a,1e-9)*0.5; q=0.25
    def add(lo,hi,want):
        # pieces whose width is q times their distance from the excluded interval [a,b] (geometric toward it)
        if hi<=lo: return
        if lo<0<hi: add(lo,0.0,want); add(0.0,hi,want); return
        if want<0:   # [lo,hi] left of a: distances a-hi .. a-lo
            d=max(a-hi,w0); pts=[hi]
            while pts[-1]>lo: d0=a-pts[-1]; pts.append(max(lo,pts[-1]-min(0.01,q*max(d0,w0))))
            pts=pts[::-1]
        else:
            pts=[lo]
            while pts[-1]<hi: d0=pts[-1]-b; pts.append(min(hi,pts[-1]+min(0.01,q*max(d0,w0))))
        todo.extend([(pts[i],pts[i+1],want,0) for i in range(len(pts)-1)])
    E=1e-6
    add(-2.0+E,a,-1); add(b,2.0-E,+1)
    # the two end pieces |m| in [2-E,2]: G = Pi_N(R(m-+1+p)) +- W (2-+m) R/2 with |W| <= max|cell slope|
    # (sum of |seg| = F(1)-F(0) = 1, seg one-signed), so Delta = m/2 - (b/k) G is enclosed directly
    smax=float(np.maximum(np.abs(sl.v.lo),np.abs(sl.v.hi)).max())
    for side,want in ((+1,+1),(-1,-1)):
        mI=IA(np.array([2.0-E]),np.array([2.0])) if side>0 else IA(np.array([-2.0]),np.array([-2.0+E]))
        y=(mI-side*1.0+p)*M.R
        Gi=M.interp(Pd,Dual.const(y,M.n)).v+IA(np.array([-smax]),np.array([smax]))*IA(np.array([0.0]),np.array([E]))*(M.R*0.5)
        Dv=mI*0.5-Gi*M.bk
        if not (Dv.lo[0]>0 if want>0 else Dv.hi[0]<0): return False,0
    nev=0
    while todo:
        L=np.array([t[0] for t in todo]); H=np.array([t[1] for t in todo]); W=np.array([t[2] for t in todo]); D=np.array([t[3] for t in todo])
        side=np.where(H<=0,-1,1); fail=[]
        for sd in (-1,1):
            ii=np.where(side==sd)[0]
            if len(ii)==0: continue
            for c0 in range(0,len(ii),256):
                jj=ii[c0:c0+256]; v=delta_on(M,Pd,sl,p,L[jj],H[jj],sd); nev+=len(jj)
                ok=np.where(W[jj]<0,v.hi<0,v.lo>0)
                fail.extend(jj[~ok].tolist())
        todo=[]
        for i in fail:
            if D[i]>=maxdepth: return False,nev
            mid=0.5*(L[i]+H[i]); todo+= [(L[i],mid,W[i],D[i]+1),(mid,H[i],W[i],D[i]+1)]
    return True,nev
def tdist(K,lo,hi):
    """t = K|m|/2 over m in [lo,hi] (one sign) in outward IA; returns t interval, floor, distance to nearest integer"""
    a,b=(lo,hi) if lo>0 else (-hi,-lo)
    t=IA(np.array([a]),np.array([b]))*IA.c(np.array([float(K)]))*0.5
    tl,th=float(t.lo[0]),float(t.hi[0]); fl=np.floor(tl)
    if np.floor(th)!=fl or tl==fl: return (tl,th),None,0.0
    return (tl,th),int(fl),float(min(tl-fl,fl+1-th))
def count_constancy(M,X,frozen_segs,allzeros=True):
    K=M.K; rows={}; ok=True; dmin=np.inf; dmin_w=np.inf; az_all=True
    for j,v in sorted(frozen_segs.items()):
        if not isinstance(v[0][0][0],str):
            continue
        enc,err=m0_enclosure(M,X,j)
        if enc is None: rows[j]=dict(error=err); ok=False; continue
        lo,hi,Pd,sl,p=enc
        (tl,th),fl,dist=tdist(K,lo,hi)
        row=dict(m0=[lo,hi],t=[tl,th],dist=dist)
        if fl is None: row['integer_in_enclosure']=True; ok=False
        else:
            c_cross=max(1,fl+1); c_other=max(1,K-fl)           # ceil t, ceil(K-t) for t in (fl,fl+1)
            sgn=1 if lo>0 else -1
            exp=[]
            for side in (+1,-1):
                if sgn*side<0: exp.append(((('m0',0.0,c_cross)),(0.0,2.0*side,K)))
                else: exp.append(((('m0',2.0*side,c_other)),))
            fz=tuple(tuple(tuple(t) for t in seg) for seg in v)
            row['counts']=[c_cross,c_other]; row['match_frozen']=(fz==tuple(exp))
            if not row['match_frozen']: ok=False
        dmin=min(dmin,dist)
        if allzeros:
            w=max(EPS_ABS,hi-lo); A,B=lo-w,hi+w
            if lo>0: A=max(A,1e-300)
            else: B=min(B,-1e-300)
            az,nev=all_zeros_in(M,Pd,sl,p,A,B)
            (_,_),flw,distw=tdist(K,A,B)
            row.update(allzeros_ok=az,allzeros_widen=w,allzeros_dist=distw if flw==fl else 0.0,allzeros_evals=nev)
            az_all=az_all and az and flw==fl; dmin_w=min(dmin_w,row['allzeros_dist'])
        rows[j]=row
    return dict(ok=ok,min_dist=float(dmin),allzeros_ok=az_all,allzeros_min_dist=float(dmin_w),nodes=rows)

# ---------------- step 4 ----------------
def readoff(M,X):
    o={}; ro=read_off(M,X); o.update(ro)
    o['D3iii_margin_cell']=o.pop('D3iii_margin'); o['D3iii_margin_sub']=iii_fine(M,X,SUB)
    n=M.n; Pi=X[:n]; Xs=X[n:]; s=(Pi[1:]-Pi[:-1])/M.dp; sx=(Xs[1:]-Xs[:-1])/M.dp
    o['Xslope_min_direct']=float(sx.lo.min()); o['Xslope_min_via_z']=float(o['z_min']-float(M.sg.hi)*o['slope_hi'])
    o['D3i']=bool(s.hi.max()<M.psis.lo); o['D3ii']=bool(s.lo.min()>-M.psis.hi); o['slope_pos']=bool(s.lo.min()>0)
    o['z_pos']=bool(o['z_min']>0); o['D3iii_sub_pos']=bool(o['D3iii_margin_sub']>0)
    return o

def run_case(c):
    label,rho,f,Np,K,r0,xf=c; t0=time.time(); L=[]
    log=lambda s: L.append(s)
    xs=np.load(xf); sha=hashlib.sha256(open(xf,'rb').read()).hexdigest()[:16]
    o=dict(case=label,rho=rho,f=f,grid='%d/%d'%(Np,K),centre=xf,centre_sha256_16=sha,r=r0)
    # step 3 on the EXISTING certified box (saved centre, counts at the saved centre)
    M0,_,_,_=counts_at(rho,f,Np,K,xs); fz0={int(j):v for j,v in M0.segs.items()}
    o['existing_box']=count_constancy(M0,IA(xs-r0,xs+r0),fz0)
    o['counts_at_saved_centre']={str(j):v for j,v in tz_counts(M0).items()}
    # step 1
    sc,M,x=selfconsistent(rho,f,Np,K,xs,log=log)
    o['selfcons']=dict(sc,history=[{str(j):v for j,v in h.items()} for h in sc['history']])
    o['centre_moved']=float(np.abs(x-xs).max()); o['counts_final']={str(j):v for j,v in tz_counts(M).items()}
    cs=tz_counts(M0); cf=tz_counts(M)
    o['counts_changed_from_saved_centre']={str(j):[list(cs.get(j,())),list(v)] for j,v in cf.items() if cs.get(j)!=v}
    np.save('mn_x_%s.npy'%label.replace(' ','_').replace('/','_').replace('=',''),x)
    if not sc['converged']:
        o['PASS']=False; o['secs']=time.time()-t0; return o,L
    # step 2
    r=np.full(len(x),r0); fz={int(j):v for j,v in M.segs.items()}
    ok,lhs,FX,kinds,ks,res,aB=krawczyk(M,x,r)
    assert {int(j):v for j,v in M.segs.items()}==fz      # counts stayed frozen through the test
    o.update(krawczyk_ok=bool(ok),ratio=float((lhs/r).max()),normB=float(aB.sum(1).max()),residual=res,
             kinds=''.join(k[0] for k in kinds),kraw_secs=ks)
    if ok:
        X=IA(x-r,x+r)
        o['new_box']=count_constancy(M,X,fz)                  # step 3
        o.update(readoff(M,X))                               # step 4
        o['PASS']=bool(o['new_box']['ok'] and o['D3i'] and o['D3ii'] and o['D3iii_sub_pos'] and o['slope_pos'] and o['z_pos'])
    else: o['PASS']=False
    o['secs']=time.time()-t0
    return o,L

def fmt(o):
    s='%-16s '%o['case']
    sc=o['selfcons']
    s+='counts %s (outer %d, %d Newton steps, |dx|=%.1e)'%('converged' if sc['converged'] else ('CYCLE' if sc.get('cycle') else 'NOT converged'),
        sc['outer'],sc['newton_steps'],o['centre_moved'])
    if o['counts_changed_from_saved_centre']: s+=' changed vs saved centre %s'%o['counts_changed_from_saved_centre']
    if 'krawczyk_ok' in o: s+=' | Kraw %s ratio=%.4f r=%.0e'%('PASS' if o['krawczyk_ok'] else 'FAIL',o['ratio'],o['r'])
    eb=o['existing_box']; s+=' | existing box: counts const %s dist %.4f allzeros %s'%(eb['ok'],eb['min_dist'],eb['allzeros_ok'])
    if 'new_box' in o:
        nb=o['new_box']; s+=' | new box: counts const %s (match frozen) dist %.4f allzeros %s dist %.4f'%(nb['ok'],nb['min_dist'],nb['allzeros_ok'],nb['allzeros_min_dist'])
        s+='\n%-16s Pi\' in [%.6f, %.6f] = [%.5f, %.5f] psi* | Ups=%.3e psi* | z_min=%.6f | D3iii cell %+.6f sub(%d) %+.6f | PC_dev=%.2e | X\' >= %.6f (direct), %.6f (via z) | %s (%.0fs)'%(
            '',o['slope_lo'],o['slope_hi'],o['L_over_psi'],o['S_over_psi'],o['Ups_over_psi'],o['z_min'],o['D3iii_margin_cell'],SUB,
            o['D3iii_margin_sub'],o['PC_dev'],o['Xslope_min_direct'],o['Xslope_min_via_z'],'PASS' if o['PASS'] else 'FAIL',o['secs'])
    return s

if __name__=='__main__':
    which=sys.argv[1] if len(sys.argv)>1 else 'all'; NP=int(sys.argv[2]) if len(sys.argv)>2 else 4
    cases=[c for c in CASES if which=='all' or (which=='grids' and c[0].startswith('grid')) or (which=='batch' and c[0].startswith('rho')) or which in c[0]]
    TAG='' if which=='all' else '_'+which.replace(' ','_').replace('/','_').replace('=','')
    LOG=open('mn_selfcons%s.log'%TAG,'w')
    def log(s): print(s,flush=True); LOG.write(s+'\n'); LOG.flush()
    log('mn_selfcons.py: self-consistent step counts; Krawczyk at the cert_all radius; count constancy on the box; read-off (sub-cells=%d)'%SUB)
    T0=time.time()
    import multiprocessing as mp
    # longest first
    order=sorted(range(len(cases)),key=lambda i:-cases[i][3]*cases[i][4])
    with mp.get_context('fork').Pool(NP) as pool:
        res=dict(zip(order,pool.map(run_case,[cases[i] for i in order],chunksize=1)))
    out=[]
    for i in range(len(cases)):
        o,L=res[i]; out.append(o); log(fmt(o))
        for s in L: log(s)
    # summaries in the format of cert_all.py, compared with cert_all.json
    def summ(Lst,key,fn): v=[d[key] for d in Lst if d.get('krawczyk_ok')]; return fn(v) if v else None
    S={}
    G=[o for o in out if o['case'].startswith('grid')]; B=[o for o in out if o['case'].startswith('rho')]
    keys=[('slope_lo_min','slope_lo',min),('slope_hi_max','slope_hi',max),('L_over_psi_min','L_over_psi',min),('S_over_psi_max','S_over_psi',max),
          ('Ups_over_psi_max','Ups_over_psi',max),('z_min_min','z_min',min),('D3iii_cell_min','D3iii_margin_cell',min),('D3iii_sub_min','D3iii_margin_sub',min),
          ('PC_dev_max','PC_dev',max),('Xslope_direct_min','Xslope_min_direct',min),('Xslope_via_z_min','Xslope_min_via_z',min)]
    for name,Lst in (('grids',G),('batch',B)):
        if Lst: S[name]=dict(all_pass=all(d['PASS'] for d in Lst),failures=[d['case'] for d in Lst if not d['PASS']],**{k:summ(Lst,kk,fn) for k,kk,fn in keys})
    for rho in (0.5,0.7,0.9):
        Lst=[d for d in B if d['rho']==rho]
        if Lst: S['batch_rho_%s'%rho]=dict(D3iii_cell_min=summ(Lst,'D3iii_margin_cell',min),D3iii_sub_min=summ(Lst,'D3iii_margin_sub',min),
                                          D3iii_cell_max=summ(Lst,'D3iii_margin_cell',max),D3iii_sub_max=summ(Lst,'D3iii_margin_sub',max))
    S['counts_constant_all']=all(d.get('new_box',{}).get('ok',False) for d in out)
    S['min_dist_new_boxes']=min(d['new_box']['min_dist'] for d in out if 'new_box' in d) if any('new_box' in d for d in out) else None
    S['min_dist_existing_boxes']=min(d['existing_box']['min_dist'] for d in out)
    log('--- summary ---'); log(json.dumps(S,indent=1))
    try:
        old=json.load(open('cert_all.json'))['summary']; diff={}
        for sec,v in S.items():
            if sec in old and isinstance(v,dict):
                for k,val in v.items():
                    if k in old[sec] and old[sec][k]!=val: diff['%s.%s'%(sec,k)]=[old[sec][k],val]
        log('--- summary entries that differ from cert_all.json [old, new] ---'); log(json.dumps(diff,indent=1))
        S['diff_vs_cert_all']=diff
    except Exception as e: log('no comparison: %s'%e)
    log('total %.0fs'%(time.time()-T0))
    json.dump(dict(script='mn_selfcons.py',sub_cells=SUB,cases=out,summary=S),open('mn_selfcons%s.json'%TAG,'w'),indent=1,default=lambda z: z.item() if hasattr(z,'item') else str(z))
