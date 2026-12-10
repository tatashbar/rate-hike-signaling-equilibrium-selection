# One-pass check of Theorem thm:E (six grids at rho=1/2, f=0.1) and Corollary cor:batch (twelve points, grid 32/40).
#
# For every case this script
#   1. loads the SAVED certified centre (.npy); it never re-solves the centre by Newton;
#   2. runs the Krawczyk test (r13_krawczyk.krawczyk) at the radius stated in the paper;
#   3. on that same certified box X = xbar +- r reads off, in outward-rounded interval arithmetic,
#      every quantity the paper states:
#        - slope bounds of Pi_N (min/max cell slope, and divided by psi*), D3(i)-(ii)
#        - Upsilon = total variation of Pi_N' (and Upsilon/psi*)
#        - min slope of X_N + sigma Pi_N (z_min)
#        - D3(iii) margin, cell-wide (r13_krawczyk.read_off: p ranges over a whole cell)
#        - D3(iii) margin with each cell split into SUB sub-cells (r13_post.iii_fine)
#        - PC_dev = deviation from X = (Pi - beta*Pibar)/kappa at the nodes
#        - slope ranges of Pi_N and X_N used by Proposition prop:G: direct min slope of X_N on the box,
#          and the bound z_min - sigma*max slope(Pi_N) quoted in the paper
#   4. writes one log (cert_all.log) and one JSON (cert_all.json) next to this script.
#
# Integer step counts.  M_N freezes the step counts ceil(K|m0|/2), ceil(K(2-|m0|)/2) of every through-zero
# path the first time T_N is evaluated (Disc.segs).  The original certificates (r13_solve.newton, r13_batch.py,
# r14_recert.py) never reset them, so they are frozen at the Newton STARTING point, not at the centre.
#   FREEZE=start  (default) freeze them as the original runs did: one evaluation at that starting point
#                 (r13_batch.init / r13_solve.init, from r6_gap_results.json); no Newton step is taken.
#                 For 64/160 (polished by r17_kn160.py from another file) they are frozen at the saved centre.
#   FREEZE=centre freeze them at the saved centre (the definition stated in the paper).
# In both modes the script checks rigorously, on the certified box, whether the frozen counts are the ones
# that ceil(K|m0|/2) gives at every point of the box (sign of Delta at the two integer breakpoints).
#
# Run from anywhere:  python3 -I cert_all.py [grids|batch|all] [SUB] [start|centre]   (default: all 32 start)
# The modules and .npy files it uses are copies, in ./project/, of code/project/ in the paper folder.
import sys,os,json,time,hashlib
HERE=os.path.dirname(os.path.abspath(__file__)); PROJ=HERE
os.chdir(PROJ); sys.path.insert(0,PROJ)
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import krawczyk, read_off
from r13_post import iii_fine
from r13_batch import init as init_batch
from r13_solve import init as init_grid

which=sys.argv[1] if len(sys.argv)>1 else 'all'
SUB=int(sys.argv[2]) if len(sys.argv)>2 else 32
FREEZE=sys.argv[3] if len(sys.argv)>3 else 'start'
assert FREEZE in ('start','centre')
TAG='' if (which=='all' and FREEZE=='start') else '_'+'_'.join([w for w in (which if which!='all' else '',FREEZE if FREEZE!='start' else '') if w])

# thm:E: radius 1e-9 on 32/., 1e-10 on the others; centres as saved by r13_solve.py / r17_kn160.py
GRIDS=[(32,40,1e-9,'r13_x_32_40.npy'),(32,80,1e-9,'r13_x_32_80.npy'),(48,60,1e-10,'r13_x_48_60.npy'),
       (64,40,1e-10,'r13_x_64_40.npy'),(64,80,1e-10,'r13_x_64_80.npy'),(64,160,1e-10,'r17_x_64_160.npy')]
# cor:batch: grid 32/40, radii of the certified boxes (r13_batch_*.json, r14_recert_*.json); centres saved by r14_recert.py
BATCH_R={(0.5,0.1):1e-9,(0.5,0.4):1e-10,(0.5,0.7):1e-10,(0.5,0.95):1e-10}
BATCH=[(rho,f,BATCH_R.get((rho,f),1e-9),'r14_x_%s_%s.npy'%(rho,f)) for rho in (0.5,0.7,0.9) for f in (0.1,0.4,0.7,0.95)]

LOG=open(os.path.join(HERE,'cert_all%s.log'%TAG),'w')
def log(s):
    print(s,flush=True); LOG.write(s+'\n'); LOG.flush()

def frozen_counts(M):
    """through-zero nodes: (sign of m0, k1 = frozen ceil(K|m0|/2)) read from the frozen segment structure"""
    out={}
    for j,v in M.segs.items():
        if not isinstance(v[0][0][0],str): continue          # anchored path
        sgn=-1 if len(v[0])==2 else +1                       # v[0] is side +1; two segments there <=> m0<0
        k1=[seg for seg in v if len(seg)==2][0][0][2]         # the segment m0 -> 0 has ceil(K|m0|/2) steps
        out[j]=(sgn,k1)
    return out
def counts_on_box(M,X):
    """rigorous: does the zero m0 of Delta lie in (2(k1-1)/K, 2k1/K] (times sign) for every point of the box?"""
    from r13_ia import Dual
    n=M.n; Pd=M.PiD(X[:n]); sl=M.slopes(Pd); bad=[]
    for j,(sgn,k1) in sorted(frozen_counts(M).items()):
        Kf=IA.c(np.array([float(M.K)]))
        ma=IA.c(np.array([0.0])) if k1==1 else IA.c(np.array([2.0*(k1-1)]))/Kf; mb=IA.c(np.array([2.0*k1]))/Kf
        if sgn>0: lo_m,hi_m=ma,mb
        else: lo_m,hi_m=IA(-mb.hi,-mb.lo),IA(-ma.hi,-ma.lo)
        # at |m| = 2 (k1 = K) the sign of Delta is the path-kind test 'tz', already decided on the whole box
        edge=(k1==M.K)
        ok_lo=True if (edge and sgn<0) else bool(M.WG(Pd,sl,M.pc[j],Dual.const(lo_m,n),sgn)[3].v.hi[0]<0)
        ok_hi=True if (edge and sgn>0) else bool(M.WG(Pd,sl,M.pc[j],Dual.const(hi_m,n),sgn)[3].v.lo[0]>0)
        okj=ok_lo and ok_hi
        if not okj: bad.append(int(j))
    return bad
def one(label,rho,f,Np,K,r0,xfile):
    t0=time.time()
    rr=Fr(str(rho)); M=Disc(rho=rr,q=qof(rho,f),Np=Np,K=K,Na=2*K+1)
    x=np.load(xfile); sha=hashlib.sha256(open(xfile,'rb').read()).hexdigest()[:16]
    assert x.shape==(2*Np,)
    # freeze the integer step counts (see the header); nothing is solved here
    if FREEZE=='start' and (Np,K)!=(64,160):
        x0=init_batch(rho,f,Np,float(rr/(1-rr))) if label.startswith('rho') else init_grid(Np)
        M.segs={}; M.F(IA.c(x0)); frozen_at='Newton starting point'
    else:
        M.segs={}; M.F(IA.c(x)); frozen_at='saved centre'
    fc=frozen_counts(M)
    Mc=Disc(rho=rr,q=qof(rho,f),Np=Np,K=K,Na=2*K+1); Mc.F(IA.c(x)); fcc=frozen_counts(Mc)
    differ={int(j):dict(frozen=fc[j][1],at_centre=fcc[j][1]) for j in fc if fc[j]!=fcc.get(j)}
    r=np.full(len(x),r0)
    ok,lhs,FX,kinds,ksecs,res,aB=krawczyk(M,x,r)
    o=dict(case=label,rho=rho,f=f,grid='%d/%d'%(Np,K),centre=xfile,centre_sha256_16=sha,r=r0,
           krawczyk_ok=ok,ratio=float((lhs/r).max()),normB=float(aB.sum(1).max()),residual=res,
           kinds=''.join(c[0] for c in kinds),kraw_secs=ksecs,counts_frozen_at=frozen_at,
           frozen_counts={int(j):v[1] for j,v in fc.items()},counts_differ_from_centre=differ)
    if ok:
        X=IA(x-r,x+r)                       # the certified box, exactly as used by the Krawczyk test
        o['counts_not_constant_on_box']=counts_on_box(M,X)
        ro=read_off(M,X); o.update(ro)
        o['D3iii_margin_cell']=o.pop('D3iii_margin')
        o['D3iii_margin_sub']=iii_fine(M,X,SUB); o['sub_cells']=SUB
        n=M.n; Pi=X[:n]; Xs=X[n:]; s=(Pi[1:]-Pi[:-1])/M.dp; sx=(Xs[1:]-Xs[:-1])/M.dp
        sg=float(M.sg.hi)
        o['Xslope_min_direct']=float(sx.lo.min())
        o['Xslope_min_via_z']=float(o['z_min']-sg*o['slope_hi'])   # the bound quoted for prop:G (sigma=1)
        o['psis_lo']=float(M.psis.lo); o['psis_hi']=float(M.psis.hi)
        o['D3i']=bool(s.hi.max()<M.psis.lo); o['D3ii']=bool(s.lo.min()>-M.psis.hi)
        o['slope_pos']=bool(s.lo.min()>0)
        o['z_pos']=bool(o['z_min']>0)
        o['D3iii_cell_pos']=bool(o['D3iii_margin_cell']>0); o['D3iii_sub_pos']=bool(o['D3iii_margin_sub']>0)
        o['PASS']=bool(ok and o['D3i'] and o['D3ii'] and o['D3iii_sub_pos'] and o['slope_pos'] and o['z_pos'])
    else:
        o['PASS']=False
    o['secs']=time.time()-t0
    if ok:
        log('%-22s r=%.0e Kraw PASS ratio=%.4f | Pi\' in [%.6f, %.6f] = [%.5f, %.5f] psi* | Ups=%.3e psi* | z_min=%.6f | '
            'D3iii cell %+.6f  sub(%d) %+.6f | PC_dev=%.2e | X\' >= %.6f (direct), %.6f (z-sigma*max Pi\') | %s (%.0fs)'%(
            label,r0,o['ratio'],o['slope_lo'],o['slope_hi'],o['L_over_psi'],o['S_over_psi'],o['Ups_over_psi'],o['z_min'],
            o['D3iii_margin_cell'],SUB,o['D3iii_margin_sub'],o['PC_dev'],o['Xslope_min_direct'],o['Xslope_min_via_z'],
            'PASS' if o['PASS'] else 'FAIL',o['secs']))
        if differ or o['counts_not_constant_on_box']:
            log('%-22s   step counts frozen at the %s differ from those at the centre at nodes %s; counts not constant on the box at nodes %s'%(
                '',frozen_at,differ,o['counts_not_constant_on_box']))
    else:
        log('%-22s r=%.0e Kraw FAIL ratio=%.4f residual %.1e (%.0fs); counts frozen at %s, differ from centre at %s'%(label,r0,o['ratio'],res,o['secs'],frozen_at,differ))
    return o

T0=time.time(); out=dict(script='cert_all.py',sub_cells=SUB,freeze=FREEZE,grids=[],batch=[])
log('cert_all.py: saved centres, Krawczyk at the paper radius, read-off on the certified box (sub-cells=%d, step counts frozen: %s)'%(SUB,FREEZE))
if which in ('all','grids'):
    log('--- thm:E, rho=0.5, f=0.1 ---')
    for Np,K,r0,xf in GRIDS:
        out['grids'].append(one('grid %d/%d'%(Np,K),0.5,0.1,Np,K,r0,xf))
if which in ('all','batch'):
    log('--- cor:batch, grid 32/40 ---')
    for rho,f,r0,xf in BATCH:
        out['batch'].append(one('rho=%s f=%s'%(rho,f),rho,f,32,40,r0,xf))

def summ(L,key,fn): return fn(d[key] for d in L if d.get('krawczyk_ok')) if any(d.get('krawczyk_ok') for d in L) else None
S={}
for name,L in (('grids',out['grids']),('batch',out['batch'])):
    if not L: continue
    S[name]=dict(all_pass=all(d['PASS'] for d in L),failures=[d['case'] for d in L if not d['PASS']],
                 slope_lo_min=summ(L,'slope_lo',min),slope_hi_max=summ(L,'slope_hi',max),
                 L_over_psi_min=summ(L,'L_over_psi',min),S_over_psi_max=summ(L,'S_over_psi',max),
                 Ups_over_psi_max=summ(L,'Ups_over_psi',max),z_min_min=summ(L,'z_min',min),
                 D3iii_cell_min=summ(L,'D3iii_margin_cell',min),D3iii_sub_min=summ(L,'D3iii_margin_sub',min),
                 PC_dev_max=summ(L,'PC_dev',max),Xslope_direct_min=summ(L,'Xslope_min_direct',min),
                 Xslope_via_z_min=summ(L,'Xslope_min_via_z',min))
for rho in (0.5,0.7,0.9):
    L=[d for d in out['batch'] if d['rho']==rho]
    if L: S['batch_rho_%s'%rho]=dict(D3iii_cell_min=summ(L,'D3iii_margin_cell',min),D3iii_sub_min=summ(L,'D3iii_margin_sub',min),
                                     D3iii_cell_max=summ(L,'D3iii_margin_cell',max),D3iii_sub_max=summ(L,'D3iii_margin_sub',max))
out['summary']=S; out['total_secs']=time.time()-T0
log('--- summary ---'); log(json.dumps(S,indent=1)); log('total %.0fs'%out['total_secs'])
json.dump(out,open(os.path.join(HERE,'cert_all%s.json'%TAG),'w'),indent=1)
