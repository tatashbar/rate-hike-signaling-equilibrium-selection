"""Coverage of Theorem NLSEL on the ten computed gap games (code/gap_calib/out/nl_*.json), all priors p >= 0
(the solutions are odd in p, and the reflection maps p to -p with the roles of ell_plus and ell_minus exchanged).
For a jump at b between separated stretches with Delta(b) > 0, Corollary (jumps) of NLSEL.tex gives failure of the three
iterated refinements whenever ell_plus(b) < min{2a Delta(b)/(1+a), G(b) - G(lo)}; mirror for Delta(b) < 0 with ell_minus
and min{2a|Delta(b)|/(1+a), G(hi) - G(b)}.  We report the bulges and classify uncovered types: width failures (a neighbourhood of m0,
reported as max distance to m0 and max |Delta|) and end failures (grid types next to lo or hi, where the
end term G(b)-G(lo) is below one grid step; see NOTES.md).
Run: cd /tmp && python3 -I <path>/coverage.py [stride]"""
import sys, os, json, glob, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from nl_stage import Game, bulges
STRIDE=int(sys.argv[1]) if len(sys.argv)>1 else 4
files=sorted(f for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gap_calib', 'out', 'nl_*.json')) if 'grid' not in f)
summary=[]
for f in files:
    g=Game(f); a=g.a; W=dict(max_ellp=0,max_ellm=0,max_ell_rel=0,nprior=0,n_types=0,n_unc=0,n_endfail=0,endfail_maxdist=0,width_maxdist_m0=0,width_maxabsDelta=0,width_anchored=0,radius_m0=0,radius_m0_absDelta=0)
    for i in range(g.NP//2,g.NP,STRIDE):
        S=g.stage_at(i); z,H,G=S['z'],S['H'],S['G']; K=H-G; Dl=z-K
        ellp,ellm,_,_=bulges(G,K)
        W['max_ellp']=max(W['max_ellp'],ellp.max()); W['max_ellm']=max(W['max_ellm'],ellm.max())
        W['max_ell_rel']=max(W['max_ell_rel'],max(ellp.max(),ellm.max())/(G.max()-G.min()))
        covp=ellp<np.minimum(2*a*Dl/(1+a),G-G[0]); covm=ellm<np.minimum(-2*a*Dl/(1+a),G[-1]-G)
        unc=np.where(Dl>0,~covp,np.where(Dl<0,~covm,True))
        # diagnose each uncovered type: 'w' = bulge exceeds the jump-width bound (small |Delta|, near m0),
        # 'e' = bulge exceeds the end term G(b)-G(lo) or G(hi)-G(b) only (types next to an end of I)
        widthfail=np.where(Dl>0,ellp>=2*a*Dl/(1+a),np.where(Dl<0,ellm>=-2*a*Dl/(1+a),True))
        endfail=unc&~widthfail
        if Dl.min()<0<Dl.max():
            # continuous estimate of the uncovered neighbourhood of m0: |Delta(b)| < ell(m0)(1+a)/(2a)
            m0=np.interp(0,Dl,z); ell0=max(np.interp(m0,z,ellp),np.interp(m0,z,ellm))
            dD=np.interp(m0,z,np.gradient(Dl,z)); thr=ell0*(1+a)/(2*a)
            W['radius_m0_absDelta']=max(W['radius_m0_absDelta'],float(thr)); W['radius_m0']=max(W['radius_m0'],float(thr/dD))
        W['n_unc']+=int(unc.sum()); W['n_types']+=len(z); W['n_endfail']+=int(endfail.sum())
        if endfail.any():
            W['endfail_maxdist']=max(W['endfail_maxdist'],float(min(np.abs(z[endfail]-z[0]).max(),np.abs(z[endfail]-z[-1]).max())))
        wf=unc&widthfail
        if wf.any():
            if Dl.min()<0<Dl.max():
                m0=np.interp(0,Dl,z); W['width_maxdist_m0']=max(W['width_maxdist_m0'],float(np.abs(z[wf]-m0).max()))
                W['width_maxabsDelta']=max(W['width_maxabsDelta'],float(np.abs(Dl[wf]).max()))
            else:
                W['width_anchored']+=int(wf.sum())
        W['nprior']+=1
    row=dict(src=g.src,a=a,**{k:float(v) for k,v in W.items()}); summary.append(row); print(json.dumps(row),flush=True)
json.dump(summary,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'coverage.json'),'w'),indent=1)
