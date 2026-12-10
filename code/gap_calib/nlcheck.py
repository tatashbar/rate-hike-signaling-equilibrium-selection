"""Checks along a solved non-linear MPBE (nl_*.json from nlmpbe.py).
At each prior p >= 0 (the solution is odd in p): Assumption NL (G' >= 0, 0 < H'-G' < 1) on the interior of the type grid,
monotone rates, single interior zero of Delta where play goes through zero, global IC (no type gains by mimicking any other
on-path rate; gains are relative to the largest on-path loss; ic_gain_far excludes mimicking a type within 5 grid points, where
the grid error dominates), distance from linear play. Also the stationary probability of the priors with anchored play.
Run: python3 -I nlcheck.py nl_file.json"""
import sys, os, json, numpy as np
sys.dont_write_bytecode=True
SRC=sys.argv[1]; J=json.load(open(SRC)); P=J["params"]
sys.argv=['x',str(P['n1']),str(P['n2']),str(P['rho']),str(P['kappa']),str(P['sigma']),str(P['a']),str(P['q'])]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'nlmpbe.py')).read().split('Pi=psi0*ps; Xf=chi0*ps')[0])
Pi=np.array(J['Pi']); Xf=np.array(J['X']); kinds=J['kinds']
inner=slice(3,NZ-3)
worst=dict(Gp_min=9,Dl_min=9,Dl_max=-9,rprime_min=9,ic_gain_max=-9,ic_gain_far=-9)
far=np.abs(np.arange(NZ)[:,None]-np.arange(NZ)[None,:])>5
for i in range(NP//2,NP):
    p=ps[i]; Piu,Xu,kd,ok,bk,r,H,G=stage(p,Pi,Xf)
    Gp=np.gradient(G,zs); Dl=np.gradient(H-G,zs); rp=np.gradient(r,zs)
    worst['Gp_min']=min(worst['Gp_min'],Gp[inner].min()); worst['Dl_min']=min(worst['Dl_min'],Dl[inner].min()); worst['Dl_max']=max(worst['Dl_max'],Dl[inner].max())
    worst['rprime_min']=min(worst['rprime_min'],rp.min())
    # global IC: type z at rate r_j with belief m_j vs own
    own=(H-r)**2+a*(zs+G-r)**2
    dev=(H[None,:]-r[None,:])**2+a*(zs[:,None]+G[None,:]-r[None,:])**2      # [type, mimicked]
    gain=(own[:,None]-dev)/max(1e-12,own.max()); worst['ic_gain_max']=max(worst['ic_gain_max'],gain.max()); worst['ic_gain_far']=max(worst['ic_gain_far'],gain[far].max())
print('NL and IC along the fixed point (interior types):',{k:round(float(v),5) for k,v in worst.items()})
# stationary distribution of the prior, p' = rho (p + e)
T=np.zeros((NP,NP))
for i,p in enumerate(ps):
    th=np.clip(rho*(p+es),ps[0],ps[-1]); k=np.clip(np.searchsorted(ps,th)-1,0,NP-2); w=(th-ps[k])/(ps[k+1]-ps[k])
    np.add.at(T[i],k,we*(1-w)); np.add.at(T[i],k+1,we*w)
pi=np.ones(NP)/NP
for _ in range(20000): pi=pi@T
anch=np.array([k!='through-zero' for k in kinds])
print('stationary probability of anchored priors: %.4g'%pi[anch].sum(), '| anchored for |p| >= %.3f of Pbar = %.3f'%(np.abs(ps[anch]).min() if anch.any() else np.nan, Pbar))
lin=J['psi_linear']*ps
print('Pi slope at 0: %.5f vs linear psi %.5f | max |Pi - psi p| = %.4g (max |Pi| %.4g)'%(J['slope_Pi_center'],J['psi_linear'],np.abs(Pi-lin).max(),np.abs(Pi).max()))
print('Pi(p)/p at p = 1, 2, 3, Pbar:',[round(float(np.interp(x,ps,Pi)/x),5) for x in (1,2,3,Pbar)])

out=dict(params=P,err=J['err'],iters=J['iters'],D_linear=J['linear_zero_D'],DM=J['DM'],backfire_mass_max=J['backfire_mass_max'],
 anchored_share_of_priors=float(anch.mean()),anchored_stationary_prob=float(pi[anch].sum()),anchored_from=float(np.abs(ps[anch]).min()) if anch.any() else None,
 Pbar=float(Pbar),psi=J['psi_linear'],slope0=J['slope_Pi_center'],rel_dev=float(np.abs(Pi-lin).max()/np.abs(Pi).max()),
 ratio_at_Pbar=float(np.interp(Pbar,ps,Pi)/Pbar/J['psi_linear']),**{k:float(v) for k,v in worst.items()})
name='check_'+SRC.split('/')[-1]; json.dump(out,open(name,'w'),indent=1); print('wrote',name)
