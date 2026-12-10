"""Extra diagnostics on a solved nl_*.json (independent of nlcheck.py): margin r'-H', band criterion,
off-path deviations with D1 end-type beliefs, NL on all types incl. end rows, Pi' vs psi, current-period response vs linear.
Run: python3 -I extra_check.py nl_file.json"""
import sys, os, json, numpy as np
sys.dont_write_bytecode=True
G0=os.path.dirname(os.path.abspath(__file__))+'/'
SRC=sys.argv[1]; J=json.load(open(SRC)); P=J["params"]
sys.argv=['x',str(P['n1']),str(P['n2']),str(P['rho']),str(P['kappa']),str(P['sigma']),str(P['a']),str(P['q'])]
exec(open(G0+'nlmpbe.py').read().split('Pi=psi0*ps; Xf=chi0*ps')[0])
Pi=np.array(J['Pi']); Xf=np.array(J['X']); kinds=J['kinds']
inner=slice(3,NZ-3)
W_=dict(margin_min=9,margin_min_inner=9,band_viol=0,offpath_gain=-9,Gp_all=9,Dl_all_min=9,Dl_all_max=-9,
        anchor_err=0, Delta_end_min_abs=9, rp_over_c_dev_through=0, rp_over_c_dev_anch=0, Pi_u_rel_resp=[])
D=J['linear_zero_D']; u=u_plus(D,a); psi=J['psi_linear']; chi=psi*(1-beta*rho)/kap
A=1+rho*chi+sig*rho*psi; Clin=s*(A-1); clin=u+Clin
for i in range(NP//2,NP):
    p=ps[i]; Piu,Xu,kd,ok,bk,r,H,G=stage(p,Pi,Xf)
    Hp=np.gradient(H,zs); Gp=np.gradient(G,zs); rp=np.gradient(r,zs); Dl=Hp-Gp
    marg=rp-Hp
    W_['margin_min']=min(W_['margin_min'],marg[1:-1].min()); W_['margin_min_inner']=min(W_['margin_min_inner'],marg[inner].min())
    rFI=(H+a*(zs+G))/(1+a); rg=zs+G; lo_=np.minimum(rFI,rg); hi_=np.maximum(rFI,rg)
    W_['band_viol']=max(W_['band_viol'],float(np.maximum(lo_-r,0)[inner].max()+np.maximum(r-hi_,0)[inner].max()))
    W_['Gp_all']=min(W_['Gp_all'],Gp.min()); W_['Dl_all_min']=min(W_['Dl_all_min'],Dl.min()); W_['Dl_all_max']=max(W_['Dl_all_max'],Dl.max())
    Delta=zs+G-H; W_['Delta_end_min_abs']=min(W_['Delta_end_min_abs'],abs(Delta[0]),abs(Delta[-1]))
    if kd=='anchored-lo': W_['anchor_err']=max(W_['anchor_err'],abs(r[0]-rFI[0]))
    if kd=='anchored-hi': W_['anchor_err']=max(W_['anchor_err'],abs(r[-1]-rFI[-1]))
    own=(H-r)**2+a*(zs+G-r)**2; sc=max(1e-12,own.max())
    # off-path: rate above r(hi) with belief hi, below r(lo) with belief lo (D1 beliefs at end types); best deviation per type
    for j,cmp in ((NZ-1,lambda x: x>r[-1]),(0,lambda x: x<r[0])):
        rbest=(H[j]+a*(zs+G[j]))/(1+a)        # unconstrained best rate given belief j
        rdev=np.where(cmp(rbest),rbest,r[j])  # if best is on path side, the closest off-path rate is the boundary
        dev=(H[j]-rdev)**2+a*(zs+G[j]-rdev)**2
        W_['offpath_gain']=max(W_['offpath_gain'],((own-dev)/sc).max())
    sl=(rp/clin-1)[inner]
    key='rp_over_c_dev_through' if kd=='through-zero' else 'rp_over_c_dev_anch'
    W_[key]=max(W_[key],np.abs(sl).max())
Pip=np.gradient(Pi,ps)
out={k:(float(v) if not isinstance(v,list) else v) for k,v in W_.items() if k!='Pi_u_rel_resp'}
out.update(max_abs_Piprime_over_psi_minus1=float(np.abs(Pip/psi-1).max()), linear_c=float(clin), params=P, err=J['err'], iters=J['iters'])
print(json.dumps(out,indent=1))
json.dump(out,open('extra_'+SRC.split('/')[-1],'w'),indent=1)
