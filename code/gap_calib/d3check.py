"""Corollary D3 (via Supplement 'Log-concave components', s-general) on shipped solutions, finite-difference Pi'.
(i) Pi' < kappa(1-s)/(s beta rho)  [Dl<1];  (ii) Pi' > -kappa/(beta rho)  [Dl>0];  (iii) (1+sigma kappa)Pi'(p) >= beta rho E[Pi'(rho(p+e))], e~U[-1,1]."""
import sys, os, json, glob, numpy as np
sys.dont_write_bytecode=True
b=0.99
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)),'out','nl_*.json'))):
    J=json.load(open(f)); P=J['params']; s,rho,k,sg=P['s'],P['rho'],P['kappa'],P['sigma']
    ps=np.array(J['ps']); Pi=np.array(J['Pi']); d=np.gradient(Pi,ps)
    es=np.linspace(-1,1,801); we=np.ones_like(es)/len(es)
    Ed=np.array([we@np.interp(rho*(p+es),ps,d) for p in ps])
    up=k*(1-s)/(s*b*rho); lo=-k/(b*rho)
    print(f.split('/')[-1][3:-5],'max Pi\'/bound_i %.3f'%(d.max()/up),'min Pi\' %.4f > %.4f'%(d.min(),lo),'min[(1+sk)Pi\'-br E Pi\'] %.4g'%((1+sg*k)*d-b*rho*Ed).min(),
          'D3 holds:',bool(d.max()<up and d.min()>lo and ((1+sg*k)*d-b*rho*Ed).min()>=0))
