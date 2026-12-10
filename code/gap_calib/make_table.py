"""Collects check_nl_*.json (from nlcheck.py) into table.tex and summary.json; adds q_M, q* from ../calibration_r8/coverage.json.
Run: python3 -I make_table.py"""
import sys, os, json, glob
sys.dont_write_bytecode=True
cov=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','calib','coverage.json')))
rows=[]
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)),'out','check_nl_*.json'))):
    if '_grid' in f: continue
    c=json.load(open(f)); P=c['params']
    m=[r for r in cov if abs(r['rho']-P['rho'])<1e-9 and abs(r['s']-P['s'])<2e-3 and r['kappa']==P['kappa'] and r['sigma']==P['sigma'] and abs(r['a']-P['a'])<1e-6*max(1,P['a'])]
    c['qM']=m[0]['qM'] if m else None; c['qstar']=m[0]['qstar'] if m else None; c['on_grid']=bool(m); c['file']=f
    rows.append(c)
rows.sort(key=lambda c:(-c['params']['rho'],-c['params']['s'],-c['params']['kappa'],c['params']['a']))
json.dump(rows,open('summary.json','w'),indent=1)
fmt=lambda x,d=3: ('%.'+str(d)+'f')%x
L=[r'\begin{tabular}{rrrrr rr rrrr r}',r'\toprule',
   r'$\rho$ & $s$ & $\kappa$ & $\sigma$ & $a$ & $q_M$ & $q^*$ & anch. & prob. & $\min G^{\prime}$ & $\Dl$ & dev.\\',r'\midrule']
for c in rows:
    P=c['params']
    L.append(' & '.join([fmt(P['rho'],1),fmt(P['s'],2),('%g'%P['kappa']),('%g'%P['sigma']),('%.3g'%P['a']),
        fmt(c['qM']) if c['qM'] is not None else '--',fmt(c['qstar']) if c['qstar'] is not None else '--',
        '%.0f\\%%'%(100*c['anchored_share_of_priors']),'%.1e'%c['anchored_stationary_prob'],fmt(c['Gp_min']),
        '%s--%s'%(fmt(c['Dl_min']),fmt(c['Dl_max'])),'%.1e'%c['rel_dev']])+r'\\')
L+= [r'\bottomrule',r'\end{tabular}']
open('table.tex','w').write('\n'.join(L)+'\n'); print('\n'.join(L))
print('all NL:',all(c['Gp_min']>=0 and 0<c['Dl_min'] and c['Dl_max']<1 for c in rows),'| no backfire:',all(c['backfire_mass_max']==0 for c in rows),
      '| max residual %.1e'%max(c['err'] for c in rows),'| max ic_gain_far %.1e'%max(c['ic_gain_far'] for c in rows),'| min r\' %.3f'%min(c['rprime_min'] for c in rows),'| max |Dl-D| %.4f'%max(max(abs(c['Dl_min']-c['D_linear']),abs(c['Dl_max']-c['D_linear'])) for c in rows),'| Gp range %.3f %.3f'%(min(c['Gp_min'] for c in rows),max(c['Gp_min'] for c in rows)),'| Dl range %.3f %.3f'%(min(c['Dl_min'] for c in rows),max(c['Dl_max'] for c in rows)),'| dev max %.2e'%max(c['rel_dev'] for c in rows),'| stat prob range %.1e %.2f'%(min(c['anchored_stationary_prob'] for c in rows),max(c['anchored_stationary_prob'] for c in rows)),'| ic_gain_max %.1e'%max(c['ic_gain_max'] for c in rows))
