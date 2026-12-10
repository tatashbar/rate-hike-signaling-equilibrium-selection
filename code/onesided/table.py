"""Collect out/ana_*.json into one table (printed, and written to out/table.json / out/table.txt).
Run: python3 -I table.py"""
import os, json, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for fn in sorted(glob.glob(os.path.join(HERE, 'out', 'ana_*.json'))):
    A = json.load(open(fn)); S = A['summary']; P = S['params']; R = A['rows']
    w = np.array([r['w'] for r in R]); w = w / w.sum()
    ps = np.array(A['ps']); dX = np.array(A['dX'])
    mass = lambda cond: float(sum(wi for wi, r in zip(w, R) if cond(r)))
    fl = S.get('floor', {})
    rows.append(dict(
        case='s=%.3g rho=%g q=%g %s phi=%g' % (P['s'], P['rho'], P['q'], P['mode'], P['phi']),
        s=P['s'], rho=P['rho'], q=P['q'], mode=P['mode'], phi=P['phi'], err=S['err'],
        bind_freq=(P['q'] * fl.get('bind_prob_stat', np.nan)) if P['mode'] != 'freeze' else P['q'],
        Pi_mean=S['Pi_mean_stat'], X_mean=S['X_mean_stat'], dPi_min=S['dPi_min'], dPi_max=S['dPi_max'],
        dX_min=S['dX_min'], dX_max=S['dX_max'], C0_min=S['C0_range'][0], C0_max=S['C0_range'][1],
        D0_min=S['D0_range'][0], D0_max=S['D0_range'][1], Dl_max=S['worst']['Dl_max'], Gp_min=S['worst']['Gp_min'],
        back_max=S['worst']['back_max'], dpi_max=S['worst']['dpi_max'], dEx0_max=S['worst']['dEx0_max'],
        dEpi_min=S['worst']['dEpi_min_all_h'], dEx_min=S['worst']['dEx_min_all_h'],
        avg_c=S['avg']['dr'], avg_dpi=S['avg']['dpi'], avg_dEx0=S['avg']['dEx0'], avg_dEpi1=S['avg']['dEpi1'], avg_dEx1=S['avg']['dEx1'],
        avg_C0=S['avg']['C0'], avg_D0=S['avg']['D0'],
        mass_Gneg=mass(lambda r: r['Gp_min'] < 0), mass_C0neg=mass(lambda r: r['C0'] < 0), mass_dEx1neg=mass(lambda r: r['dEx'][0] < 0),
        mass_dXneg=float(w[dX < 0].sum()), p_C0neg=float(min([r['p'] for r in R if r['C0'] < 0], default=np.nan)),
        p_dEx1neg=float(min([r['p'] for r in R if r['dEx'][0] < 0], default=np.nan)),
        J_min=fl.get('J_min'), J_max=fl.get('J_max'), poolA_found=fl.get('poolA_found'), n_partial=fl.get('n_priors_partial')))
json.dump(rows, open(os.path.join(HERE, 'out', 'table.json'), 'w'), indent=1)
keys = ['case', 'err', 'bind_freq', 'Pi_mean', 'dPi_min', 'dPi_max', 'dX_min', 'C0_min', 'C0_max', 'D0_max', 'Dl_max', 'Gp_min', 'back_max', 'dpi_max',
        'dEx0_max', 'dEpi_min', 'dEx_min', 'avg_c', 'avg_dpi', 'avg_dEx0', 'avg_dEpi1', 'avg_dEx1', 'avg_C0', 'mass_Gneg', 'mass_C0neg', 'mass_dEx1neg', 'mass_dXneg',
        'p_C0neg', 'p_dEx1neg', 'J_min', 'J_max', 'poolA_found', 'n_partial']
lines = []
for r in rows:
    lines.append(r['case'])
    lines.append('   ' + '  '.join('%s=%s' % (k, ('%.4g' % r[k]) if isinstance(r[k], float) else r[k]) for k in keys[1:]))
txt = '\n'.join(lines); print(txt); open(os.path.join(HERE, 'out', 'table.txt'), 'w').write(txt + '\n')
