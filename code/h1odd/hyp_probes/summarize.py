"""Collect the measured Hypothesis-H values from the JSON outputs of this folder into summary.json (float; see each script)."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); L = lambda f: json.load(open(os.path.join(D, f)))
h3 = L('h3_defect.json'); he = L('h3_endcheck.json'); p = L('h56_probe.json'); x = L('h6_xsaw.json')
lp = {n: L('h5_lp_%d.json' % n) for n in (128, 256)}; ls = {n: L('h5_ls_lp_%d.json' % n) for n in (128, 256)}
P = p['probes']; inU = [o for o in P if o['in_U']]; piU = [o for o in inU if o['Lip_vX'] == 0]
S = dict(
 H3=dict(C2_uninformed_Pi=h3['H3_C2_uninformed_max']['Pi'], C2_uninformed_X=h3['H3_C2_uninformed_max']['X'],
         C2_at_p1_limit=dict(Pi=he[-1]['C2_Pi'], X=he[-1]['C2_X']), threshold=1e-3, paper=1.2e-4),
 H5_defect_slope=dict(Pi=h3['H5_Lip_defect']['Pi'], X=h3['H5_Lip_defect']['X'], thresholds=(1e-4, 1e-3), paper_Pi=2.2e-5),
 H5_B_term_slope_LP={str(n): {k: dict(Pi=lp[n][k]['Pi']['max_abs_slope'], X=lp[n][k]['X']['max_abs_slope']) for k in ('U', 'U_odd', 'U_vX=0')} for n in lp},
 H5_B_term_slope_probes=dict(Pi=max(o['B_Lip_Pi'] for o in inU), X=max(o['B_Lip_X'] for o in inU)),
 H5_Ls_L1_LP={str(n): {c: dict(M_max=ls[n][c]['M_max'], Ls_needed_L1_0p8=ls[n][c]['Ls_needed_L1_0p8'], Ls_needed_L1_0p05=ls[n][c]['Ls_needed_L1_0p05'], F_at_thresholds=ls[n][c]['F_max_at_thresholds']) for c in ('Pi', 'X')} for n in ls},
 H5_Ls_L1_probes=dict(Ls_alone_max_inU=max(o['Ls_alone'] for o in inU), Ls_needed_L1_0p05_inU=max(o['Ls_needed_at_L1_0p05'] for o in inU),
                      L1_alone_Pi_zigzag_ell1_outsideU=[o['L1_alone'] for o in P if o['probe'].startswith('OUTSIDE U (TV): Pi zigzag')][0],
                      max_ratio_to_threshold_bound=p['summary']['H5_ratio_to_threshold_bound_max']),
 H6=dict(TV_TuN=p['base']['TV_TuN_Pi_prime_odd_grid'], b_at_uN=p['base']['B_delta']['TV_Pi_prime'], sum_at_uN=p['base']['H6_sum_at_uN'],
         c1_increments_Pi_only_inU={o['probe']: o['c1_increment'] for o in piU if o['c1_increment'] is not None},
         H6_sum_Pi_only_probes_max=max(o['H6_sum'] for o in piU), H6_sum_max_inU=max(o['H6_sum'] for o in inU),
         b_LP={str(n): {k: dict(lower=lp[n][k]['b_TV_Pi_prime']['lower_ascent'], upper=lp[n][k]['b_TV_Pi_prime']['upper_sum_of_maxima']) for k in ('U', 'U_odd', 'U_vX=0')} for n in lp},
         X_sawtooth_TV_T_lower_bounds={'A=%.0e %s' % (o['amplitude'], o['case']): o['TV_T_Pi_prime_lower_bound'] for o in x}, Ups_max=5.86e-4))
json.dump(S, open(os.path.join(D, 'summary.json'), 'w'), indent=1); print(json.dumps(S, indent=1))
