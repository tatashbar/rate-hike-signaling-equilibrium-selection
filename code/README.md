# Code for "When Does a Rate Hike Backfire? Equilibrium Selection in a Sticky-Price Signaling Game with Frozen-Rate Risk"

Tohid Atashbar, December 2026.

All scripts are Python 3 with numpy, scipy, sympy and mpmath. Run each script from its own folder: many import their neighbours (`sys.path.insert(0,'.')` or `'..'`) and read data files by relative path. `fcr/v2_qM.py` and `fcr/v7_second.py` import `closed_forms.py` through the path in their second line, which does not exist in this archive; set it to `'..'` to run them. `gap_calib/runbatch.sh` changes in its third line to a folder of the machine on which it was run; replace that line by the folder of the script. `onesided/run_batch.sh` takes the name of a case file (`cases1.txt`, `cases2.txt` or `cases3.txt`) and runs the solver from `/tmp`. `dgt1/band/r3_dense.py` imports a module `t1` that is not in the archive, only when it is run as a program for its last job (the comparison profile outside the band); `gtriage.py` uses only its function `scan`, which does not need it.

Results are named as in the paper, by title and LaTeX label, not by number, since numbers change between versions. The archive serves four documents: the paper (`main/signaling_hikes.pdf`), its supplement (`main/signaling_hikes_supplement.pdf`, "Supplement"), the companion paper of certified computations (`companion/certified_computations.pdf`, "Companion") and the note on the open problems (`openproblems/open_problems.pdf`, "Note"). The section "Which document cites which script" at the end lists, for every script path cited in one of them, the documents that cite it. The status column repeats the status table of the companion (Table `tab:status`).

Some scripts put their own folder (and, where needed, a sibling folder) on `sys.path` themselves, so they also run under `python3 -I` from any directory; the rows below say where a script still has to be run from its own folder.

## Folders

| Folder | What it covers |
|---|---|
| top level | `closed_forms.py` (thresholds table, figure), `theorem_h.py` (arithmetic of the conditional argument of the open-problems note, Problem 2, "Theorem H"; not used by the paper), `J64_160.npy` (a Jacobian read by `h1odd/h6_probe.py`), `ratio_rate.py` (per-rate response ratio in the economics section) |
| `project/` | scripts for the dynamic model, the gap and the certificates of M_N, with saved outputs (`.json`, `.log`, `.npy`); the prefix `rK_` has no meaning |
| `selC/` | D1 among all PBE when C > 0 (pooling equilibria, the gap belief, D1 and D2 tests) |
| `selC/allC/` | pooling equilibria for every C > 0, and the backfire at the lower jump |
| `selC/nobackfire/` | search over profiles that begin with a backfiring separating stretch |
| `selC/jumps/` | separating D1 play with jumps: the certified backfiring example and the threshold Ω(D, a) |
| `selC/finitepool/` | one-pool D1 equilibria at a point of the linear branch (ρ = ½, a = 4, D = 17/24): certified backfire at the jump, uniform-prior backfire above the pool |
| `floor/` | hard floor (bottom pools, liftoff, existence edge, separating play) and D > 1 |
| `onesided/` | a one-sided floor in place of the freeze (supplement `app:onesided`): solver, analysis, table, symbolic identities; solutions and analyses in `out/`, a finer-grid check in `out/grid_check/`, a run at q = 0.53 in `out/other_runs/`, logs of the runs in `logs/` |
| `stdD1/` | Theorem B under standard D1: exact checks of the examples of `prop:stdD1readings` and grid checks of the two profiles (supplement `app:B`) |
| `nlsel/` | iterated D1 in the non-linear stage game (`thm:nliterselect`, supplement `app:nliterselect`): symbolic identities, bulges of the response hull in the computed gap games, condition (T) near m_0, brute-force iterated D1 and D2 with two-dimensional responses; reads `gap_calib/out/` |
| `dgt1/` | D > 1 with bounded shocks: node play in M_N, its certificates, and the checks of the node-play theorem; `dgt1/semidisc/`: the map with exact stage play at rho = 0.7 and 0.9, the off-grid check with the saddle-and-node theorem (note `dgt1/semidisc/notes/saddle_node.tex`); imports `project/` |
| `locq0/` | q = 0 local uniqueness near the canonical equilibrium (constants of the sensitivity kernel) |
| `selC/iter/` | iterated D1, D2 and NWBR at the gap rates of the pools with conventional neighbours |
| `selC/iterselect/` | iterated D1, D2 and NWBR among pure nondecreasing PBE (`thm:iterselect`, supplement `app:iterselect`) and among all pure-strategy PBE (`thm:iterselectall`, supplement `app:iterselectall`): symbolic checks, the checks of the numerical paragraph, and the D > 1 remark; with the modules they import (`iterd1.py`, `mp_lib.py`, `adv_lib.py`, `bc_lib.py`, `common.py`, `dgt1_partial.py`) |
| `selC/finitepool/d1cap/` | the D1 cap on backfire along the stretch above a pool (`prop:topgap`, `cor:topgap`, companion) |
| `selC/finitepool/stretchbound/` | the rise along a backfiring stretch (`prop:stretchbound`, companion) |
| `dgt1/band/` | the D > 1 band (`prop:Dgt1robust`, `prop:adjpools`, `rem:edgerule`, supplement): profile builder and triage (`gsolve.py`, `gtriage.py`), the pool-to-pool test, and the checks of the band proposition; `dgt1/band/search/` holds a second search with its own iterated-D1 engine |
| `gapeq/` | the exact gap fixed points at another calibration (`prop:gapB` at f = 0.4, `prop:gapB06` at f = 0.6, `prop:gapBreg`; companion Section `csec:gapB` and Appendix `app:lemmas-f04`): the rigorous `l4_`/`l5_` chain, the `b1`-`b4` scripts, which use library elementary functions and are not used by the proof, the derivation notes in `gapeq/notes/`, and `c_vendor/`: the modules of `project/` that the chain imports (Python; `SHA256SUMS` lists their hashes; `r13_disc.py` and `r13_krawczyk.py` differ from the copies in `project/` in four comment lines only) |
| `qm/` | the connected branch of exact gap fixed points from q_M at the calibration of `gapeq/` (`prop:gapBqM`, companion `cpar:gapBqM`): `qm_core.py` and the four certifying scripts; they import the engines of `gapeq/` unchanged; derivation notes `QM.md`, `BOUND4.md` |
| `forecast/` | forecast horizons (linear branch and gap), the nowcast remark |
| `calib/` | calibration table (public data sources in `sources.md`) |
| `fold/` | shape of the Gaussian branch q(D) |
| `h1odd/hyp_probes/` | float probes of (H3), (H5), (H6) over the set U: (H6) and the X part of (H3) fail as stated; `kern.py` rebuilds the kernel files that `hyplib.py` loads (not shipped, 25 to 100 MB) |
| `h1odd/` | odd-subspace constants of the conditional theorem, hypothesis (H1) |
| `fcr/` | further checks: linear equilibria, the backfiring root as a PBE, order of q_M and q*, off-path support, and the float constants of Theorem H; `fcr/eps256/` holds two outputs at 256 nodes |
| `asym/` | non-odd fixed point of the continuous model's solver (numerical) |
| `pitchfork/` | the mirror pair of M_N at low persistence: certificates, the branch for f in [0.65, 0.70], the region in rho |
| `gap_calib/` | refined equilibria at the ten calibration points; `cert/`: certificates for M_N' |
| `qx/` | the longer branch of `prop:gapBqM`, part (d); `c_vendor/` as in `gapeq/` |
| `h4cells/` | a first-order bound in place of (H4) of the conditional argument, on cells of priors |
| `level/` | equilibria with a level (`prop:level`) |
| `logconcave/` | the example without log-concave components |
| `stage_endzero/` | zero of Δ at an end type (`thm:N`, part (e)) |
| `checks_v3/` | repeat computations |
| `bound_assist/`, `bound_assist2/` | float studies of the continuum inverse bound and the constants (H0) to (H6) of the open-problems note (Problem 2, "Theorem H"); they import `project/` |

## Map from the paper to the scripts

### Stage game

| Result | Status | Script(s) | Output |
|---|---|---|---|
| Linear equilibria and E-stability (`prop:L`, `prop:E`); E-stability limit at D = 1 | proved; key identities checked in sympy | `fcr/v4_small.py` | `fcr/v4_small.out` |
| Canonical selection, C = 0, all PBE, with a rate chosen by a null set of types counted as off path (`thm:B`) | proved | none (proof in the supplement, Section `app:B`) | |
| Belief-free deterrence and D1 with C > 0 for linear equilibria (`lem:SC` to `lem:TD`, `prop:Lprime`) | proved; numerical check | `project/r2_beliefree.py`, `project/r2_d1_C.py`, `project/r2_d1_C_strict.py` | printed |
| Backfiring root as a PBE (`lem:backPBE`); Riley branch and item (iv) of `thm:R` | proved; brute-force check | `project/r4_riley.py`, `project/r4_riley_dom.py`, `fcr/v1_pbe.py`, `fcr/v7_second.py` | `fcr/v1_pbe.out` (one word removed from five printed lines, so that they read as the program now prints them; not rerun), `fcr/v7_second.out` |
| Proof of `cor:rhobar` (G(1,D_M) identity, f(0), f(1), f') | proved; key identities checked in sympy | `fcr/check_rhobar.py` | `fcr/check_rhobar.out` |
| Off-path support of the backfiring branches (`prop:Oprime`) | numerical | `fcr/v5_offsing.py`, `fcr/v5b_offsing_edge.py` | `.out` files |
| Two pooling D1/D2 equilibria for C > 0 (`prop:noselC`) | gap deterrence numerical | `selC/pool_uniform.py`, `selC/cert_uniform.py`, `selC/brute_uniform.py`, `selC/d1exact.py`, `selC/indep_check.py`, `selC/scan_d2.py`, `selC/sym_check.py` | `selC/out_*.txt` |
| Pooling D1/D2 equilibria for every C > 0 (`prop:noselCall`) | proved; key identities checked in sympy; exact D1/D2 check at ten points | `selC/allC/sym_allC.py`, `selC/allC/run_thm.py` (uses `check_allC.py`); second implementation with closed-form gain intervals `selC/allC/check_allC_ind_grid.py` | `selC/allC/run_thm.out`, `selC/allC/check_allC_ind_grid.out` |
| Backfiring separating D1 play with two jumps (`prop:jumps`, `rem:jumps`) | proved; gap inequalities certified (mpmath.iv, 30 digits) | `selC/jumps/certify_core.py` (with `backfire_core.py`, `d1lib.py`) | `selC/jumps/runs/` |
| No backfire when C/D < Ω (`prop:jumpsJ`); infimum of Ω; (C/D)/Ω on the computed model | proved; float checks | `selC/jumps/threshold.py`, `selC/jumps/ascan.py` (scan over a, output `ascan.out`), `selC/jumps/threshold_exact.py`, `selC/jumps/check_vs_core.py`, `selC/jumps/shapeI_brute.py`, `selC/jumps/check_lemmas.py`, `selC/jumps/omega_inf.py` | `selC/jumps/runs/`, `selC/jumps/omega_inf.out` |
| Backfire at the lower jump of a pool (`rem:selCecon`) | numerical | `selC/allC/check_allC_ind.py`, `selC/allC/run_backfire_example.py`; search over backfiring stretches `selC/nobackfire/scan_bfpool.py` | `selC/allC/check_allC_ind.out`, `selC/allC/run_backfire_example.out`, `selC/nobackfire/bfpool_*.out` |
| Jump backfire at ρ = ½, a = 4, D = 17/24, y = 1/5, ε = 1/125 (`rem:selCecon`) | certified (mpmath.iv): every hypothesis of `prop:noselCall` and the backfire inequality | `selC/finitepool/cert_window.py`; larger case with an extended witness argument `selC/finitepool/cert_ext.py` (not used in the paper) | `selC/finitepool/cert_window.out`, `selC/finitepool/cert_ext.out` |
| Jump backfire with the model's own prior at ρ = ½, a = 4, D = 73/100, p = 0 (`rem:selCecon`) | certified (mpmath.iv, 96 bits): on-path IC with a validated branch enclosure, backfire, D1/D2 deterrence at every gap rate | `selC/finitepool/cert_modelprior.py` | `selC/finitepool/cert_modelprior_result.json`, `selC/finitepool/cert_modelprior_run.txt`, `selC/finitepool/branch_enclosure_modelprior.json` |
| Direct gap checks for both jump examples (`rem:selCecon`): D1 belief below the top of the range at every gap rate, and deterrence | certified (mpmath.iv) | `selC/finitepool/cert_window_ext.py`, `selC/finitepool/cert_modelprior_ext.py` | `selC/finitepool/*_ext.out`, `*_ext_result.json` |
| Uniform-prior one-pool D1 equilibria that backfire just above the pool (`rem:selCecon`) | certified (interval arithmetic) for eps/y in [0.0489, 0.0512] at y = 1/5; D1 fails for eps/y in [0.05131, 0.3] (certified, `selC/finitepool/d1cap/`), so the window is [0.0489, 0.0513]; numerical for y <= 1/2 | `selC/finitepool/unicert/cert_uniform.py` (closed-form branch; cross-check `odecheck.py`); numerical `selC/finitepool/uni_window.py` (uses `fp_build.py`, `fp_check.py`, `d1lib.py`, `noselC_scan.py`) | `selC/finitepool/unicert/cert_uniform_final.json`, `cert_uniform_top.json`, `top.log` |

### Floor risk and the gap

| Result | Status | Script(s) | Output |
|---|---|---|---|
| Thresholds table and figure (q*, q_M, ρ̄) | numerical: closed forms (proved) evaluated at 30 digits | `closed_forms.py` | `closed_forms.out`; the figure data `../main/figures/qM_s05_a1.dat` (the program writes `../figures/qM_s05_a1.dat`; copy it there) |
| Affine in q (`prop:affine`) | proved; key identities checked in sympy | `project/r6_affine.py` | printed |
| Concavity of the fixed-point function in D, uniqueness of the zero in (s, D_M) (`prop:concave`, `thm:A3`(i),(v), `thm:A2`); d/dD G(q_M, D_M) > 0 at the rows of `tab:thresholds`, the nine computed-model cases and (s, rho, a) = (0.1, 0.9, 0.1) | proved; identities checked in sympy; float checks on random draws and the baseline grid; endpoint sign certified (mpmath.iv) | `project/r16_g2_symbolic.py`, `project/r16_g2_numeric.py` (imports `fold/r2_qcurve.py`), `project/r16_g2_monotone.py`, `project/r16_g2_cert.py` | `.out` files |
| The same: the example where D(q) does not tend to D_M (sigma kappa = 2); the root rho = 0.7329 of K_1 at baseline and the search for zeros with D < s; a grid over beta and sigma kappa (not cited) | numerical | `project/r16_g2_example.py`, `project/r16_g2_baseline_facts.py`, `project/r16_g2_explore_qD.py` | `.out` files |
| q_M (`thm:A3`), ρ̄ (`cor:rhobar`) | proved | `project/r3_qM.py`, `project/r5_rhobar.py` | printed |
| Order of q_M and q* | numerical grid | `fcr/v2_qM.py` | `fcr/v2_qM.out` |
| Shape of q(D), share of folded draws | numerical | `fold/r2_qcurve2.py` (imports `r2_qcurve.py`), `project/r9_fold.py` | `fold/r2_qcurve2.out` |
| Stall past q-hat_D is not a fold: spectrum of DT split into odd and even perturbations at rho=0.5 (the eigenvalue above 1 is even; odd spectral radius 0.62 to 0.67) | numerical | `project/r9_fold_odd.py` | `project/r9_fold_odd.log`, `project/r9_fold_odd_results.json` |
| Per-rate ratio of the response (44% to 80%) | closed forms | `ratio_rate.py` | `ratio_rate.out` |
| Gap tables (36 cases; at and above q*) | numerical, two solvers | `project/r6_gap.py`, `project/r7_anderson.py`, `project/r8_qhat.py` | `project/r6_gap_results.json` |
| Certified discretized equilibrium and batch (`thm:E`, `cor:batch`) | certified | `project/r13_krawczyk.py`, `project/r14_recert.py`, `project/r13_batch.py`, `project/r13_post.py` (with `r13_disc.py`, `r13_ia.py`, `r13_solve.py`, `r13_struct.py`) | `project/r13_*.json`, `project/r14_recert*` |
| Self-consistent step counts for all 18 M_N certificates: counts at the state, one Newton step where they changed, Krawczyk rerun, and counts constant on each certified box (min distance 0.0011 from an integer) | certified | `project/mn_selfcons.py` | `project/mn_selfcons.log`, `project/mn_selfcons.json`, `project/mn_x_*.npy` |
| Read-off of `thm:E` on grid 64/160 (Krawczyk at radius 1e-10, then slopes, Υ, D3(iii) margin, PC_dev; the second entry, a fresh Krawczyk test centred at radius 3.265e-11, does not pass, ratio 1.008, and is not used: the 3.3e-11 enclosure comes from iterating the operator on the certified 1e-10 box) | certified | `project/read_off_160.py` (loads `project/r17_x_64_160.npy`) | `project/read_off_160.log`, `project/read_off_160.json` |
| Υ and PC_dev on each certified grid, and the float Υ at the computed point | certified per grid; float at the point | `project/ups_sources.py` | `project/ups_sources.log` |
| Forecast horizons, linear branch (`prop:F`) | proved; sweep | `forecast/horizon_sweep.py` (run as `python3 -I horizon_sweep.py 0 4500`: seed 0, 4,500 draws, about 2.5 minutes; prints 4,423 negative and 77 positive total revisions and no violations), `forecast/growth_check.py` | printed |
| Forecast horizons in the gap (`prop:G`); nowcast remark | hypothesis certified for M_N; numerical | `forecast/gap/gap_forecasts.py`, `forecast/v10_forecasts.py`, `forecast/backfire_remark.py` | `forecast/gap/RESULT.md`, `forecast/gap/gap_certified.json` |
| Calibration table | numerical: closed forms evaluated on public data | `calib/calib_final.py` | `calib/calib_final_output.txt` |
| Markov frozen-rate risk (`prop:markov`): q̄_C, the first zero, its monotonicity in q_C | proved; numbers numerical | `calib/markov.py`, `calib/mono.py` (and `calib/chiU.py` for χ_U, C_U) | `calib/markov.out`, `calib/mono.out`, `calib/chiU.out` |
| q_M at rho=0.8 against the output weight a (Section calib) | numerical | `calib/qM_weight.py` | `calib/qM_weight.out` |

### Supplement: the continuous model

| Result | Status | Script(s) | Output |
|---|---|---|---|
| λ equation, sign of T₂ (`prop:Lambda`) | proved; numerical check | `project/r8_lambda.py` | printed |
| A priori slope bound (`prop:I`) | conditional | `project/r10_epsmax.py` | printed |
| Bound on Υ at ρ = 0.5, f = 0.1 (`cor:C`) | Claim, not proved, not used; its interval steps are certified | `project/r11_T2bv.py`, `project/r12_Tstar_iv.py`, `project/r12_close.py` | `project/r12_close_results.json` |
| Two-sided λ enclosure, enclosure of T (`lem:P`) | certified | `project/r14_enc.py` | `project/r14_enc_*.json` |
| Certified defect (`thm:F`), samples to sup bound | certified | `project/r15_between.py`, `project/r16_switch.py`, `project/r15_graded.py` | `project/r15_*`, `project/r16_switch*` |
| Certified discrete inverse (`prop:K`) | certified | `project/r17_kn160.py` (with `r16_shrink.py`, `r15_kn.py`, `r16_kn_w.py`, `r16_kn_small.py`) | `project/r17_kn_64_160.json` |
| Odd-subspace inverse bound and (H1) on the odd space | K_N certified; ε in float | `h1odd/s5_kn_odd_cert.py`, `h1odd/s6_make_xodd.py`, `h1odd/s4_close.py`, `h1odd/eps.py`, `h1odd/cont.py` | `h1odd/*.json`, `h1odd/*.log`, `h1odd/RESULT.md` |
| (H0) to (H2) of the open-problems note (Problem 2, "Theorem H") on 64, 128 and 256 nodes | float | `bound_assist/ba1_tail.py`, `bound_assist/ba2_eps.py`, `bound_assist2/bb2_split.py`, `bound_assist2/bb5_wscan.py`, `bound_assist2/bb6_kn_w.py`, `fcr/v6_eps.py`, `fcr/v6b_eps_where.py`, `fcr/j256.py`, `fcr/v8_eps_K.py`, `fcr/v9_eps_K.py` | `bound_assist*/NOTE.md`, `fcr/*.out` |
| (H3) C₂, (H5) slopes of A (open-problems note, Problem 2, "Theorem H") | float; certain part of C₂ from certified slopes | `bound_assist/ba4_transport.py`, `bound_assist2/bb7_lip.py`, `bound_assist2/bb3_jk.py`, `bound_assist2/bb4_jg.py`, `fcr/v3_c2cert.py` | `bound_assist2/*.log`, `fcr/v3_c2cert.out` |
| Arithmetic of the conditional argument of the open-problems note (Problem 2, "Theorem H"; not in the paper) | exact fractions; two hypotheses fail (see the open-problems note) | `theorem_h.py` | `theorem_h.out` |
| Attempt to certify the 128/160 discrete fixed point (did not close) | interval arithmetic | `fcr/kn128_run.py` | `fcr/r17_kn_128_160.json`, `fcr/kn128b_r1e-8.log` |

### Two departures

| Result | Status | Script(s) | Output |
|---|---|---|---|
| Bottom-pool D1 equilibria and liftoff jump (`prop:floorpool`, `prop:liftoff`); stage examples | proved; key identities checked in sympy; examples numerical | `floor/verify_floor.py`, `floor/f11.py` | `floor/verify_floor.out` |
| Existence edge of bottom pools, uniform types (`prop:flooredge`) | proved; the evaluation in Step 3 (top point on the lower arc at B = 1/2, a = 1) certified in interval arithmetic; top point admissible on 20,000 random (B, a) (numerical) | `floor/flooredge_top_cert.py` (mpmath iv, under a second), `floor/floor_edge_check.py`, `floor/floor_sec9_check.py` | `floor/flooredge_top_cert.out`, `floor/floor_edge_check.out` |
| Separating D1 play with a binding floor (`prop:floorsep`); share of types that backfire | proved; shares numerical | `floor/floor_sec10_check.py`, `floor/floor_F5_backfire.py` | `floor/floor_F5_backfire.out` |
| Hard floor at ρ = 0 (dynamic table, `tab:floordyn`) | certified at six points (Krawczyk, radius 1e-6); values from two float codes | `floor/rho0_cert.py`; `floor/f16.py`, `floor/floor_dyn.py` | `floor/rho0_cert.out`, `floor/floor_dyn.out` |
| One-sided floor: expected-rate lemma, freeze and floor, liftoff under the max rule (`lem:Irate`, `prop:onesided`, `prop:liftoff1s`) | proved; identities checked in sympy | `onesided/linear_checks.py` | `onesided/out/linear_checks.out` |
| One-sided floor: stationary solutions, signs, sign of C (`tab:onesided`) | numerical | `onesided/onesided.py n1 n2 rho kappa sigma a q MODE phi` (minutes to hours; `run_batch.sh cases1.txt`), `onesided/analyze.py`, `onesided/table.py`, `onesided/make_tex.py` | `onesided/out/sol_*.json`, `onesided/out/ana_*.json`, `onesided/out/table.txt`, `onesided/out/tex_rows.txt` |
| Family G in the band of shallow floors; sign of its liftoff jump | numerical | `floor/n14.py B a r_l ...` (exact D1 check; e.g. `0.5 1 -0.36 -0.2`), `floor/n16.py` (sign of J over a grid); both import `floor/f2.py`; `floor/n12.py` imports `floor/n6lib.py` | `floor/n14.out`, `floor/n16.out` |
| D > 1: local IC in u and D1 play with and without linear roots (`lem:uODE`, `prop:Dgt1R`, `prop:Dgt1band`, `prop:Dgt1pool`) | proved; key identities checked in sympy; brute-force check | `floor/verify_dgt1.py` | `floor/verify_dgt1.out` |
| Backfire on a band for D > 1 (`prop:Dgt1robust`): identities, closed form of zeta(1), random test of the jump step | proved; identities checked in sympy | `dgt1/band/band_check.py` (`python3 -I band_check.py`, about 1 minute) | `dgt1/band/band_check.out` |
| D > 1: separating D1 play on asymmetric supports; range of ζ(1) | numerical | `floor/asym_sep.py`, `floor/verify_dgt1.py` | `floor/asym_sep.out` |
| Node play (`thm:Nprime`): identities and a non-linear example | proved; key identities checked in sympy; checked numerically | `dgt1/check_nprime.py` | `dgt1/check_nprime.out` |
| D > 1 dynamic equilibrium above q̂_D, bounded shocks (`sec:numerics`) | certified for M_N at five points, a = 1 (see `dgt1/README.md` for the first four; the fifth, rho = 0.9, f = 2.3 on grids 31/41 and 31/321, is in the section 'Companion: second gap point, ...' below); backfire shares numerical | `dgt1/node_cert.py`, `dgt1/hyp_cert.py`, `dgt1/hyp_cert_p.py` (use `dgt1/node_disc.py`, `dgt1/dgt1_dyn.py`) | `dgt1/nodeN_kraw_*.json`, `dgt1/hyp_cert_*.json`, `dgt1/hyp_cert_p_*.json` |

### Iterated refinements of the pools; local uniqueness at q = 0
| Result | Status | Script | Output |
|---|---|---|---|
| Iterated refinements remove the pools (`prop:iterD1`) | proved; key identities checked in sympy; numerical illustration | `selC/iter/sym_item9.py`, `selC/iter/iterD1b.py` | `selC/iter/sym_item9.out`, `selC/iter/iterD1b.out` |
| q = 0 local uniqueness (`prop:locq0`) | proved; constants of the proof certified in interval arithmetic at ε = 10⁻³ (bound 0.99757009 < 0.9976, largest admissible ε 0.001008), identities checked in sympy; monotonicity of ς in ε argued in the supplement and also checked on a grid; the scripts bounds_a1.py, check_lin.py and kernel.py are not used by the proof | `locq0/sens_constants.py`, `locq0/sens_symbolic.py`, `locq0/sens_numeric.py` (not used: `locq0/bounds_a1.py`, `locq0/check_lin.py`, `locq0/kernel.py`) | `locq0/sens_constants.out`, `locq0/sens_symbolic.out`, `locq0/sens_numeric.out` |

### Selection for C > 0, the D > 1 band, the caps, the exact gap fixed point

| Result | Status | Script(s) | Output |
|---|---|---|---|
| Iterated D1, D2, NWBR select the conventional equilibrium among pure nondecreasing PBE (`thm:iterselect`; supplement `lem:iterend`, `lem:pooledge`, `lem:window`, `lem:Updel`, `prop:iterpool`) | proved; identities checked in sympy | `selC/iterselect/sym_iterselect.py` (about 1 s) | `selC/iterselect/sym_iterselect.out` |
| Numerical checks of `app:iterselect`: the examples of `prop:noselC`, `rem:selCecon` and two adjacent pools | numerical | `selC/iterselect/run_examples.py` | `selC/iterselect/run_examples.out`, `examples.json` |
| The same: the two-jump profile of `prop:jumps` and 120 random profiles of its shape | numerical | `selC/iterselect/jump_examples.py 120` | `selC/iterselect/jump_examples.out` |
| The same: 12,000 adversarial profiles with one to four pools; the rates near the top of the highest gap; a re-run on 40 of them | numerical | `selC/iterselect/adversarial3.py`, `selC/iterselect/near_top.py`, `selC/iterselect/near_top_adv3.py`, `selC/iterselect/near_top_recheck.py`, `selC/iterselect/near_top_recheck2.py`, `selC/iterselect/sub_neartop.py 1 40` | `selC/iterselect/adv3_*.json`, `adv3_1000.log`, `near_top_adv3.json`, `near_top_adv3.log`, `sub_neartop.out` |
| The same: five profiles built by a separate program (pool top or jump at b) | numerical | `selC/iterselect/own_check.py` (about 1 minute) | `selC/iterselect/own_check.out` |
| Iterated D1, D2, NWBR select the conventional equilibrium among all pure-strategy PBE that satisfy (BC), prior density in [f_1, f_2] (`thm:iterselectall`; supplement `app:iterselectall`, `rem:itervariants`): identities; random tests of the case analysis of `lem:allG` and of the first case of `lem:alldel` | proved; identities checked in sympy; random tests numerical, not part of the proof | `selC/iterselect/sym_v6.py`, `selC/iterselect/rv2_checks.py` | `selC/iterselect/sym_v6.out`, `rv2_checks.out` |
| D > 1: a pool survives iterated D1 (`rem:iterDgt1`); the gain of z_2 at its own belief | numerical; the sign of the gain proved | `selC/iterselect/dgt1_iter.py`, `selC/iterselect/dgt1_gain.py` | `selC/iterselect/dgt1_iter.out`, `dgt1_gain.out` |
| Backfire on a band, D > 1 (`prop:Dgt1robust`, two-sided jump lemma): identities; random test of the jump lemma | proved; identities checked in sympy; 2.7 million random jumps | `dgt1/band/sym_item1.py`, `dgt1/band/jtest.py`, `dgt1/band/search/jump_lemma2.py` | `.out` files |
| Which pool edges are signed (`rem:edgerule`) | numerical | `dgt1/band/b_inner.py` | `dgt1/band/b_inner.out`, `b_inner.json` |
| Adjacent pools (`prop:adjpools`): the D1 failure of the proposition, found in 16,570 of 24,369 built profiles with two adjacent pools | proved; counts numerical | `dgt1/band/pp_prop.py gs_run1.json gs_run2.json` (seconds; gunzip the `.json.gz` files first) | `dgt1/band/pp_prop.out` |
| Which D > 1 profiles survive iterated D1: second search (34,105 IC profiles at 140 parameter points) and its dense triage | numerical | `dgt1/band/gsolve.py` (with `dlib.py`, `dgt1.py`, `kappa.py`), `dgt1/band/gtriage.py` (with `r3_dense.py`, `r3.py`, `nwbr.py`); counts `dgt1/band/triage_count.py gs_run1_triage.json gs_run2_triage.json` | `gs_run1.json.gz`, `gs_run2.json.gz`, `gs_run1_sel.json.gz`, `gs_run2_sel.json.gz` (gunzip before use), `gs_run*_triage.json`, `gs_*.log`, `triage_count.out` |
| The same: end pools that fail D1 at the full-information rate of the pooled end type | numerical; the argument proved | `dgt1/band/endtest2.py gs_run1_triage.json gs_run2_triage.json`, `dgt1/band/endpool_bf.py gs_run1_sel.json gs_run1_triage.json` (brute-force D1 on 4,001 types) | `endtest2.out`, `endpool_bf.out` |
| The same: first search (single pools with every combination of tails, two-pool draws); one round of D1 is not enough | numerical | `dgt1/band/search/` (`search.py`, `search2.py`, `reverify.py`, `itlib.py`, `bandlib.py`, ...), `dgt1/band/e5_target.py` | `dgt1/band/search/*.out`, `*.json`, `dgt1/band/e5_target.out` |
| D > 1, map with exact stage play: existence of a fixed point at rho = 1/2, a = 1, f = 1.03, 1.05, 1.08 (companion `prop:Ttilde`; rho = 0.7 and 0.9 in the section 'Companion: second gap point, ...' below) | computer-assisted (existence of a fixed point only; the enclosure code has not been checked by a second program) | `dgt1/kc2_newton.py`, `dgt1/kc2_A.py`, `dgt1/par_enc.py`, `dgt1/kc2_kraw.py` (with `slab_enc.py`, `var_enc.py`, `node_enc.py`, `node_disc.py`; import `project/`), `dgt1/hyp_cert_p.py` (set `XFILE` to the centre) | `dgt1/kc2_kraw_1.08_0654.json`, `kc2_kraw_0.5_1.05_0717.json`, `kc2_kraw_0.5_1.03_0844.json`, `par_enc_*.json`, `kc2_*.log`, `hcp_kc2_*.log`; centres `kc2_x2_0.5_1.08.npy`, `kc2_x2_0.5_1.05.npy`, `kc2_x3_0.5_1.03.npy`, preconditioners `kc2_A_0.5_*.npy` |
| The rise along a backfiring stretch (`prop:stretchbound`, companion) | proved; identities checked in sympy; exact random check | `selC/finitepool/stretchbound/sym_check.py`, `selC/finitepool/stretchbound/check_random_exact.py`, `selC/finitepool/stretchbound/check_bound.py` (part (1) certified on the four examples; part (2) is an ODE check, not cited) | printed |
| The D1 cap above a pool (`prop:topgap`) | proved; identities checked in sympy; brute-force D1 check | `selC/finitepool/d1cap/sym_topgap.py`, `selC/finitepool/d1cap/brute_nonuni.py` (with `topgap.py`, `necD1.py`, `capscan.py`) | `sym_topgap.out` |
| `cor:topgap`: D1 fails for eps/y in [0.05131, 0.3] (uniform prior); delta_b <= 0.0639 for any prior; 8.3% (ratio <= 0.082799) and 1.02e-3 z_2 | certified (interval arithmetic) | `selC/finitepool/d1cap/cert_cap_uniform.py`, `selC/finitepool/d1cap/cert_cap_anyprior.py` (args `0.0639 2.0 0.54 3000000`, 4.5 to 6.5 minutes), `selC/finitepool/d1cap/caps_certified.py` | `cert_cap_uniform_0.05131_0.0514.json`, `cert_cap_uniform_0.0514_0.06.json`, `cert_cap_uniform_0.06_0.3.json`, `cert_cap_anyprior_T0.0639.json`, `caps_certified.out` |
| `cor:topgap`: values at the top of the window, the uniform-prior 2.3% and 7.0e-5 z_2, the 45 branch points | numerical | `selC/finitepool/d1cap/capall.py` (73 s), `selC/finitepool/d1cap/caps_numbers.py`; also `necD1b.py`, `capscan2.py`, `mech.py`, `whichgap.py`, `scan_low2.py`, `v2cap.py`, `v2conds.py`, `diag_v2*.py` (diagnostics, not cited) | `capall.json`, `caps_numbers.json`, `v2conds.json`, `scan2_*.json` |
| Exact gap fixed point at s = 4/5, rho = 1/2, a = 1, f = 0.4 (`prop:gapB`, companion `csec:gapB`, appendix `app:lemmas-f04`): contraction and invariance of S on K, D1 play and no backfire at every reachable prior except the two switch priors | computer-assisted proof; the equilibrium property at the two switch priors is part (e) of `thm:N`; constants certified in interval arithmetic with our own enclosures of exp, log, log1p, expm1 (Lemma `lem:R`) | `gapeq/l4_rig.py` (5 s, bug check of Lemma R), `gapeq/l4_b1_run.py 0.4 160 4000` (about 3 minutes), `gapeq/l4_b2_cert.py 0.4` (about 16 minutes), `gapeq/l4_b3_anch.py 0.4`, `gapeq/l4_b3_nk2.py`, `gapeq/l4_b4_anch.py 0.4` (about 7 minutes), `gapeq/l4_b4_x2.py 0.4`, `gapeq/l5_sliver.py 0.4` (sliver 0 < A0 <= 1e-12), `gapeq/l5_b3_nk2.py`, `gapeq/l5_b4_x2.py 0.4` (final assembly, PASS), `gapeq/b4_cw.py` (C_W); numerical checks `gapeq/l5_check.py` (Lemma L) and `gapeq/l_tz.py` (Lemma TZ); modules `l4_b1_core.py`, `l4_b2_core.py`, `l4_b3_core.py`, `gapmodel.py`, `c_vendor/`. Run each with `python3 -I` from `gapeq/`; each script puts its own folder on `sys.path` or imports nothing local | `gapeq/l4_*_0.4.out`, `l4_rig.out`, `l4_b3_nk2.out`, `l4_b1_run_0.4.json`, `l4_b4_anch_0.4.json`, `l5_*.out`, `l5_sliver_0.4.json`, `l_tz.out`, `b4_cw.out` |
| The gap scripts with library elementary functions at f = 0.4 and f = 0.95 (the proof uses the `l4_`/`l5_` chain) | constants certified with library elementary functions; not used by the proof | `gapeq/b1_run.py`, `gapeq/b1_selftest.py`, `gapeq/b2_cert.py`, `gapeq/b2_check.py`, `gapeq/b3_anch.py`, `gapeq/b3_nk2.py`, `gapeq/b4_anch.py`, `gapeq/b4_x2.py`; the f = 0.95 outputs show that the route fails there | `gapeq/*_0.4.out`, `*_0.95.out`, `b1_run_0.4.json`, `b4_anch_0.4.json`, `b3_nk2.out` |
| Derivation notes for the appendix `app:lemmas-f04` | notes; status labels inside them are superseded by the companion | `gapeq/notes/README.md`, `RESULT.md`, `H1.md`, `BOUND1.md`, `BOUND2.md`, `BOUND3.md`, `LEMMAS.md`, `CLOSE45.md`; for f = 0.6 and for `prop:gapBreg`: `F95.md`, `C21.md`, `H1PROPER.md` | |
| Theorem A3 is sharp for linear stage play (`lem:off0`, `prop:sharpqM`, `lem:qmono`, `prop:qmono`, supplement, after the proof of `thm:A3`) | Lemma off0, Prop. sharpqM and Lemma qmono proved; Prop. qmono computer-assisted (interval arithmetic with outward rounding) on the box s in [0.07, 1/3], rho in [0.35, 0.95], a in [0.2, 2.1e4], sigma kappa <= 0.17; pointwise certificate at the 1,920 grid points with finite q_M; random sweep numerical | `calib/phi_cert.py` (about 30 s), `calib/qsharp_cert.py` (reads `calib/coverage.py` and `calib/coverage.json`, the 2,520-point calibration grid, built by `calib/coverage.py`), `calib/sharp_lemma_check.py` and `calib/sharp_nonmono.py` (numerical; also read `calib/coverage.py`). Run with `python3 -I`; they locate their files from their own folder | `calib/phi_cert.out`, `calib/qsharp_cert.out`, `calib/sharp_lemma_check.out`, `calib/sharp_nonmono.out`, `calib/coverage.out` |
| Oddness of the 19 certified fixed points of M_N and spectral bounds on the odd and even blocks of DT_N (companion, paragraph after `cor:batch`) | certified (interval arithmetic); the crossing of 1 by the even eigenvalue between f = 0.4 and 0.7 is not certified | `project/oddcert2.py`, `project/oc_even.py` with `project/detcert.py`, all run by `project/oddcert_run.sh` (`oddcert2.py` takes 20 s to 3 minutes per point); proof of the symmetry of the frozen map in `project/oddcert_EQUIV.md`. They import `project/` and read `dgt1/nodeN_x_*.npy` | `project/oc2_*.json`, `project/even_*.json`, `project/oddcert2.log`, `project/oc_even.log` |
| Log-concave extension of `cor:D3` (supplement, after `prop:Glimit`) | proved | none (proof in the supplement) | |

## Several equilibria of M_N at low persistence; the calibration points
| Result | Status | Code | Output |
|---|---|---|---|
| Symmetry-breaking pitchfork of M_N at rho = 1/2, a = 1 (companion, paragraph on symmetry breaking): odd point and even block at f = 0.54 to 0.95 | certified (crossing between 0.545 and 0.55; continuity numerical) | `pitchfork/pcert.py f` (uses `pitchfork/branch.py`, `project/oddcert2.py`, `project/detcert.py`, saved `pitchfork/xodd_*.npy`) | `pitchfork/pcert_*.json`, `pitchfork/pcert_*.log` |
| Non-odd mirror pair of fixed points of M_N at f = 0.56, 0.58, 0.60, 0.65, 0.70, 0.80, 0.95 | certified (Krawczyk, full space) | `pitchfork/asym.py f c r` (saved `pitchfork/xasym_*.npy`) | `pitchfork/asym_*.json`, `pitchfork/asym_*.log`; table in `pitchfork/PITCHFORK.md` |
| Condition D3 on the odd point and on the non-odd pair | certified (read off on the boxes), with the spectral radius of DT_N on each box of the pair; the summaries under the stationary law are numerical; notes in `pitchfork/econ/ECON.md` | `pitchfork/econ/econ.py f` | `pitchfork/econ/econ_*.log` |
| Non-odd branch of M_N at rho = 1/2, a = 1, for f in [0.65, 0.70] (companion, paragraph on symmetry breaking): one continuous branch through the certified pair members at both ends, 1,077 boxes of radius at most 2.9e-5, spectral radius of DT_N at most 0.981 and Condition D3 on every box | certified for M_N | `pitchfork/branchcert/pbranch.py rho f_start f_end tag` (four chains), `pitchfork/branchcert/stabchain.py tag`, `pitchfork/branchcert/glue.py` (uses `pitchfork/rho08/brho.py`, `pitchfork/rho08/asym_rho.py`, `project/oddcert2.py`, `project/r13_post.py`, saved `pitchfork/xasym_0.6500.npy`, `pitchfork/asym_0.6500.json`, `pitchfork/asym_0.7000.json`) | `pitchfork/branchcert/chain_s*.jsonl`, `stab_s*.jsonl`, `run_s*.log`, `stab_s*.log`, `branch_cert_rho0.5_f0.65_0.70.json`; notes in `pitchfork/branchcert/BRANCH.md` |
| Non-odd fixed point of the continuous model's solver at rho = 1/2, a = 1, f >= 0.55 | numerical | `asym/search_asym.py rho a f Np Nm amp`, `asym/asym_refine.py` (uses `project/r6_dyn.py` etc., `asym/gen_dyn.py`; saved Jacobians and points in `asym/out/`) | `asym/out/alog_*`, `asym/out/rlog_*` |
| Refined equilibria at ten uncovered calibration points (supplement, app:gapcalib) | numerical | `gap_calib/nlmpbe.py` (settings in `gap_calib/batch_all.txt`, `gap_calib/runbatch.sh`), checks `gap_calib/nlcheck.py`, `gap_calib/extra_check.py`, `gap_calib/d3check.py`, table `gap_calib/make_table.py` | `gap_calib/out/`, `gap_calib/summary.json`, `gap_calib/table.tex`, `gap_calib/extra_shipped.out` |

## Not used by any result
| Script | What it does | Status |
|---|---|---|
| `project/cert_all.py` (outputs `project/cert_all.json`, `project/cert_all.log`, `project/cert_all_centre.*`; count comparison `project/segdiff.py`, `project/segdiff.json`) | all 18 Krawczyk certificates in one run, with step counts frozen at the Newton starting point | not used: the companion cites `project/mn_selfcons.py`; with counts recomputed at the certified centre the test of this program fails at (0.5,0.95), (0.7,0.7), (0.7,0.95) |
| `dgt1/band/pp_prop_verify.py` | reruns the exact D1 test at the certificate rate of `pp_prop.py` on the pool-only profiles | no saved output (a run did not finish in 15 minutes); cited in no document |

## What is not here

- (H4) Z₂: `h1odd/h4_probe.py` (symmetric second differences of the continuous map at u_N, five directions, amplitudes 1e-5 to 6e-4; uses `h1odd/tmap.py`, `h1odd/cont.py`, `h1odd/r13_x_32_40.npy`), output `h1odd/h4_probe.log`. (H6): `h1odd/h6_probe.py` (uses `J64_160.npy`), outputs `h1odd/h6_probe_*.log`. Both are float, at u_N only. The (H3) float value 1.2e-4 and the (H5) values L₁ ≈ 0.05, 2.2e-5, 8.3e-4 and 4.0e-3 come from float computations whose scripts are not included; the open-problems note says so.
- The proofs are on paper (in the paper and the supplement). Scripts listed against proved results are checks, not part of the proofs, except where the status says certified.

## Timing

`closed_forms.py`, `theorem_h.py`, `ratio_rate.py` and the `selC/allC/` and `floor/` checks run in seconds to a couple of minutes. One evaluation of the continuous-map enclosure at 32 nodes takes 18 to 30 seconds; the 64/160 certificate with box shrinking takes about 16 minutes; the 256-node Jacobian at K = 160 takes about an hour.

## Other checks

| Result | Status | Script(s) | Output |
|---|---|---|---|
| Nested enclosure of radius 3.3e-11 on grid 64/160 (`thm:E`), from iterating the Krawczyk operator on the certified 1e-10 box | certified | `project/r17_kn160.py` (with `r16_shrink.py`) | `project/r17_kn_64_160.json`, `project/r16_shrink.json` |
| rho=0.7, f=1.12: where D_l>1 and D_l at the zero point (Section numerics) | numerical | `project/check_f112.py` (run with the project dir as argument) | `project/check_f112.out` |
| Split-pool PBE where a contractionary shock lowers the rate and later forecasts (`prop:allPBEpred`, Section econ) | numerical | `selC/allpbe/ce_split.py` (with `pbelib.py`) | `selC/allpbe/ce_split.out` |

## Standard D1; iterated D1 in the non-linear stage game
| Result | Status | Code | Output |
|---|---|---|---|
| Theorem B under standard D1; the two readings under which it fails (`prop:stdD1readings`, supplement `app:B`) | proved; identities checked in sympy; the two profiles checked numerically on grids | `stdD1/check_stdD1_sym.py`, `stdD1/check_examples_num.py` | `stdD1/check_stdD1_sym.out`, `stdD1/check_examples_num.out` |
| Iterated D1 in the non-linear stage game (`thm:nliterselect`, `prop:nltop`, `cor:nljump`): identities | proved; 28 identities checked in sympy | `nlsel/sym_nlsel.py` | `nlsel/sym_nlsel.out` |
| The same: bulges of the response hull and coverage of jumps in the ten computed gap games | numerical | `nlsel/coverage.py`, `nlsel/bulge.py` (read `gap_calib/out/nl_*.json`) | `nlsel/coverage.out`, `coverage.json`, `bulge_*.json` |
| The same: condition (T) near m_0 at the prior p = 0 | numerical | `nlsel/nearm0_T.py` (several minutes) | `nlsel/nearm0_T.out`, `nearm0_T.json` |
| The same: brute-force iterated D1 and D2 with two-dimensional responses (284 rate and rule pairs) | numerical | `nlsel/d1engine.py`, `nlsel/nl_stage.py`; `nlsel/toy_cubic.py` (7 profiles), `nlsel/comp_engine.py` (20 profiles) | `nlsel/toy_cubic.out`, `toy_cubic.json`, `nlsel/comp_engine.out`, `comp_engine.json` |

## Companion: second gap point, regularity, calibration points, the region in rho, D > 1 at rho = 0.9
| Result | Status | Code | Output |
|---|---|---|---|
| Exact gap fixed point at f = 0.6 (`prop:gapB06`; lemmas `lem:TZp`, `lem:LOC`, appendix `app:f06`) | computer-assisted proof, as `prop:gapB`; at the two switch priors the equilibrium property is part (e) of `thm:N` | `gapeq/f9_wrap.py l4_b1_run.py 0.6 160 8000` (about 10 minutes), `gapeq/f9_wrap.py l4_b2_cert.py 0.6` (about 15 minutes), `gapeq/f9_anch.py 0.6` (about 3 minutes), `gapeq/f9_x2.py 0.6` (seconds, PASS; the program binds each cell's constants to its own row; anchored term 0.00461067 < M = 0.005); modules `f9_common.py`, `f9_b1_core.py`; design step `f9_psi.py` (no bound depends on it); float solutions `f9_solve.py`. All run with `python3 -I` from any folder | `gapeq/f9_b1_run_0.6.*`, `f9_b2_cert_0.6.out`, `f9_anch_0.6.*`, `f9_x2_0.6.out`, `f9_solutions.npz`; note `gapeq/notes/F95.md` |
| The same test at f = 0.65 and 0.7 | fails (contraction radius only; theta < 1 and invariance hold) | `gapeq/f9_x2.py` | `gapeq/f9_x2_0.65_np480.out`, `f9_x2_0.7_np480.out` (both written by the program as it is in this archive); a finer defect run at f = 0.65 (`f9_b1_run_0.65_fine.*`) was not assembled |
| Through-zero row at f = 0.95 with `lem:TZp` | certified (0.73895 and 0.79942 on two balls); the anchored rows at f = 0.95 do not close | `gapeq/f9_tz.py 0.95 50000`, `gapeq/f9_tz.py 0.95 5000` | `gapeq/f9_tz_0.95_d1o50000.out`, `f9_tz_0.95_d1o5000.out` |
| Second derivatives, W^{2,inf} invertibility, (H1') and continuation in q at f = 0.4 and 0.6 (`prop:gapBreg`) | constants certified; computer-assisted given lemmas that are derived in `gapeq/notes/C21.md` and `H1PROPER.md`, not in the companion; one of them, the path calculus with three derivatives at through-zero priors (Lemma PC-T3 of `C21.md`), is a hypothesis and is not proved; the first statement of part (d) (exactly one fixed point for q in the short interval) does not use it; open: a Lipschitz bound in L(X2, X2), the anchored half at q_M | `gapeq/c21_w3.py`, `gapeq/c21_tz.py f`, `gapeq/hp_lip.py f`, `gapeq/hp_cont.py f` (module `hp_common.py`; seconds each); numerical cross-check `gapeq/c21_num.py`; base point q_M (not used) `gapeq/hp_qm.py` | `gapeq/c21_w3.out`, `c21_tz_0.4.out`, `c21_tz_0.6.out`, `hp_lip_*.out`, `hp_cont_*.out`, `c21_num.out`, `hp_qm.out` |
| Connected branch of exact gap fixed points from q_M over [q_M, 0.1477826], 22% of the gap, at s = 4/5, rho = 1/2, a = 1 (`prop:gapBqM`): local result on [q_M, q_M + 2.1e-4] and 192 glued continuation steps | computer-assisted; constants certified in interval arithmetic; the lemmas (free l*, virtual reference, G' cap, defect of a linear base point, gluing) are proved in `qm/QM.md`, not in the companion; the equilibrium property at the two switch priors is part (e) of `thm:N` | `qm/qm_b2.py 9/10 0.05 150 1e-3 DM` (about 1 minute), `qm/qm_anch.py r Ms` for r = 1e-5, 3e-5, 1e-4, 2e-4 (3 to 4 minutes each; arguments in `qm/QM.md`), `qm/qm_boot.py 1e-5 3e-5 1e-4 2e-4` (part (a), seconds), `qm/qm_chain.py Dstart dD 24 8` (eight runs of about 22 minutes, arguments in `qm/QM.md`), `qm/qm_glue.py` (joins, seconds); module `qm/qm_core.py`. Run with `python3 -I` from any folder | `qm/qm_b2_DM.*`, `qm/qm_anch_*.*`, `qm/qm_boot.*`, `qm/qm_chain_*.*`, `qm/qm_glue.out` |
| Fixed points of M_N' at the ten calibration points of the supplement (companion `csec:certcalib`, table `ctab:certcalib`) | certified for M_N' (Krawczyk; no backfire at path nodes; NL at every type); numerical for the continuous model | `gap_calib/cert/mn13.py`, `solve.py`, `krawczyk.py`, `readoff.py` (with `ia.py`, a copy of `project/r13_ia.py`), `make_cert_table.py`; `sh gap_calib/cert/rerun_all.sh 1`, `2`, `3` reruns all tests; `sh gap_calib/cert/runpts.sh ...` one point. Starting points from `gap_calib/out/nl_*.json` | `gap_calib/cert/kraw_*.json`, `readoff_*.json`, `rerun_all_*.out`, `rerun_bench_a1.out` (the benchmark a = 1, 15 s), `pt_*.out`, `cert_rows.tex` |
| Region of multiplicity in rho (companion, paragraph after symmetry breaking): crossing brackets at rho = 0.55, 0.6 and at f = 0.95; no crossing at 30 points with rho >= 0.65 | certified for M_N at the points; branches between points and the edge rho ~ 0.625 numerical | `pitchfork/rho08/pcert_rho.py rho f` (imports `project/` and `pitchfork/`), `pitchfork/rho08/brho.py` (continuation, numerical) | `pitchfork/rho08/region_certs.json`, `pc_*.log`, `REGION.md`, `RHO08.md`; `pitchfork/pcert_0.5600.json`, `pcert_0.5800.json`, `pcert_0.8000.json` |
| Non-odd pairs at rho = 0.525 to 0.6 (f = 0.95) and at (0.6, 0.99), with D3 on the pair and on the odd point and the spectral radius on the pair | certified for M_N | `pitchfork/rho08/asym_rho.py`, `pairstab.py`, `oddd3.py` (job list `jobs.txt`, `runjobs.sh`) | `pitchfork/rho08/asym_*.json`, `pairstab_*.json`, `oddd3_*.json`, `a_*.log` |
| D > 1 at rho = 0.9, f = 2.3: fixed point of M_N on grids 31/41 and 31/321 | certified for M_N; D_l(m0) in [1.03449, 1.03450] and [1.04551, 1.04553] | `dgt1/node_cert.py`, `dgt1/hyp_cert.py`, `dgt1/hyp_cert_p.py` | `dgt1/nodeN_kraw_0.9_2.3_31_*.json`, `nodeN_x_0.9_2.3_31_*.npy`, `nodecert_09_23_*.log`, `hc_09_23_41.log`, `hyp_cert_0.9_2.3_31_*.json`, `hyp_cert_p_0.9_2.3_31_*.json` |
| Off-grid bands of the D > 1 certificates: (1/2, 1.03), (0.7, 1.17), (0.9, 2.3) for M_N, and the map with exact stage play at rho = 0.7 and 0.9 | certified given the saddle-and-node theorem and the one-peak lemma of `dgt1/semidisc/notes/saddle_node.tex` (proved there, not in the supplement); at most two priors on each side of 0 left | `dgt1/semidisc/hyp_cert_p3.py rho f Np K r 160 18 1500` (set `XFILE` for a centre other than `nodeN_x_*`), with `dgt1/semidisc/abel_dD.py` | `dgt1/semidisc/hyp_cert_p3_*.json`, `hcp3_*.log`, `hcp3_MN_05_103_41.log` (124 s) |
| D > 1, map with exact stage play at rho = 0.7, f = 1.17 and rho = 0.9, f = 2.3 (`prop:Ttilde`) | computer-assisted (existence of a fixed point only; the enclosure code has not been checked by a second program); near two priors given the saddle-and-node theorem of `dgt1/semidisc/notes/saddle_node.tex` | `dgt1/semidisc/kc2_newton2.py` (centre), `dgt1/semidisc/kc2_Ax.py` (preconditioner), `dgt1/semidisc/enc2.py` (second-order enclosure, 64,000 steps), `dgt1/semidisc/kc2_kraw2.py` (test); each puts its own folder, `dgt1/` and `project/` on `sys.path` | `dgt1/semidisc/kc2_kraw_*.json`, `kc2_kraw2_*.log`, `enc2_*.json`, `enc2_*.log`, `kc2_x3_0.7_1.17.npy`, `kc2n2_x3_0.9_2.3.npy`, `kc2_A_*.npy` |
| Continuation in f at rho = 0.9 (where q̂_D lies) | numerical | `dgt1/semidisc/run_cont.py` | `dgt1/semidisc/cont_09_*.log` |

## Zero at an end type, equilibria with a level, other output weights, two pools, the longer branch

Folders: `stage_endzero/`, `level/`, `locq0/weights/`, `onesided/identity/`, `dgt1/twopools/`, `logconcave/`, `qx/`, `h4cells/`, `checks_v3/`. Each output of the first six has the command that produced it as its first line. All run with `python3 -I`.

| Result | Status | Script(s) | Output |
|---|---|---|---|
| Zero of Δ at an end type (`thm:N`, part (e); supplement `par:endzero`, `par:switchC11`) | proved; numerical illustration on a family of non-linear stage games (limit of the plays of parts (b), (c), global incentive compatibility, deterrence off path) | `stage_endzero/p03_switch_check.py` (seconds); a second example `checks_v3/t6_endzero.py` | `stage_endzero/p03_switch_check.out`, `checks_v3/t6_endzero.out` |
| Equilibria with a level (supplement `prop:level`; the paragraph after `thm:A3`) | proved; the values of q_0 (0.540, 0.400, 0.291 at a = 1, 4, 10, s = ρ = ½) and the comparison with the certified brackets of M_N are floating point | `level/p06_level_mode.py` (level matrix, q_0, brackets), `level/p06_affine_check.py` (the affine equilibria from the primitive equations, bounded shocks); a second computation `checks_v3/t5_level.py` | `level/p06_level_mode.out`, `level/p06_affine_check.out`, `checks_v3/t5_level.out`. The last table of `p06_affine_check.out` scans the branch for solutions of the level equation: at most one in each of the 144 cases, none at s = 0.8 with rho = 0.8, 0.9 and at s = 0.95, and for high persistence and low output weight a solution above q*. In `p06_level_mode.out` four rows print q0 = q* with D0 = 1 (recognizable by D0=1.000000 and a level eigenvalue different from 1): that is the end of the search bracket, not a solution; the solution lies above q* there (0.2047 at s = 0.5, rho = 0.8, a = 1) |
| Biased equilibria near q_0 beyond affine outcomes | not decided: a floating-point test with the solver `gap_calib/nlmpbe.py` on the full space did not converge well enough to tell | `level/p06_level_test.py` | `level/p06_level_qlo.out`, `level/p06_level_qhi.out` |
| q = 0 local uniqueness for output weights a in [0.2, 100] (supplement `rem:locq0a`, `tab:locq0a`) | proved; constants certified in 30-digit interval arithmetic on 3,111 boxes that cover the range, largest factor below 0.9941; at single weights the largest radius found is certified in 40-digit interval arithmetic (the table of the supplement) | `locq0/weights/p07_interval_range.py 0.0010 0.2 100 1.002` (several minutes), `locq0/weights/sens_constants_a.py` (the table, in interval arithmetic; about two minutes), `locq0/weights/p07_sens_constants_a.py` (the same constants in floating point, on a grid of radii), `locq0/weights/p07_numeric_test.py` (direct test of the bound) | `locq0/weights/p07_interval_range.out`, `p07_interval_endpoint.out`, `sens_constants_a.out`, `p07_sens_constants_a.out`, `p07_numeric_test.out` |
| One-sided floor: identity for the gap at an end type (open-problems note) | proved; identity checked in sympy | `onesided/identity/p08_identity.py` | `onesided/identity/p08_identity.out` |
| Two-pool profiles that pass iterated D1 when a < D(D−2) (supplement `app:dgt1`, the third search) | numerical, not certified: 32 profiles in 9,000 random draws, each of which passes the test of the search (in its second stage about 2,200 rates on 601 types, with 400 rates next to the two pool rates), and two of which were re-tested at 6,800 rates (`p10_survivor_check.out`); D between 4.2 and 7; six stored profiles (`uniform_survivors.json`; D from 5.22 to 5.99, a from 7.1 to 11.6, C from 1.82 to 2.00) pass at 4,876 to 5,000 rates each, and at 800 further rates when only types still in play may delete, in this engine (`p10_stored.py`); no profile found in 9,000 draws with a > D(D−2) | engine `dgt1/twopools/p10_twopool.py`, windows next to the pool rates `p10_window.py`, search `p10_search2.py MODE DRAWS SEED NPROC` (105 to 909 seconds per run on up to 4 processes), the six stored profiles `p10_stored.py`, checks `p10_sanity.py`, `p10_robust.py`, `p10_brute.py`, `p10_edge.py`, `p10_survivor_check.py`, scans `p10_scan.py`, `p10_bscan.py`, `p10_diag.py` | `dgt1/twopools/p10_search2_*.out`, `p10_stored.out` and the other `.out` files |
| Without log-concave components the step from an increasing continuation value to G′ ≥ 0 fails (supplement `app:Glimitlc`) | numerical (quadrature); the mechanism is exact with point masses | `logconcave/p12d_nonlogconcave.py` (seconds) | `logconcave/p12d_nonlogconcave.out` |
| Connected branch, first stretch of part (d) of `prop:gapBqM`: 234 balls to q = 0.1693195321 (44.87% of the gap; both rounded down) | computer-assisted, as parts (a), (b); derivation note `qx/QX.md`; uses the engines of `gapeq/` and `qm/` | `qx/qx_chain.py` (six runs `s1` to `s6g`, about 16 seconds per ball after an engine band of several minutes), joins `qx/qx_glue.py` (1 second), second runs of single balls `qx/qx_verify.py`, `qx_b2_check.py`, `qx_rmt_check.py`; engines `qx_core.py`, `qx_b2.py` | `qx/qx_chain_s*.json`, `qx_chain_s*.out`, `qx/qx_glue.out`, `qx/qx_verify_s*.out` |
| Second stretch of part (d): balls used above the risk of their base point (`lem:DEFshift`, `lem:DG`) | `lem:DG` proved; `lem:DEFshift` proved given Lemma DEF of `qm/QM.md`; balls computer-assisted with the engine of `qx_chain.py`, patched in three places that the header of `qy_chain.py` lists | `qx/qy_chain.py` (first 14 balls), `qx/qy_long.py long SECONDS` (the long run: resumable, one state file) | `qx/out/qy_a.json`, `qy_a.log` (14 balls); `qx/out/qy_long.json` (final state: all 540 balls of the second stretch), `qy_long.log` (one line per trial of a ball, from ball 15 on), `qy_long*.stdout` |
| Spline base point at f = 0.52 (companion, proof of `prop:gapBqM`; not joined to the branch) | computer-assisted, as `prop:gapB06`, with slope radius 2e-5 and second-derivative cap M = 0.006: contraction factor at most 0.77704002, radius test 5.03005e-6 <= 2e-5, image curvature at most 0.005713 <= M (PASS). With the cap M = 0.005 of the point f = 0.6 the invariance test fails (bound 0.00537516 > 0.005); that attempt is kept in the files `*_M0.005.*` | the chain of `prop:gapB06` at f = 0.52: `gapeq/f9_solve.py 0.52`, `f9_psi.py 0.52 2e-5`, `f9_wrap.py l4_b1_run.py 0.52 160 8000` (21 minutes), `f9_wrap.py l4_b2_cert.py 0.52` (59 minutes), `f9_anch.py 0.52 1/50000 3/500` (11 minutes; the only step besides the last that depends on M), `f9_x2.py 0.52` (seconds) | `gapeq/f9_*_0.52.*`; the attempt with M = 0.005: `f9_anch_0.52_M0.005.*`, `f9_x2_0.52_M0.005.out`; log of the run with M = 0.005, `gapeq/f9_run_0.52.log` (its last block shows a PASS that is wrong; the result is in `f9_x2_0.52_M0.005.out`, and the first line of the log says so) |
| First-order bound in place of (H4) of the conditional argument at f = 0.1, on cells of priors that cover [0, 1] (open-problems note; not used in the paper, the supplement or the companion) | certified in interval arithmetic, given the kernel formula for the derivative of the map: every cell bound is below the budget 0.6097 (rounded down; computed in fractions by `assemble_H4.py` from the closing inequality at r = 6e-4 without (H3)); on [0.22, 0.82] fourteen cells of width 0.04 and two of width 0.02 (the cell [0.78, 0.82] as a whole gives 0.6104, above the budget; its two halves give 0.5548 and 0.5670 and are used), bounds 0.4652 to 0.5872 (rounded up); largest cell bound 0.6005 on [0.87, 0.875]; the anchored cell at the prior 0.95 is computed with `cell_an.py` and includes its end masses; the other cells outside [0.22, 0.82] as stored. This is a bound on the first-order quantity sup ||DT − J_0||, which does the work of Z_2 ≤ 276 in the closing inequality; it is not (H4) as stated (Z_2 ≤ 20) | `h4cells/run_gap_cells.py NP` (calls `h4cells/cell_tz.py` on each cell; 20 to 23 minutes per cell on 2 or 3 processes, about six hours in all), strips `lv_strip.py`, the two half cells `cell_tz.py 0.79 0.01 1000` and `cell_tz.py 0.81 0.01 1000`; the cell at the prior 0 `cell_near0.py 0 0.02 1000`, the switch cells `cell_sw.py` with their switch-side strips `strip_sw.py` (module `lv_swstrip.py`), the anchored cells `cell_an.py pc 0.01 2000` (module `lv_anchor.py`), assembly `assemble_H4.py` (seconds; reads the cell files: no gap in [0, 1], upper bounds printed rounded up, the budget rounded down), modules `lv_*.py`, `r*.py` | `h4cells/cells/tz_+0.2400_0.0200.json` to `tz_+0.7600_0.0200.json`, `tz_+0.7900_0.0100.json`, `tz_+0.8100_0.0100.json` (field `bound_total`; `tz_+0.8000_0.0200.json` is kept and is not used by the assembly), printed lines of the two half cells and of the anchored cell at 0.95 `h4cells/half_cell_0.79.out`, `half_cell_0.81.out`, `anchored_cell_0.95.out`, `h4cells/assemble_H4.out`, logs `h4cells/run_gap_cells*.log` |
| The calibration table (`tab:calib`) at unrounded frequencies; a repeat run of the D > 1 certificates of `dgt1/` and `dgt1/semidisc/` | numerical recomputation; a comparison of a repeat run with the stored outputs (the outputs of the repeat run are not included) | `checks_v3/t1b_table3.py`, `checks_v3/t11_dgt1_compare.py` | `checks_v3/t1b_table3.out`, `checks_v3/t11_dgt1_compare.out` |

Notes on `qx/`. The folder is self-contained: besides the `qx_` and `qy_` programs it holds the engine modules they import (`qm_core.py`, `qm_b2.py`, `hp_common.py`, `gapmodel.py`, `f9_common.py`, `f9_b1_core.py`, `l4_b1_core.py`, `l4_b2_core.py`, `l4_b3_core.py`, `l4_rig.py`, `l5_sliver.py`, `c_vendor/`) and the stored outputs they read (`b4_cw.out`, `c21_w3.out`, `l4_b2_cert_0.4.out`, `l4_b4_anch_0.4.json`, `l5_b3_nk2.out`, `l5_b4_x2_0.4.out`, `l5_sliver_0.4.json`, `r1_solutions.npz`, `qm_glue.out`, `qm_chain_114693_125000.json`). These are the files of `gapeq/` and `qm/`; `qm_core.py` and `qm_b2.py` differ from the copies in `qm/` only in the line that sets the module path. `qx_chain.py` and `qx_verify.py` write their logs to the folder named by the environment variable `QX_OUTDIR`.

The long run. `qy_long.py` runs on one process and writes its state file after every ball, so a run that stops is continued from the file. The state in this archive is the final one: it holds the 540 balls of the second stretch (the first 14 were taken over from `qy_a.json`, the others were computed by the long run); the log has one line per trial of a ball, from ball 15 on, with its time in seconds (about one minute per ball, 7 to 12 minutes per engine band). Two balls (15 and 151) needed further trials with a shorter step because the join test failed (one further trial at ball 15, three at ball 151); no ball failed its contraction test. The run was ended at ball 540 by a stop file (last lines of `qy_long.log`: "[stop] stop file found", then the state line): this was a stop of the run, not a failed test; no further ball was tried. Final state: 540 balls certified and joined, radii 2.4e-5 to 2.8e-5, largest contraction factor 0.824255, largest defect at the base point 7.909e-6, largest value of the radius test 0.993958 of the radius; the branch reaches D = 236317599/250000000 = 0.945270396 and q >= 0.1734491248 (rounded down; the log prints this value rounded to nearest, 0.1734491249), 49.2% of the gap (rounded down). Where linear base points end is an estimate (a little under 50% of the gap), not a result. The end point quoted in the companion and the note is that of the last ball of the state file `qx/out/qy_long.json`. The logs print values rounded to nearest (`qy_long.log`: 0.1734491249; `qx_glue.out`: 0.1693195322 and 44.88%), and the papers quote them rounded down (0.1734491248; 0.1693195321 and 44.87%).

Further notes on `qx/`. Percentages of the gap in the documents are computed with the exact gap q* - q_M = 0.0942048840 (q* = 202/913, q_M = 0.127043746889534) and rounded down; `qx_glue.py` prints its percentages with the rounded constant 0.09420625, which changes no printed digit. The six balls and four engine bands of `qx_verify_s1.out`, `qx_verify_s4.out` and `qx_verify_s5.out` were recomputed on the machine of the first runs and are bitwise identical to the stored records. On a second machine two further balls pass again, with differences in the last digits of some floating-point bounds (`qx_verify_s6g.out`, which therefore ends with "identical: False"); the grids of the float engine depend on the last digit of the library logarithm, and every recomputed bound passes its test. `qx_chain_s6g.out` contains the lines after each restart two or three times (three "[resume]" lines); the record `qx_chain_s6g.json` has each ball once.

Outputs and logs. The outputs and logs are kept as the programs wrote them. Some contain paths of the machine on which they were run (`/mnt/...`); these have no meaning for a reader. The files `qx/out/qy_long_guard.stdout`, `qx/out/qy_long_resume1.stdout`, `h4cells/run_gap_cells_resume1.log` and `h4cells/run_gap_cells_part1.log` are logs of the continued runs.

## Which document cites which script

Paths are relative to `code/`. Generated from the `\src{...}` commands of the paper, the supplement and the companion. The note names folders and files of the archive in its "Sources" paragraphs; they are not in this table.

| Path | Cited in |
|---|---|
| `README.md` | paper, companion |
| `asym/asym_refine.py` | companion |
| `asym/search_asym.py` | companion |
| `calib/calib_final.py` | paper |
| `calib/chiU.py` | supplement |
| `calib/markov.py` | supplement |
| `calib/phi_cert.py` | supplement, companion |
| `calib/qM_weight.py` | supplement |
| `calib/qsharp_cert.py` | supplement, companion |
| `calib/sharp_lemma_check.py` | supplement |
| `calib/sharp_nonmono.py` | supplement |
| `closed_forms.py` | paper, companion |
| `dgt1/README.md` | companion |
| `dgt1/band/b_inner.py` | supplement |
| `dgt1/band/band_check.py` | supplement |
| `dgt1/band/endtest2.py` | supplement |
| `dgt1/band/gsolve.py` | supplement |
| `dgt1/band/gtriage.py` | supplement |
| `dgt1/band/pp_prop.py` | supplement |
| `dgt1/band/search/` | supplement |
| `dgt1/check_nprime.py` | supplement, companion |
| `dgt1/hyp_cert.py` | companion |
| `dgt1/hyp_cert_p.py` | companion |
| `dgt1/kc2_A.py` | companion |
| `dgt1/kc2_kraw.py` | companion |
| `dgt1/kc2_newton.py` | companion |
| `dgt1/node_cert.py` | companion |
| `dgt1/node_disc.py` | companion |
| `dgt1/node_enc.py` | companion |
| `dgt1/nodecert_09_23_321.log` | companion |
| `dgt1/nodecert_09_23_41.log` | companion |
| `dgt1/par_enc.py` | companion |
| `dgt1/semidisc/abel_dD.py` | companion |
| `dgt1/semidisc/enc2.py` | companion |
| `dgt1/semidisc/hcp3_MN_05_103_41.log` | companion |
| `dgt1/semidisc/hyp_cert_p3.py` | companion |
| `dgt1/semidisc/kc2_Ax.py` | companion |
| `dgt1/semidisc/kc2_kraw2.py` | companion |
| `dgt1/semidisc/kc2_newton2.py` | companion |
| `dgt1/semidisc/notes/saddle_node.tex` | companion |
| `dgt1/semidisc/run_cont.py` | companion |
| `dgt1/slab_enc.py` | companion |
| `dgt1/twopools/p10_stored.out` | supplement |
| `dgt1/twopools/p10_survivor_check.out` | supplement |
| `dgt1/var_enc.py` | companion |
| `fcr/check_rhobar.py` | supplement |
| `fcr/v2_qM.py` | companion |
| `fcr/v3_c2cert.py` | companion |
| `fcr/v5_offsing.py` | supplement |
| `fcr/v7_second.py` | supplement, companion |
| `floor/asym_sep.py` | supplement |
| `floor/f11.py` | supplement |
| `floor/f16.py` | supplement |
| `floor/floor_F5_backfire.py` | supplement |
| `floor/floor_dyn.py` | supplement |
| `floor/flooredge_top_cert.py` | supplement, companion |
| `floor/n14.py` | supplement |
| `floor/n16.py` | supplement |
| `floor/rho0_cert.py` | supplement, companion |
| `floor/verify_dgt1.py` | supplement |
| `floor/verify_floor.py` | supplement |
| `fold/r2_qcurve.py` | supplement |
| `fold/r2_qcurve2.py` | companion |
| `forecast/gap/` | companion |
| `forecast/gap/gap_forecasts.py` | companion |
| `forecast/horizon_sweep.py` | companion |
| `forecast/v10_forecasts.py` | paper |
| `gap_calib/batch_all.txt` | supplement |
| `gap_calib/cert/` | companion |
| `gap_calib/cert/ia.py` | companion |
| `gap_calib/cert/krawczyk.py` | companion |
| `gap_calib/cert/make_cert_table.py` | companion |
| `gap_calib/cert/mn13.py` | companion |
| `gap_calib/cert/readoff.py` | companion |
| `gap_calib/cert/rerun_all.sh` | companion |
| `gap_calib/cert/runpts.sh` | companion |
| `gap_calib/cert/solve.py` | companion |
| `gap_calib/d3check.py` | supplement |
| `gap_calib/extra_check.py` | supplement |
| `gap_calib/make_table.py` | supplement |
| `gap_calib/nlcheck.py` | supplement |
| `gap_calib/nlmpbe.py` | supplement |
| `gap_calib/out` | supplement |
| `gapeq/` | companion |
| `gapeq/b4_cw.py` | companion |
| `gapeq/c21_num.py` | companion |
| `gapeq/c21_tz.py` | companion |
| `gapeq/c21_w3.py` | companion |
| `gapeq/f9_anch.py` | companion |
| `gapeq/f9_b1_core.py` | companion |
| `gapeq/f9_common.py` | companion |
| `gapeq/f9_psi.py` | companion |
| `gapeq/f9_solve.py` | companion |
| `gapeq/f9_tz.py` | companion |
| `gapeq/f9_wrap.py` | companion |
| `gapeq/f9_x2.py` | companion |
| `gapeq/hp_common.py` | companion |
| `gapeq/hp_cont.py` | companion |
| `gapeq/hp_lip.py` | companion |
| `gapeq/hp_qm.py` | companion |
| `gapeq/l4_b1_run.py` | companion |
| `gapeq/l4_b2_cert.py` | companion |
| `gapeq/l4_b3_anch.py` | companion |
| `gapeq/l4_b3_core.py` | companion |
| `gapeq/l4_b3_nk2.py` | companion |
| `gapeq/l4_b4_anch.py` | companion |
| `gapeq/l4_b4_x2.py` | companion |
| `gapeq/l4_rig.py` | companion |
| `gapeq/l5_b3_nk2.py` | companion |
| `gapeq/l5_b4_x2.py` | companion |
| `gapeq/l5_check.py` | companion |
| `gapeq/l5_sliver.py` | companion |
| `gapeq/l_tz.py` | companion |
| `gapeq/notes/` | companion |
| `gapeq/notes/C21.md` | companion |
| `gapeq/notes/F95.md` | companion |
| `gapeq/notes/H1PROPER.md` | companion |
| `h1odd/hyp_probes/` | companion |
| `h1odd/s5_kn_odd_cert.py` | companion |
| `level/p06_affine_check.out` | paper, supplement |
| `locq0/bounds_a1.py` | supplement |
| `locq0/sens_constants.py` | supplement, companion |
| `locq0/sens_numeric.py` | supplement, companion |
| `locq0/sens_symbolic.py` | supplement, companion |
| `locq0/weights/p07_interval_endpoint.out` | supplement |
| `locq0/weights/p07_interval_range.py` | supplement |
| `locq0/weights/sens_constants_a.py` | supplement |
| `nlsel/comp_engine.py` | supplement |
| `nlsel/coverage.py` | supplement |
| `nlsel/d1engine.py` | supplement |
| `nlsel/nearm0_T.py` | supplement |
| `nlsel/sym_nlsel.py` | supplement, companion |
| `nlsel/toy_cubic.py` | supplement |
| `onesided/analyze.py` | supplement |
| `onesided/linear_checks.py` | supplement |
| `onesided/make_tex.py` | supplement |
| `onesided/onesided.py` | supplement |
| `onesided/out/grid_check` | supplement |
| `onesided/out/other_runs` | supplement |
| `onesided/table.py` | supplement |
| `pitchfork/PITCHFORK.md` | companion |
| `pitchfork/asym.py` | companion |
| `pitchfork/branch.py` | companion |
| `pitchfork/branchcert/BRANCH.md` | companion |
| `pitchfork/branchcert/glue.py` | companion |
| `pitchfork/branchcert/pbranch.py` | companion |
| `pitchfork/branchcert/stabchain.py` | companion |
| `pitchfork/econ/econ.py` | companion |
| `pitchfork/pcert.py` | companion |
| `pitchfork/rho08/REGION.md` | companion |
| `pitchfork/rho08/asym_rho.py` | companion |
| `pitchfork/rho08/brho.py` | companion |
| `pitchfork/rho08/oddd3.py` | companion |
| `pitchfork/rho08/pairstab.py` | companion |
| `pitchfork/rho08/pcert_rho.py` | companion |
| `pitchfork/rho08/region_certs.json` | companion |
| `project/cert_all.py` | companion |
| `project/check_f112.py` | companion |
| `project/detcert.py` | companion |
| `project/mn_selfcons.log` | companion |
| `project/mn_selfcons.py` | companion |
| `project/oc_even.py` | companion |
| `project/oddcert2.py` | companion |
| `project/oddcert_EQUIV.md` | companion |
| `project/oddcert_run.sh` | companion |
| `project/r10_epsmax.py` | companion |
| `project/r11_T2bv.py` | companion |
| `project/r12_Tstar_iv.py` | companion |
| `project/r12_close.py` | companion |
| `project/r13_batch.py` | companion |
| `project/r13_disc.py` | companion |
| `project/r13_krawczyk.py` | companion |
| `project/r13_post.py` | companion |
| `project/r14_enc.py` | companion |
| `project/r14_recert.py` | companion |
| `project/r15_between.py` | companion |
| `project/r15_graded.py` | companion |
| `project/r15_kn.py` | companion |
| `project/r16_g2_baseline_facts.py` | supplement |
| `project/r16_g2_cert.py` | supplement, companion |
| `project/r16_g2_example.py` | supplement |
| `project/r16_g2_monotone.py` | supplement |
| `project/r16_g2_numeric.py` | supplement |
| `project/r16_g2_symbolic.py` | supplement |
| `project/r16_kn_small.py` | companion |
| `project/r16_kn_w.py` | companion |
| `project/r16_shrink.py` | companion |
| `project/r16_switch.py` | companion |
| `project/r17_kn160.py` | companion |
| `project/r6_gap.py` | companion |
| `project/r7_anderson.py` | companion |
| `project/r8_lambda.py` | companion |
| `project/r8_qhat.py` | companion |
| `project/r9_fold.py` | companion |
| `project/r9_fold_odd.py` | companion |
| `project/read_off_160.py` | companion |
| `project/ups_sources.py` | companion |
| `qm/BOUND4.md` | companion |
| `qm/QM.md` | companion |
| `qm/qm_anch.py` | companion |
| `qm/qm_b2.py` | companion |
| `qm/qm_boot.py` | companion |
| `qm/qm_chain.py` | companion |
| `qm/qm_core.py` | companion |
| `qm/qm_glue.py` | companion |
| `qx/QX.md` | companion |
| `qx/out/qy_long.json` | companion |
| `qx/out/qy_long.log` | companion |
| `qx/qx_b2.py` | companion |
| `qx/qx_chain.py` | companion |
| `qx/qx_core.py` | companion |
| `qx/qx_glue.py` | companion |
| `qx/qy_chain.py` | companion |
| `qx/qy_long.py` | companion |
| `ratio_rate.py` | paper |
| `selC/allC/check_allC.py` | supplement |
| `selC/allC/check_allC_ind.py` | supplement, companion |
| `selC/allC/check_allC_ind_grid.py` | supplement |
| `selC/allC/run_backfire_example.py` | companion |
| `selC/allC/run_thm.py` | companion |
| `selC/allC/sym_allC.py` | supplement |
| `selC/allpbe/ce_split.py` | paper |
| `selC/brute_uniform.py` | supplement |
| `selC/cert_uniform.py` | supplement |
| `selC/d1exact.py` | supplement |
| `selC/finitepool/cert_ext.py` | companion |
| `selC/finitepool/cert_modelprior.py` | companion |
| `selC/finitepool/cert_modelprior_ext.py` | companion |
| `selC/finitepool/cert_modelprior_ext_result.json` | companion |
| `selC/finitepool/cert_window.py` | companion |
| `selC/finitepool/cert_window_ext.py` | companion |
| `selC/finitepool/d1cap/brute_nonuni.py` | companion |
| `selC/finitepool/d1cap/capall.py` | companion |
| `selC/finitepool/d1cap/caps_certified.py` | companion |
| `selC/finitepool/d1cap/caps_numbers.py` | companion |
| `selC/finitepool/d1cap/cert_cap_anyprior.py` | companion |
| `selC/finitepool/d1cap/cert_cap_uniform.py` | companion |
| `selC/finitepool/d1cap/sym_topgap.py` | companion |
| `selC/finitepool/d1lib.py` | companion |
| `selC/finitepool/stretchbound/sym_check.py` | companion |
| `selC/finitepool/uni_window.py` | companion |
| `selC/finitepool/unicert/cert_uniform.py` | companion |
| `selC/indep_check.py` | supplement |
| `selC/iter/iterD1b.py` | supplement |
| `selC/iter/sym_item9.py` | supplement |
| `selC/iterselect/adversarial3.py` | supplement |
| `selC/iterselect/dgt1_iter.py` | supplement |
| `selC/iterselect/jump_examples.py` | supplement |
| `selC/iterselect/near_top.py` | supplement |
| `selC/iterselect/own_check.py` | supplement |
| `selC/iterselect/run_examples.py` | supplement |
| `selC/iterselect/rv2_checks.py` | supplement |
| `selC/iterselect/sub_neartop.py` | supplement |
| `selC/iterselect/sym_iterselect.py` | supplement |
| `selC/iterselect/sym_v6.py` | supplement |
| `selC/jumps/ascan.py` | companion |
| `selC/jumps/certify_core.py` | supplement, companion |
| `selC/jumps/check_lemmas.py` | supplement |
| `selC/jumps/check_vs_core.py` | supplement |
| `selC/jumps/core_detail.py` | supplement |
| `selC/jumps/core_refinements.py` | supplement |
| `selC/jumps/core_region.py` | supplement |
| `selC/jumps/core_verify.py` | supplement |
| `selC/jumps/iterated_test.py` | supplement |
| `selC/jumps/omega_inf.py` | supplement |
| `selC/jumps/shapeI_brute.py` | supplement |
| `selC/jumps/threshold.py` | supplement, companion |
| `selC/jumps/threshold_exact.py` | supplement |
| `selC/nobackfire/scan_bfpool.py` | supplement |
| `selC/pool_uniform.py` | supplement |
| `selC/sym_check.py` | supplement |
| `stdD1/check_examples_num.py` | supplement |
| `stdD1/check_stdD1_sym.py` | supplement |
