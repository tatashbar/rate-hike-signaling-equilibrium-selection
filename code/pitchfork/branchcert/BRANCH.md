The scripts run with python3 -I from any folder and read and write in this folder. The four chains
were made by `pbranch.py 0.5 0.65 0.6625 s1`, `pbranch.py 0.5 0.6625 0.675 s2`, `pbranch.py 0.5 0.675 0.6875 s3` and
`pbranch.py 0.5 0.6875 0.70 s4` (logs run_s1..s4.log), the stability and D3 records by `stabchain.py s1` to `s4`
(stab_s*.jsonl, stab_s*.log), and the assembled certificate by `glue.py`. They use code/project (interval arithmetic,
model, Krawczyk test, read-off of D3), code/pitchfork/rho08 (brho.py, asym_rho.py) and the certified pair records
asym_0.6500.json, asym_0.7000.json and xasym_*.npy in code/pitchfork.

# Certified biased branch, ρ = 1/2, f ∈ [0.65, 0.70] (M_N, 32/40, s = 1/2, a = 1)

Result (certified for M_N, interval arithmetic): for every q between q(0.65) and q(0.70) (the model's exact rational q
at those two floor-risk levels; q is increasing in f), M_N has a non-odd fixed point x_a(q), unique in a box of radius
at most 2.9e-5, depending continuously on q, and equal at the two ends to the certified pair members (Π(0) = 0.1087
at f = 0.65 and 0.1363 at f = 0.70). By equivariance R x_a(q) is the mirror branch. Every box misses Fix(R) by a
factor ≥ 9,400 in radius, so the branch never meets the odd one.

Method (pbranch.py, glue.py):
- 1,077 parameter intervals Q_i = [q(f_i), q(f_{i+1})], consecutive ones sharing exact rational endpoints.
- On each, a parametric Krawczyk test with q an interval: F is affine in q (r13_disc line 257), so
  A F(x̃, Q) = A F(x̃, q_m) + (Q − q_m) A (F(x̃,1) − F(x̃,0)) in interval arithmetic, and
  |A F(x̃,Q)| + |I − A J(X,Q)| r < r with X = x̃ ± r. Max ‖I − AJ‖ = 0.382.
- Frozen counts checked canonical on every box (counts_on_box), so each zero is a fixed point of M_N.
- Joins: the point Krawczyk image at the right end q_{i+1}, which contains x_a(q_{i+1}), lies inside X_{i+1}
  (checked in the run inside each of the four chains, and in glue.py across them).
- Ends: the certified pair box at f = 0.65 (member x_a) and at f = 0.70 (member R of the saved x_a, i.e. the one with
  Π(0) > 0) lie inside the first and last boxes.
- Output: branch_cert_rho0.5_f0.65_0.70.json (all_ok: true), chain_s1..s4.jsonl. Four processes, about 40 minutes.

Stability and D3 along the whole branch (stabchain.py, stab_s1..s4.jsonl): on every one of the 1,077 boxes, with q its
interval, ρ(DT_N) ≤ ‖[DT_N]^k‖^{1/k} ≤ 0.9801 (k = 4096) over the interval matrix, and D3 read off rigorously on the box:
sup Π'/ψ* ≤ 0.788, inf Π'/ψ* ≥ 0.738, margin (iii) ≥ 0.089. Counts re-checked canonical. All 1,077 pass. The bound is
loose enough that boxes up to r = 3e-5 still give 0.9875 at f = 0.65, so a coarser cover would also have worked.

Why not in ρ (0.55 → 0.6): ρ enters the prior nodes and the exact weights W̄ as rationals, so an interval in ρ needs an
interval build of the whole discretisation, which the code does not have. And at ρ = 0.6, f = 0.95 the interval
Jacobian widens like 2e8·r at prior nodes 10–11 (1.7e4·r at ρ = 1/2), so boxes there must stay below about 1e-10 and a
chain would need millions of boxes. The earlier remark that parametric continuation is infeasible applies there, and near
the crossing, not on this segment.
