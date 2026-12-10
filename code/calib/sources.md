# Data sources of the calibration table

The model numbers are computed by `calib_final.py` (output `calib_final_output.txt`; it imports `calib.py` and `../closed_forms.py`) from the federal funds rate file in this folder and the values of s below. The program that computes s from the public series of Jarocinski and Karadi is not included; the formula is in the table.

## 1. Data inputs

| Number in text | Value | Source and location |
|---|---|---|
| Jarocinski-Karadi update: announcements, sample | 334; 1990-02-08 to 2026-09-16 | file `shocks_fed_jk_t.csv` of the public repository `marekjarocinski/jkshocks_update_fed` (not redistributed here) |
| s, simple sign split ("poor man's") | 0.068 (bootstrap 95% [0.037, 0.120]) | cov(CBI_pm, pc1)/var(pc1) on that file |
| s, median rotation (central 0.2) | 0.207 ([0.118, 0.283]) | the same with CBI_median |
| "about one third of announcements" with the information sign | "around one third of FOMC announcements since 1990" (p. 4); "34% of the internal data points are in quadrants I and III" (p. 10), 239 announcements 1990-2016 (p. 9). In the update data: 0.35 of 329 nonzero announcements | ECB Working Paper 2133 |
| information shocks explain "33 percent" of US high-frequency variation | "around 50 percent of high frequency variation versus 33 percent in the US" | ECB Working Paper 2133, p. 3 (non-technical summary) |
| ELB months, 1990-01 to 2023-12 | 109 of 408 | `fedfunds_monthly_1990_2023.csv` (series FEDFUNDS, Board of Governors of the Federal Reserve System, from FRED, Federal Reserve Bank of St. Louis) |
| ELB quarters (quarterly average <= 0.25) | 36 of 136 = 0.2647; spells 2009Q1-2015Q4 (28) and 2020Q2-2022Q1 (8) | the same; `calib_final_output.txt`, line 1 |
| Entry rate | 2 of 99 = 0.0202 | the same |
| Stay rate (not in text) | 34 of 36 = 0.944 | the same |

In the federal funds file the entries into the lower-bound spells are at 2008-12 (0.16) and 2020-04 (0.05) and the exits after 2015-12 (0.24) and 2022-03 (0.20); quarterly averages 2008Q4 = 0.51, 2015Q4 = 0.16, 2020Q1 = 1.26 and 2022Q1 = 0.12.

## 2. Published estimates quoted

| Number | Source and location |
|---|---|
| Blue Chip output-growth response 1.01 (0.32), 1995-2014 | Nakamura and Steinsson (2018), Table III. The table note says "average forecasted value of output growth over the next three quarters"; the text says "over the next year" |
| Information share 0.68 [0.33, 0.84] | Nakamura and Steinsson (2018), Table IV |
| Scaling: the shock moves the 1-year yield by 1 | Nakamura and Steinsson (2018) (not used in the text) |
| Table 1 Panel B: GDP 0.920 (0.376) (also unemployment -0.165 (0.293), CPI 0.062 (0.249), not in text) | Bauer and Swanson (2023), Table 1, 1/1995-3/2014, N = 120 |
| Table 4: GDP -0.588 (0.261), CPI -0.035 (0.160) (unemployment 0.328 (0.135), not in text) | Bauer and Swanson (2023), Table 4, 1/1990-6/2019, N = 217 |
| Horizon: change in the average of the 1-, 2- and 3-quarter-ahead forecasts; example "the 1-quarter-ahead forecast in April minus the 2-quarter-ahead forecast in March" | Bauer and Swanson (2023), footnote 8 and the text around it |
| Commercial forecasters revise inflation forecasts by about 0.15 per point of the target ("only by about half this amount") | Romer and Romer, NBER Working Paper 5692 (July 1996), Table 8 and text, p. 30; Blue Chip sample 1984:3-1991:12 (p. 21). The model analogue (mean over t+1..t+4) is 0.00068; 0.00047 for t+4 alone |
| Current-quarter unemployment, target factor: -0.21 (0.08) 1990-2007, -0.01 (0.08) 1994-2007 (basis point per basis point) | Campbell et al. (2012), Table 3; "Our estimates indicate that the opposite is more typical" |

## 3. Model numbers (all from `calib_final_output.txt`; rho = 0.8, beta = 0.99, kappa = 0.1, sigma = 1)

Units: per unit of nu in an unconstrained quarter. The quarterly rate rises by c, pi is a quarterly rate, and x is the gap level.

| Text number | Value | Row in output |
|---|---|---|
| q_M = 0.32 (s = 0.2, a = 1); q_M = 0.18 (s = 1/3, a = 1); 0.265 on the Gaussian branch only at s = 1/3 | 0.3203; 0.1826; q* = 0.3238 | "s=0.20: q*=..." and "s=1/3: ..." lines, a = 1 block |
| Ratio at q = 0: 0.70 (s = 0.2); 0.56 to 0.88 (a = 1); 0.64 to 0.92 (a = 5) | 0.7016; 0.5616-0.8763; 0.6394-0.9182 | q = 0 rows |
| Annualized inflation per annualized rate point: -0.07 (against -0.1 without information) | -kappa*sigma*ratio = -0.0702 | derived from the ratio |
| Horizon profile s = 0.2, q = 0.0202: dpi_t -0.047, dx_t -0.675, dE x_t -0.475, dE pi_{t+1} +0.0006, dE pi_{t+4} +0.0003, dE x_{t+1} +0.0013, dE x_{t+4} +0.0007, growth +0.476 | -0.04685, -0.6746, -0.4746, 0.000620, 0.000318, 0.001290, 0.000661, 0.4759 | a = 1, s = 0.20, q = 0.0202 |
| "About twenty times larger" at q = 0.265; ratio 0.55 | 0.011906/0.000620 = 19.2; 0.024764/0.001290 = 19.2; 0.5496 | a = 1, s = 0.20, q = 0.2647 |
| Table rows | as printed | TABLE block |
| Analogue of the Romer-Romer number: 0.0007 (central), 0.011 (s = 0.2, q = 0.265), 0.018 (s = 1/3, q = 0.265, Gaussian branch) | 0.00068, 0.01116, 0.01832 | TABLE block, column RR |
| phi (information share of Nakamura and Steinsson, real-rate version): 0.30 central; 0.12-0.44 for q <= 0.02 | 0.296; 0.123-0.438 | TABLE block, column phiNS(real) |
| 1- to 3-quarter average growth revision (t+1..t+3) at central values: 0.16 | (dE x_{t+3} - dE x_t)/3 = 0.1585 | a = 1, s = 0.20, q = 0.0202, avg_t+1..t+3 |
| t..t+2 version: s rho^2 chi/3 (0.00034 at central values; not in text) | 0.000344 | avg_t..t+2 |

## 4. Choices

The share s is a variance share, so we use the variance shares computed from the public update of the Jarocinski-Karadi series (0.07 and 0.21) and keep their "one third" as the upper end. The statement of the working paper that information shocks explain 33 percent of high-frequency variation is quoted as stated; we could not reconcile it with these variance shares. The central value of q is the entry rate, with 0.265 as the upper bound. The journal versions of Romer and Romer (2000) and Jarocinski and Karadi (2020) were not used; working paper numbers are cited as such.
