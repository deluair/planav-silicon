<p align="center">
  <img src="assets/header.jpg" alt="planav-silicon — ACA Plan Actuarial Value, Stop-Loss Reinsurance & CARA Risk in Raw ARM64 NEON" width="100%">
</p>

# `planav-silicon`

**ACA Health Plan Actuarial Value, Out-of-Pocket Tail Risk, Stop-Loss Reinsurance Valuation & CARA Certainty-Equivalent Risk Premium + Rao–Wu Stratified-Cluster Survey Bootstrap in Raw Apple Silicon ARM64 NEON Machine Code.**

`dist/planav_arm64` is a standalone, ad-hoc signed macOS ARM64 Mach-O executable (**16,633 bytes / 16.24 KiB**, **2,356 instructions**, **264 genuine 128-bit FP64 NEON `.2d` opcodes**) emitted directly from pure Python (`silicon/build_planav.py`) with **zero C compiler, zero assembler, zero linker, and zero `libc`/`libm` imports**. All file I/O, TOCTOU-safe post-open `fstat64` aliasing guards before `ftruncate(0)`, anonymous virtual memory allocation, decimal stdout printing, and process exit invoke XNU directly via `svc #0x80`.

<p align="center">
  <img src="assets/planav_benchmark.png" alt="CMS PY2026 vs MEPS 2024 Actuarial Value across 6,772 complete-field plans in 30 states, Person OOP & CARA risk premiums with B=10,000 Rao-Wu VARSTR/VARPSU CIs, and 7-rep interleaved compute latency on Apple M5 Max" width="100%">
</p>

---

## Primary-Source Federal Datasets & Pinned Provenance

Zero synthetic or mock data. Every empirical figure traces to two pinned federal public-use microdata releases verified read-only (exact 5-file fail-closed set) via `scripts/fetch_data.py --verify` and `data/manifest.json`:

1. **AHRQ Medical Expenditure Panel Survey (MEPS) 2024 Full-Year Consolidated Public Use File (`HC-256`)**
   - Source: `https://meps.ahrq.gov/mepsweb/data_files/pufs/h256/h256dta.zip`
   - Sample: **19,140** raw persons → **18,683** persons with positive survey weight (`PERWT24F > 0`) across **105** variance strata (`VARSTR`) and **264** primary sampling units (`VARPSU`, `2–5` PSUs per stratum, zero singleton strata), representing **339.80 million** civilian non-institutionalized U.S. residents, with survey-weighted mean annual total medical expenditure (`TOTEXP24`) of **$8,346.52**, **18,085** persons with positive family income (`FAMINC24 > 0`), and **18.7%** weighted (**26.5%** unweighted) age 65+.
   - Variables preserved in `data/meps_hc256_2024.csv`: `DUPERSID`, `TOTEXP24`, `TOTSLF24`, `PERWT24F`, `FAMINC24`, `POVLEV24`, `INSCOV24`, `AGELAST`, `VARSTR`, `VARPSU`.
2. **CMS Health Insurance Exchange Plan Attributes PUF (`PY2026`)**
   - Source: `https://download.cms.gov/marketplace-puf/2026/plan-attributes-puf.zip`
   - Universe: **6,772 complete-field** Individual On-Exchange medical plans across **30 states** (**1,556 of 8,328** eligible non-catastrophic plans excluded for missing required in-network Tier-1 deductible, coinsurance, MOOP, or CMS AV Calculator fields):
     - **3,202** Standard On-Exchange plans: Bronze (`140`), Expanded Bronze (`941`), Silver (`1,190`), Gold (`907`), Platinum (`24`, of which **22 of 24** have `$0` deductible and `0%` coinsurance).
     - **3,570** Cost-Sharing Reduction (CSR) Silver plans: CSR-73 (`1,190`), CSR-87 (`1,190`), CSR-94 (`1,190`).
   - Representative 8-tier bootstrap suite (`data/cms_py2026_benchmark_plans.csv`): deterministic plan in each of the 8 tiers minimizing standardized $L_1$ distance to tier medians $(D, c, M, \text{CMS AV})$ with `PlanId` tie-breaking.

### Pinned SHA-256 Receipts (`data/manifest.json`)

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `data/raw/h256dta.zip` | `5,793,875` | `81a14caebc57fe3eb71b0e47bea7c113091d756e09c4c1b95c74e309da78aca5` |
| `data/raw/plan-attributes-puf.zip` | `1,001,032` | `954e697885efcb709aed0be1de14075afe11704bf3447372960d08c879950af2` |
| `data/meps_hc256_2024.csv` (LF) | `1,530,069` | `a4e0f2356f03722bb9986bdc4be941c4a9cfe6870700f96d4e6b2c9e0109be9e` |
| `data/cms_py2026_plans.csv` (LF) | `722,922` | `fca3c7ed0be48aa258b0bae8eefb7fca2a14aecf5d5f3ca95b4168e3d5849e75` |
| `data/cms_py2026_benchmark_plans.csv` (LF) | `972` | `081837db2b7aee91582d06f13e951e4140e4a4c72b8e08e8b4d139ae90c7d617` |

### Methodological References
1. Rao, J. N. K., & Wu, C. F. J. (1988). *Resampling Inference with Complex Survey Data*. Journal of the American Statistical Association, 83(401), 231–241.
2. Handel, B. R. (2013). *Adverse Selection and Inertia in Health Insurance Markets: When Nudging Hurts*. American Economic Review, 103(7), 2643–2682.
3. Cohen, A., & Einav, L. (2007). *Estimating Risk Preferences from Deductible Choice*. American Economic Review, 97(3), 745–788.
4. Einav, L., Finkelstein, A., & Cullen, M. R. (2010). *Estimating Welfare in Insurance Markets Using Variation in Prices*. Quarterly Journal of Economics, 125(3), 877–921.
5. Rockafellar, R. T., & Uryasev, S. (2000). *Optimization of Conditional Value-at-Risk*. Journal of Risk, 2(3), 21–41.
6. CMS CCIIO (2025/2026). *Draft/Final 2026 Actuarial Value Calculator Methodology*. Centers for Medicare & Medicaid Services.

---

## Health-Economics & Silicon Architecture

All five analytical stages execute inside the single `16.24 KiB` `dist/planav_arm64` binary:

1. **Branchless 128-Bit NEON Plan Re-Adjudication (`N` persons $\times$ `P` plans):**
   $$\text{OOP}_{i,p} = \min\!\Big(M_p,\; \min(x_i, D_p) + c_p \max(x_i - D_p, 0)\Big), \qquad \text{PAY}_{i,p} = x_i - \text{OOP}_{i,p}$$
   Evaluated two persons per iteration using strictly branchless NaN-propagating `fmin.2d`, `fsub.2d`, `fmax.2d`, and single-rounding `fmla.2d` — zero `fmaxnm`/`fminnm`, zero branches inside the hot loop.
2. **Actuarial Value, Tail Quantiles (`P90`/`P95`/`P99`), Rockafellar–Uryasev `ES_95` & Catastrophic Exposure:**
   - $\text{AV}_p = \frac{\sum_i w_i \text{PAY}_{i,p}}{\sum_i w_i x_i}$ and $\mathbb{E}_w[\text{OOP}_p] = \frac{\sum_i w_i \text{OOP}_{i,p}}{\sum_i w_i}$.
   - Sorting $(x, w, \text{inc}, \text{cluster\_id})$ once by ascending $x$ makes the weighted quantile indices $(i_{90}, i_{95}, i_{99})$ **invariant across all $P$ plans**. All four engines accumulate $W_{\text{tot}}$ in identical sequential order matching `cum_w[N-1]` so boundary ties agree bit-for-bit, yielding exact Rockafellar–Uryasev weighted Expected Shortfall:
     $$\text{ES}_{95,p} = \frac{(W(i_{95}) - 0.95 W_{\text{tot}})\,\text{OOP}_{i_{95},p} + \sum_{i > i_{95}} w_i\,\text{OOP}_{i,p}}{0.05\, W_{\text{tot}}}$$
   - **Catastrophic exposure** compares **individual** person spending ($\text{OOP}_{i,p}$) against **`FAMINC24` family income** ($\text{OOP}_{i,p} > 0.10 \cdot \text{FAMINC}_i$ among persons with $\text{FAMINC}_i > 0$), fused into Pass 1 via branchless `fcmgt.2d` + `and.16b` + `fadd.2d`.
3. **Fused Multi-Layer Stop-Loss Reinsurance Valuation (`limit xs attachment`):**
   $$L_{i,p}(a_s, u_s) = \min\!\big(\max(\text{PAY}_{i,p} - a_s, 0),\; u_s\big), \qquad \mathbb{E}_w[L_p(a_s, u_s)] = \frac{\sum_i w_i L_{i,p}(a_s, u_s)}{W_{\text{tot}}}$$
   Four standard reinsurance corridors (`$200k xs $50k`, `$400k xs $100k`, `$750k xs $250k`, and the historic ACA transitional corridor `$205k xs $45k`) stay resident in NEON registers `v8..v19` and execute in Pass 1 with zero extra memory loads.
4. **CARA Certainty-Equivalent Risk Premium via Custom Branch-Free NEON `.2d` `exp` & `log` + Small-$\gamma$ Cumulant Guard:**
   $$\pi_p(\gamma) = m_p + \frac{1}{\gamma}\ln\!\left(\frac{\sum_i w_i \exp\!\big(\gamma(\text{OOP}_{i,p} - m_p)\big)}{W_{\text{tot}}}\right) - \mathbb{E}_w[\text{OOP}_p], \qquad m_p = \max_i \text{OOP}_{i,p}$$
   Evaluated across $\gamma \in \{1.0\times 10^{-4},\; 2.5\times 10^{-4},\; 5.0\times 10^{-4},\; 1.0\times 10^{-3}\}\;\text{USD}^{-1}$ with all 18 Cody–Waite + degree-12 Horner `exp_2d` constants hoisted into `v12..v14, v17..v31` and a branch-free `ln_2d` subroutine (relative error $\le 3.8\times 10^{-16}$). Whenever $\gamma_g (\max_i \text{OOP}_{i,p} - \min_i \text{OOP}_{i,p}) < 10^{-3}$, all engines switch automatically to the exact 4th-order centered cumulant expansion $\frac{1}{2}\gamma \mu_2 + \frac{1}{6}\gamma^2 \mu_3 + \frac{1}{24}\gamma^3 (\mu_4 - 3\mu_2^2)$, eliminating catastrophic cancellation down to arbitrarily small $\gamma > 0$ (e.g., $\gamma = 10^{-20}$).
5. **Rao–Wu Stratified-Cluster Survey-Design Bootstrap (`VARSTR`/`VARPSU`, `B = 10,000`, `SplitMix64`):**
   Aggregates weighted plan totals by PSU cluster ($C = 264$ PSUs across $H = 105$ MEPS strata) and draws $B = 10{,}000$ Rao–Wu (1988) rescaling replicates (`seed = 20261224`): within each stratum $h$ of $m_h$ PSUs, resamples $m_h - 1$ PSUs with replacement and rescales cluster weights by $m_h / (m_h - 1)$ (or $1.0$ for singleton strata). Executed in tiles of 4 replicates $\times$ 6 channels (`PAY`, `OOP`, $E_0 \dots E_3$) saturating 24 NEON `.2d` accumulators (`v8..v31`) with branchless `csel`+`fmax` heapsort for exact 95% confidence bands (`2.5%`, `97.5%`). Zero-weight or zero-expenditure replicates fail closed with exit code `7`.

---

## Empirical Findings — MEPS 2024 (`N = 18,683` Persons) $\times$ CMS PY2026 (`6,772` Complete-Field Plans)

### 1. 6,772 Complete-Field PY2026 Plans (30 States) vs. CMS Official AV Calculator

All **6,772** complete-field Individual On-Exchange plans (**1,556 of 8,328** eligible non-catastrophic plans excluded for missing fields) re-adjudicated across the weighted 2024 U.S. civilian population (`339.80M` persons, mean annual spending `$8,346.52`), sourced from `data/benchmark_results.json`:

| ACA Tier | PY2026 Plans | CMS Metal Target (Observed PY2026 Range) | CMS Official AV (Mean) | MEPS 2024 Stylized AV (Mean) | Mean $D$ / $c$ / $M$ | Mean Person OOP | Catastrophic ($>10\%$ FamInc) | Stop-Loss `$200k xs $50k` | CARA Risk Prem ($\gamma=5\times 10^{-4}$) |
| :--- | ---: | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **Bronze** | `140` | 60% (`58.5%–61.9%`) | `59.01%` | `57.20%` | `$9,254` / `18%` / `$10,487` | `$3,572` | `17.5%` | `$1,269` | `$3,811` |
| **Expanded Bronze** | `941` | 60%–65% (`58.7%–67.2%`) | `63.64%` | `59.26%` | `$7,191` / `41%` / `$9,829` | `$3,400` | `16.6%` | `$1,285` | `$3,350` |
| **Silver** | `1,190` | 70% (`66.5%–76.9%`) | `70.35%` | `62.81%` | `$5,170` / `40%` / `$9,174` | `$3,104` | `15.2%` | `$1,300` | `$2,878` |
| **Silver CSR-73** | `1,190` | 73% (`71.6%–79.1%`) | `73.33%` | `67.79%` | `$3,419` / `39%` / `$7,591` | `$2,689` | `13.1%` | `$1,337` | `$1,996` |
| **Silver CSR-87** | `1,190` | 87% (`85.6%–89.9%`) | `87.24%` | `83.89%` | `$763` / `30%` / `$3,127` | `$1,345` | `5.7%` | `$1,452` | `$354` |
| **Silver CSR-94** | `1,190` | 94% (`93.2%–95.7%`) | `94.23%` | `91.72%` | `$66` / `24%` / `$1,729` | `$691` | `2.5%` | `$1,491` | `$128` |
| **Gold** | `907` | 80% (`75.9%–84.9%`) | `78.67%` | `73.16%` | `$1,857` / `26%` / `$8,271` | `$2,240` | `10.8%` | `$1,323` | `$2,079` |
| **Platinum** | `24` | 90% (`88.0%–91.9%`) | `88.19%` | `98.90%`\* | `$61` / `3%` / `$5,023` | `$92`\* | `0.4%`\* | `$1,535` | `$30`\* |

\* *Copay & population-mix wedge:* In Bronze/Silver/Gold tiers, stylized 3-parameter $(D, c, M)$ re-adjudication sits 2–8 pp below CMS's official AV Calculator both because real ACA plans exempt preventive care and offer pre-deductible fixed copays, and because the full MEPS civilian sample includes Medicare-eligible seniors (**18.7% weighted** age 65+) rather than the non-elderly ACA Exchange continuance table. Conversely, **22 of 24** PY2026 Platinum plans set $D = \$0$ and $c = 0\%$ and collect cost-sharing via per-visit copays, pushing stylized $(D, c, M)$ AV to `98.9%` vs CMS `88.2%`.

### 2. Representative PY2026 Plans with Design-Based `B = 10,000` Rao–Wu (`VARSTR`/`VARPSU`) 95% CIs

| Tier (Real CMS `PlanId`) | Schedule $(D / c / M)$ | MEPS AV `[95% CI]` | Mean OOP `[95% CI]` (RW SE / Taylor SE) | `P90` / `ES_95` | Catastrophic | Stop-Loss (`$200k xs $50k` / `$400k xs $100k` / `$750k xs $250k` / `$205k xs $45k ACA`) | CARA $\gamma=5\times 10^{-4}$ `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bronze** (`11269WY0070026-01`) | `$10.6k / 0% / $10.6k` | `56.53%` `[54.57, 58.32]` | `$3,628` `[3,529, 3,728]` (`$50.96` / `$50.95`) | `$10.6k` / `$10.6k` | `17.7%` | `$1,267` / `$699` / `$202` / `$1,393` | `$3,938` `[3,893, 3,981]` |
| **Exp. Bronze** (`11269WY0170020-01`) | `$7.5k / 50% / $10.0k` | `58.39%` `[56.50, 60.10]` | `$3,473` `[3,379, 3,568]` (`$48.50` / `$48.48`) | `$10.0k` / `$10.0k` | `17.0%` | `$1,280` / `$704` / `$203` / `$1,409` | `$3,475` `[3,434, 3,514]` |
| **Silver** (`29276OH0970008-01`) | `$6.0k / 40% / $8.9k` | `61.67%` `[59.92, 63.25]` | `$3,200` `[3,114, 3,285]` (`$43.92` / `$43.89`) | `$8.9k` / `$8.9k` | `15.6%` | `$1,305` / `$713` / `$205` / `$1,438` | `$2,753` `[2,717, 2,786]` |
| **Silver CSR-73** (`11269WY0170018-04`) | `$3.0k / 40% / $7.4k` | `68.13%` `[66.68, 69.43]` | `$2,660` `[2,591, 2,728]` (`$35.39` / `$35.39`) | `$7.4k` / `$7.4k` | `12.9%` | `$1,341` / `$725` / `$207` / `$1,479` | `$1,868` `[1,843, 1,893]` |
| **Silver CSR-87** (`11269WY0170018-05`) | `$0.7k / 30% / $3.3k` | `83.43%` `[82.66, 84.12]` | `$1,383` `[1,350, 1,416]` (`$16.78` / `$16.79`) | `$3.3k` / `$3.3k` | `6.0%` | `$1,447` / `$762` / `$213` / `$1,604` | `$387` `[381, 392]` |
| **Silver CSR-94** (`64353OH0010002-06`) | `$0 / 25% / $2.0k` | `90.67%` `[90.24, 91.06]` | `$779` `[758, 800]` (`$10.63` / `$10.63`) | `$2.0k` / `$2.0k` | `3.0%` | `$1,483` / `$774` / `$215` / `$1,647` | `$165` `[163, 167]` |
| **Gold** (`11269WY0170017-01`) | `$2.0k / 25% / $8.2k` | `72.64%` `[71.46, 73.71]` | `$2,283` `[2,224, 2,342]` (`$30.35` / `$30.35`) | `$6.5k` / `$8.2k` | `11.0%` | `$1,322` / `$718` / `$206` / `$1,457` | `$1,980` `[1,944, 2,014]` |
| **Platinum\*** (`16842FL0120096-01`) | `$0 / 0% / $5.2k` | `100.00%` `[100.00, 100.00]` | `$0` `[0, 0]` (`$0.00` / `$0.00`) | `$0` / `$0` | `0.0%` | `$1,542` / `$794` / `$218` / `$1,716` | `$0` `[0, 0]` |

\* *Note on representative Platinum (`16842FL0120096-01`):* Because 22 of 24 PY2026 Platinum plans use `$0` deductible and `0%` coinsurance (relying on per-visit copays), the deterministic median Platinum plan is degenerate under the 3-parameter $(D, c, M)$ schedule (`AV = 100%`, `OOP = $0`, degenerate CI `[100.0, 100.0]` / `[0, 0]`). Accounting for MEPS stratification and PSU clustering widens Mean OOP SEs by **1.52–1.66×** relative to naive iid-person resampling and matches exact Taylor-linearized SEs within `$0.03` across all tiers.

**Key Health-Economics Insight (Sequential Silver → CSR-87 Decomposition):** Comparing the representative Standard Silver plan (`29276OH0970008-01`, OH: `$6,000 / 40% / $8,900`) against CSR-87 (`11269WY0170018-05`, WY: `$700 / 30% / $3,300`) changes deductible, coinsurance, MOOP, issuer, and state simultaneously. Holding `MOOP = $8,900` fixed in a sequential decomposition (note: split is order-dependent), lowering deductible and coinsurance alone (`$6,000/40% → $700/30%`) accounts for **64.8%** of the Mean OOP reduction (`$3,200 → $2,023`, vs `$1,383` final) and **61.3%** of the catastrophic-exposure drop (`15.6% → 9.7%`, vs `6.0%` final), but only **9.2%** of the CARA risk-premium drop (`$2,753 → $2,534`). Cutting the MOOP ceiling (`$8,900 → $3,300`) drives the remaining **90.8%** of the CARA risk-premium collapse (`$2,534 → $387`), showing that front-end deductible/coinsurance relief dominates first-moment OOP savings while MOOP ceilings dominate higher-moment tail-risk welfare. Simultaneously, insurer specific stop-loss exposure (`$200k xs $50k`) rises from `$1,267` (Bronze) to `$1,483` (CSR-94) as richer cost sharing pushes high-cost enrollees across attachment points earlier.

---

## Interleaved Compute-Only Benchmarks on Apple M5 Max

Equal-rep alternating interleaved timing (`reps = 7` steady-state rounds alternating `[ARM64, NEON-C, Scalar-C]` and `[NEON-C, ARM64, Scalar-C]` plus `Python` after full warmup of **both** Workload A and Workload B per engine, eliminating post-idle DVFS ramp-up bias; C baselines compiled with `Apple clang 21.0.0 -O3 -mcpu=native -Wall -Wextra -Werror` strict IEEE-754 with zero `-ffast-math` on macOS 27.3.1, `arm64`). All three native engines share the **identical** algorithm (including the fused 4-replicate × 6-channel PSU-aggregated Rao–Wu bootstrap loop in Scalar-C) and measure compute-only via `CNTVCT_EL0` after `mmap`/validation/allocation; Python times the full `run_python_oracle()` call including NumPy workspace allocations. Sourced directly from `data/benchmark_results.json`:

| Workload | Raw ARM64 NEON (`16.2 KiB`, `0 libc`) | NEON-Intrinsics C (`<arm_neon.h>`, `-O3 -mcpu=native`) | Scalar C (`-O3 -fno-tree-vectorize`, matched fused loop) | Python NumPy/SciPy Oracle | ARM64 vs NEON-C | ARM64 vs Scalar-C | ARM64 vs Python |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **6,772 Complete-Field Plans Sweep** (`126.5M` person-plan evals, `B=0`) | **`498.16 ms`** (`254.0 M/s`) | `500.57 ms` (`252.8 M/s`) | `1,226.70 ms` (`103.1 M/s`) | `4,010.53 ms` (`31.6 M/s`) | **`1.005×` (tie)** | **`2.46×`** | **`8.05×`** |
| **Rao–Wu Survey Bootstrap** (`8` tiers $\times$ `264` PSUs $\times$ `B=10,000`) | `19.46 ms` (`513.9k /s`) | **`18.76 ms`** (`533.0k /s`) | `25.58 ms` (`391.0k /s`) | `41.44 ms` (`241.3k /s`) | **`0.964×` (tie)** | **`1.31×`** | **`2.13×`** |

Leading with the fair apples-to-apples **NEON-C** comparison: raw emitted ARM64 machine code ties `clang -O3 -mcpu=native` hand-written `<arm_neon.h>` within measurement noise on both workloads (`1.005×` on the 6,772-plan sweep, `0.964×` on `B = 10,000` Rao–Wu bootstrap) while cutting binary size in half (`16,633 B` vs `34,400 B`) with zero `libc`/`libm` imports. Against the algorithm-matched Scalar-C baseline (`-fno-tree-vectorize`), pure 128-bit NEON `.2d` vectorization delivers **`2.46×`** on the 6,772-plan sweep and **`1.31×`** on the PSU-aggregated bootstrap.

---

## Parity Verification (Independent SciPy `logsumexp` & Matched C Baselines)

Measured across all 15 point metrics (`AV`, `MeanOOP`, `P90`, `P95`, `P99`, `ES_95`, `Catastrophic`, 4 stop-loss layers, 4 CARA $\gamma$) and all 18 Rao–Wu bootstrap summary statistics (`SE`, `CI_lo`, `CI_hi` for `AV`, `MeanOOP`, and 4 CARA $\gamma$), from `data/benchmark_results.json`:

| Verification Suite | ARM64 vs NEON-C (`max_rel` / Class) | ARM64 vs Python/SciPy (`max_rel` / Class) | ARM64 vs Scalar-C (`max_rel` / Class) |
| :--- | :---: | :---: | :---: |
| **8-Tier Point Estimates** (`120` outputs) | `8.18e-16` (**Class A**) | `3.91e-13` (**Class A**) | `3.32e-12` (**Class B**) |
| **8-Tier `B = 10,000` Rao–Wu SE & 95% CIs** (`144` outputs) | **`0.00e+00`** (**Class A**, bit-exact) | `1.08e-13` (**Class A**) | `3.02e-13` (**Class A**) |
| **6,772-Plan Sweep** (`101,580` outputs) | `1.05e-15` (**Class A**) | `2.88e-11` (**Class B**) | `1.25e-11` (**Class B**) |

*Why CARA at $\gamma = 10^{-4}$ sits at `3.9e-13`–`2.9e-11` against `libm`/SciPy while matching NEON-C to `0.00`–`1.05e-15`:* Because $\pi_p(\gamma) = m_p + \gamma^{-1} \ln(S/W_{\text{tot}}) - \mathbb{E}[\text{OOP}]$ divides by $\gamma = 10^{-4}$, a $10^{-16}$–$10^{-15}$ IEEE-754 FMA reduction-order difference in $\ln(S/W_{\text{tot}})$ is amplified by $1/\gamma = 10^4$ to $\sim 10^{-12}$–$10^{-11}$, while all non-CARA outputs (`AV`, `MeanOOP`, `P90`/`P95`/`P99`, `ES_95`, `Catastrophic`, and all 4 stop-loss layers) agree to `< 1e-13`.

---

## Verified Raw ARM64+NEON Machine Code (`otool -tvj dist/planav_arm64`)

Selected live disassembly from `dist/planav_arm64` (`16,633 B` total, `9,424 B` `__text`, `768 B` `__const`, `2,356` instructions, `264` NEON `.2d` instructions, `0` `eor.16b`, `60` `movi.2d #0`, SHA-256 `475bdc066fbecb1b...`):

| Address | Machine Word | Disassembly | Role |
| :--- | :--- | :--- | :--- |
| `0x100001010` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (zero `libc`) |
| `0x100001840` | `d53be049` | `mrs x9, CNTVCT_EL0` | Hardware compute-only virtual timer (`24 MHz`) |
| `0x100001c6c` | `4efcf401` | `fmin.2d v1, v0, v28` | Branchless $\min(x, D_p)$ (NaN-propagating) |
| `0x100001c70` | `4efcd402` | `fsub.2d v2, v0, v28` | Excess spending $x - D_p$ |
| `0x100001c74` | `4e7ff442` | `fmax.2d v2, v2, v31` | Branchless $\max(x - D_p, 0)$ |
| `0x100001c78` | `4e7dcc41` | `fmla.2d v1, v2, v29` | Fused $\min(x, D_p) + c_p \max(x - D_p, 0)$ |
| `0x100001c7c` | `4efef421` | `fmin.2d v1, v1, v30` | Branchless MOOP cap $\text{OOP} = \min(M_p, \dots)$ |
| `0x100001c80` | `4ee1d402` | `fsub.2d v2, v0, v1` | Insurer paid $\text{PAY} = x - \text{OOP}$ |
| `0x100001c94` | `6ee4e426` | `fcmgt.2d v6, v1, v4` | Branchless catastrophic mask ($\text{OOP} > 0.10\,\text{FAMINC}$) |
| `0x100001ca0` | `4ee8d446` | `fsub.2d v6, v2, v8` | Fused stop-loss layer 0: $\text{PAY} - a_0$ |
| `0x10000322c` | `6ee18403` | `sub.2d v3, v0, v1` | Branch-free NEON `ln_2d` mantissa centering |
| `0x100003230` | `4f4c0464` | `sshr.2d v4, v3, #0x34` | Extract signed IEEE-754 exponent $k$ (`.2d`) |
| `0x1000032a4` | `4e61d884` | `scvtf.2d v4, v4` | Convert 2× int64 exponent $k \to$ FP64 |

### Technical & Safety Guarantees
- **Zero `libc`/`libm`:** `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` appears solely to satisfy macOS `dyld`'s main-executable loader contract; `nm -u dist/planav_arm64` returns `no symbols` (`rc = 0`).
- **Live `CNTFRQ_EL0` Accounting:** `dist/planav_arm64` declares `LC_BUILD_VERSION` macOS 14.0 (`CNTFRQ_EL0 = 24,000,000 Hz`, `41.67 ns` tick resolution), whereas Apple clang 21 binaries targeting macOS 27 receive XNU's scaled `1,000,000,000 Hz` counter. Every binary records its own live `CNTFRQ_EL0` in the output header and converts ticks to nanoseconds using overflow-safe integer arithmetic `(ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq`.
- **TOCTOU-Safe Output Writing & Deterministic Exit Codes (`1`–`7`):** All three binaries (`dist/planav_arm64`, `build/planav_c_simd`, `build/planav_c`) open the output destination **without** `O_TRUNC` (`O_WRONLY | O_CREAT`), call `fstat64(out_fd)` to verify `(ost.st_dev, ost.st_ino) != (in_dev, in_ino)`, and call `ftruncate(out_fd, 0)` only after confirming non-alias. Exit codes: `1` bad `argc`, `2` input open/fstat/mmap/short-file error, `3` corrupt protocol v2 header/bounds/overflow/size mismatch, `4` output open/fstat error OR input/output aliasing (same path, symlink, or hard link), `5` `ftruncate` or write error, `6` workspace exceeds `256 MiB` cap or `mmap`/`malloc` failure, `7` non-finite (`NaN`/`±Inf` via IEEE-754 `0x7FF` exponent mask), domain violation (`x < 0`, `w <= 0`, `c ∉ [0,1]`, `M < D`, `γ <= 0`, `γ M > 600`, `Σ w x <= 0`), invalid survey design (`cluster_id >= C`, `stratum_size == 0`, `Σ m_h != C`), or zero-weight/zero-expenditure bootstrap replicate.

---

## Scope, Limitations & Where We Lose

1. **Annual Aggregate Spending, Copays & Population Mix:** MEPS `TOTEXP24` aggregates annual medical expenditure per person across the entire U.S. civilian non-institutionalized population (**18.7% weighted** age 65+), whereas real ACA Exchange plans apply service-specific cost sharing (preventive care at `$0`, pre-deductible copays, separate drug deductibles) to a predominantly non-elderly individual-market risk pool. Stylized $(D, c, M)$ schedules therefore sit 2–8 pp below CMS AV on Bronze/Silver/Gold while pushing copay-only Platinum plans (`22 of 24` with `$0` deductible and `0%` coinsurance) to `98.9%` vs CMS `88.2%`.
2. **Person Spending vs. Family Income in Catastrophic Exposure:** Catastrophic OOP exposure compares **individual** person spending (`TOTEXP24` → `OOP_i`) against family income (`FAMINC24`), not combined family out-of-pocket spending against family income. Multi-person households with simultaneous medical events can experience higher combined family OOP burdens than person-level rates indicate.
3. **Static Re-Adjudication (No Moral Hazard or Plan Selection):** Holding `TOTEXP24` fixed across plans abstracts from utilization responses to cost sharing and adverse/advantageous sorting across metal tiers (Einav, Finkelstein & Cullen 2010). Stop-loss expectations likewise reflect population-wide MEPS risk rather than selected individual-market enrollees.
4. **Spending-vs-Plan Nominal Vintage Gap (2024 MEPS vs. PY2026 CMS):** We evaluate unadjusted 2024 MEPS expenditures directly against PY2026 CMS nominal deductibles and MOOP caps (`$10,600` individual cap) so every figure reproduces from pinned primary files without assumed inflation factors. Positive medical spending growth between 2024 and 2026 would raise stylized AVs and stop-loss attachment probabilities relative to unadjusted 2024 spending.
5. **Portability & Native Performance Trade-Offs:**
   - Across 7 alternating interleaved rounds on Apple M5 Max, `dist/planav_arm64` effectively ties hand-written `<arm_neon.h>` NEON-C (`1.005×` on the 6,772-plan sweep, `0.964×` on `B = 10,000` Rao–Wu bootstrap).
   - `dist/planav_arm64` is macOS Apple Silicon (`arm64`) only; Linux/x86_64 users should compile the matched portable C baseline (`baselines/c/planav_c.c`), which includes an `#if defined(__aarch64__)` timer guard with `CLOCK_MONOTONIC` fallback.

---

## Reproducibility & Local Verification (`$0` CI)

```bash
# Run all 6 mandatory local verification gates (exact 5-file manifest SHA-256, Mach-O build/hygiene,
# matched C baselines, 35 pytest safety/regression/Class-A parity tests, receipt/SHA-256/lint/LF checks):
bash scripts/verify.sh

# Re-run 7-rep alternating interleaved benchmarks & regenerate chart from live runs:
.venv/bin/python scripts/benchmark_and_plot.py
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (planav-silicon):** **No for general production (`1.005×`, statistical tie vs matched NEON-C / LLVM on Apple M5 Max) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Exact tie (`1.005×` on 6,772 plans; `0.964×` on `B = 10k` bootstrap) against matched strict-IEEE-754 NEON-C; Rust/C + NEON captures 100% of the `2.46×` vs scalar C and `8.05×` vs Python speedup. Virtually all of the speedup over scalar C (`2.46×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,633 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`6,772 ACA Plans Sweep (126.5M person-plan evals)`) | **`498.16 ms`** (`1.00×`) | `500.57 ms` (**`1.005×`**) | `1,226.70 ms` (`2.46×`) | 4,010.53 ms (`8.05×` vs Python NumPy/SciPy) |
| **Binary Footprint & Imports** | **`16,633 B`**, `370` NEON/Q ops, **`0` libc/libm imports** | `34,400 B` (`clang`/LLVM; same backend as `rustc`) | `34,248 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Field | Live Single-Machine Apple M5 Max Value |
| :--- | :--- |
| **`arm64_ms`** | `498.16 ms` (`6,772`-plan sweep, 7-rep alternating median; `19.46 ms` on `B = 10,000` Rao–Wu bootstrap) |
| **`fair_c_ms`** | `500.57 ms` (`clang -O3 -mcpu=native` NEON-C, 7-rep alternating median; `18.76 ms` on `B = 10,000` bootstrap) |
| **`live_ratio`** | **`1.005×`** (`500.573 / 498.157`; `0.964×` on `B = 10,000` bootstrap) |
| **`prior_ratio`** | `1.005×` (`720.31 / 716.64 ms` on Apple M5, 5-rep; `0.976×` on `B = 10,000` bootstrap) |
| **`handicap_fixed`** | Symmetric: ARM64 replaced 60 `eor.16b` non-zeroing stalls with `movi.2d #0`, inlined branchless `_heapsort_f64` sift, and converted `_heapsort_xwic`/`_es95_loop`/`_rw_stratum_loop`/`_agg_op_loop` to 1-branch loops; NEON-C extracted `restrict`-qualified zero-spill kernel helpers (`pass1_plan_neon`, `cara_exp_*`, `boot_dot24_neon`, `boot_dot12_neon`) and matched hole-shifting heapsort; harness replaced post-sleep fixed order with 7-rep alternating steady-state interleaving |
| **`c_ffast_math_check`** | **PASS** — zero `-ffast-math`/`-Ofast`/unsafe-math flags (`clang -O3 -mcpu=native -Wall -Wextra -Werror`, strict IEEE-754 FP64; `max_rel = 1.05e-15` sweep / `0.00e+00` bootstrap CIs vs ARM64) |
| **`verdict`** | **Statistical tie (`1.005×`)** — matched NEON-C / Rust (`std::arch::aarch64`) is the pragmatic production choice; raw ARM64+NEON's value is the `16,633 B` zero-libc Mach-O binary |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## License

MIT License — Copyright (c) 2026 Md Deluair Hossen.
