<p align="center">
  <img src="assets/header.jpg" alt="planav-silicon — ACA Plan Actuarial Value, Stop-Loss Reinsurance & CARA Risk in Raw ARM64 NEON" width="100%">
</p>

# `planav-silicon`

**ACA Health Plan Actuarial Value, Out-of-Pocket Tail Risk, Stop-Loss Reinsurance Valuation & CARA Certainty-Equivalent Risk Premium + Survey-Weighted Bootstrap in Raw Apple Silicon ARM64 NEON Machine Code.**

`dist/planav_arm64` is a standalone, ad-hoc signed macOS ARM64 Mach-O executable (**16,633 bytes / 16.24 KiB**, **1,812 instructions**, **181 genuine 128-bit FP64 NEON `.2d` opcodes**) emitted directly from pure Python (`silicon/build_planav.py`) with **zero C compiler, zero assembler, zero linker, and zero `libc`/`libm` imports**. All file I/O, `fstat64`/`stat64` aliasing guards, anonymous virtual memory allocation, decimal stdout printing, and process exit invoke XNU directly via `svc #0x80`.

<p align="center">
  <img src="assets/planav_benchmark.png" alt="CMS PY2026 vs MEPS 2024 Actuarial Value across 6,772 plans, Household OOP & CARA risk premiums with B=1,000 CIs, and interleaved compute latency on Apple M5" width="100%">
</p>

---

## Primary-Source Federal Datasets & Pinned Provenance

Zero synthetic or mock data. Every empirical figure traces to two pinned federal public-use microdata releases verified read-only via `scripts/fetch_data.py --verify` and `data/manifest.json`:

1. **AHRQ Medical Expenditure Panel Survey (MEPS) 2024 Full-Year Consolidated Public Use File (`HC-256`)**
   - Source: `https://meps.ahrq.gov/mepsweb/data_files/pufs/h256/h256dta.zip`
   - Sample: **19,140** raw persons → **18,683** persons with positive survey weight (`PERWT24F > 0`), representing **339.80 million** civilian non-institutionalized U.S. residents, with survey-weighted mean annual total medical expenditure (`TOTEXP24`) of **$8,346.52** and **18,085** persons with positive family income (`FAMINC24 > 0`).
   - Variables preserved in `data/meps_hc256_2024.csv`: `DUPERSID`, `TOTEXP24`, `TOTSLF24`, `PERWT24F`, `FAMINC24`, `POVLEV24`, `INSCOV24`, `AGELAST`.
2. **CMS Health Insurance Exchange Plan Attributes PUF (`PY2026`)**
   - Source: `https://download.cms.gov/marketplace-puf/2026/plan-attributes-puf.zip`
   - Universe: **6,772** Individual On-Exchange medical plans with complete combined in-network Tier-1 individual deductible (`TEHBDedInnTier1Individual`), coinsurance (`TEHBDedInnTier1Coinsurance`), maximum out-of-pocket cap (`TEHBInnTier1IndividualMOOP`), and official CMS AV Calculator score (`AVCalculatorOutputNumber`):
     - **3,202** Standard On-Exchange plans: Bronze (`140`), Expanded Bronze (`941`), Silver (`1,190`), Gold (`907`), Platinum (`24`).
     - **3,570** Cost-Sharing Reduction (CSR) Silver plans: CSR-73 (`1,190`), CSR-87 (`1,190`), CSR-94 (`1,190`).
   - Representative 8-tier bootstrap suite (`data/cms_py2026_benchmark_plans.csv`): deterministic plan in each of the 8 tiers minimizing standardized $L_1$ distance to tier medians $(D, c, M, \text{CMS AV})$.

### Pinned SHA-256 Receipts (`data/manifest.json`)

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `data/raw/h256dta.zip` | `5,793,875` | `81a14caebc57fe3eb71b0e47bea7c113091d756e09c4c1b95c74e309da78aca5` |
| `data/raw/plan-attributes-puf.zip` | `1,001,032` | `954e697885efcb709aed0be1de14075afe11704bf3447372960d08c879950af2` |
| `data/meps_hc256_2024.csv` (LF) | `1,399,274` | `f20ef15502667cb5f0e1d4e843e83ec9f15b871b3513d551aa43d39cfe9f3999` |
| `data/cms_py2026_plans.csv` (LF) | `722,922` | `fca3c7ed0be48aa258b0bae8eefb7fca2a14aecf5d5f3ca95b4168e3d5849e75` |
| `data/cms_py2026_benchmark_plans.csv` (LF) | `972` | `081837db2b7aee91582d06f13e951e4140e4a4c72b8e08e8b4d139ae90c7d617` |

### Methodological References
1. Handel, B. R. (2013). *Adverse Selection and Inertia in Health Insurance Markets: When Nudging Hurts*. American Economic Review, 103(7), 2643–2682.
2. Cohen, A., & Einav, L. (2007). *Estimating Risk Preferences from Deductible Choice*. American Economic Review, 97(3), 745–788.
3. Einav, L., Finkelstein, A., & Cullen, M. R. (2010). *Estimating Welfare in Insurance Markets Using Variation in Prices*. Quarterly Journal of Economics, 125(3), 877–921.
4. Rockafellar, R. T., & Uryasev, S. (2000). *Optimization of Conditional Value-at-Risk*. Journal of Risk, 2(3), 21–41.
5. CMS CCIIO (2025/2026). *Draft/Final 2026 Actuarial Value Calculator Methodology*. Centers for Medicare & Medicaid Services.

---

## Health-Economics & Silicon Architecture

All five analytical stages execute inside the single `16.24 KiB` `dist/planav_arm64` binary:

1. **Branchless 128-Bit NEON Plan Re-Adjudication (`N` households $\times$ `P` plans):**
   $$\text{OOP}_{i,p} = \min\!\Big(M_p,\; \min(x_i, D_p) + c_p \max(x_i - D_p, 0)\Big), \qquad \text{PAY}_{i,p} = x_i - \text{OOP}_{i,p}$$
   Computed two households per cycle using strictly branchless NaN-propagating `fmin.2d`, `fsub.2d`, `fmax.2d`, and single-rounding `fmla.2d` — zero `fmaxnm`/`fminnm`, zero branches inside the hot loop.
2. **Actuarial Value, Tail Quantiles (`P90`/`P95`/`P99`), Rockafellar–Uryasev `ES_95` & Catastrophic Exposure:**
   - $\text{AV}_p = \frac{\sum_i w_i \text{PAY}_{i,p}}{\sum_i w_i x_i}$ and $\mathbb{E}_w[\text{OOP}_p] = \frac{\sum_i w_i \text{OOP}_{i,p}}{\sum_i w_i}$.
   - Because $\text{OOP}(x)$ is monotonically non-decreasing in $x$ for $c_p \ge 0$, sorting $(x, w, \text{inc})$ once by ascending $x$ (zero-cost linear check when pre-sorted; conditional in-place heapsort when unsorted) makes the weighted quantile indices $(i_{90}, i_{95}, i_{99})$ **invariant across all $P$ plans** and yields exact Rockafellar–Uryasev weighted Expected Shortfall:
     $$\text{ES}_{95,p} = \frac{(W(i_{95}) - 0.95 W_{\text{tot}})\,\text{OOP}_{i_{95},p} + \sum_{i > i_{95}} w_i\,\text{OOP}_{i,p}}{0.05\, W_{\text{tot}}}$$
   - **Catastrophic exposure** ($\text{OOP}_{i,p} > 0.10 \cdot \text{FAMINC}_i$ among households with $\text{FAMINC}_i > 0$) is fused directly into Pass 1 via branchless `fcmgt.2d` + `and.16b` + `fadd.2d`.
3. **Fused Multi-Layer Stop-Loss Reinsurance Valuation:**
   $$L_{i,p}(a_s, u_s) = \min\!\big(\max(\text{PAY}_{i,p} - a_s, 0),\; u_s\big), \qquad \mathbb{E}_w[L_p(a_s, u_s)] = \frac{\sum_i w_i L_{i,p}(a_s, u_s)}{W_{\text{tot}}}$$
   Four standard reinsurance corridors (`$50k xs $200k`, `$100k xs $400k`, `$250k xs $750k`, and the historic ACA transitional corridor `$45k xs $205k`) stay resident in NEON registers `v8..v19` and execute in Pass 1 with zero extra memory loads.
4. **CARA Certainty-Equivalent Risk Premium via Custom Branch-Free NEON `.2d` `exp` & `log`:**
   $$\pi_p(\gamma) = m_p + \frac{1}{\gamma}\ln\!\left(\frac{\sum_i w_i \exp\!\big(\gamma(\text{OOP}_{i,p} - m_p)\big)}{W_{\text{tot}}}\right) - \mathbb{E}_w[\text{OOP}_p], \qquad m_p = \max_i \text{OOP}_{i,p}$$
   Evaluated across $\gamma \in \{1.0\times 10^{-4},\; 2.5\times 10^{-4},\; 5.0\times 10^{-4},\; 1.0\times 10^{-3}\}\;\text{USD}^{-1}$ with all 18 Cody–Waite + degree-12 Horner `exp_2d` constants hoisted into `v12..v14, v17..v31` (zero constant loads inside the `N`-loop) and a branch-free `ln_2d` subroutine (`sub.2d` / `sshr.2d #52` / `scvtf.2d` + degree-19 odd Taylor series, relative error $\le 3.8\times 10^{-16}$).
5. **24-Accumulator 4-Replicate Survey-Weighted Bootstrap (`B = 1,000`, `SplitMix64`):**
   Draws $B = 1{,}000$ survey-weighted household resamples (`seed = 20261224`) in tiles of 4 replicates $\times$ 6 plan channels (`PAY`, `OOP`, $E_0 \dots E_3$), saturating 24 simultaneous 128-bit NEON `.2d` accumulators (`v8..v31`) with zero register spills to compute exact bootstrap SEs (`ddof=1`) and linear-interpolated 95% confidence bands (`2.5%`, `97.5%`).

---

## Empirical Findings — MEPS 2024 (`N = 18,683`) $\times$ CMS PY2026 (`P = 6,772` Plans)

### 1. Full PY2026 Exchange Market vs. CMS Statutory Metal-Tier AV Bands

All **6,772** real Individual On-Exchange plans re-adjudicated across the full weighted 2024 U.S. population (`339.80M` persons, mean annual spending `$8,346.52`), sourced from `data/benchmark_results.json`:

| ACA Tier | PY2026 Plans | CMS Statutory AV Band | CMS Official AV (Mean) | MEPS 2024 Stylized AV (Mean) | Mean $D$ / $c$ / $M$ | Mean OOP | Catastrophic ($>10\%$ Inc) | Stop-Loss `$50k xs $200k` | CARA Risk Prem ($\gamma=5\times 10^{-4}$) |
| :--- | ---: | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **Bronze** | `140` | 56%–62% (target 60%) | `59.01%` | `57.20%` | `$9,254` / `18%` / `$10,487` | `$3,572` | `17.5%` | `$1,269` | `$3,811` |
| **Expanded Bronze** | `941` | 56%–65% (target 60–65%) | `63.64%` | `59.26%` | `$7,191` / `41%` / `$9,829` | `$3,400` | `16.6%` | `$1,285` | `$3,350` |
| **Silver** | `1,190` | 66%–72% (target 70%) | `70.35%` | `62.81%` | `$5,170` / `40%` / `$9,174` | `$3,104` | `15.2%` | `$1,300` | `$2,878` |
| **Silver CSR-73** | `1,190` | 72%–74% (target 73%) | `73.33%` | `67.79%` | `$3,419` / `39%` / `$7,591` | `$2,689` | `13.1%` | `$1,337` | `$1,996` |
| **Silver CSR-87** | `1,190` | 86%–88% (target 87%) | `87.24%` | `83.89%` | `$763` / `30%` / `$3,127` | `$1,345` | `5.7%` | `$1,452` | `$354` |
| **Silver CSR-94** | `1,190` | 93%–95% (target 94%) | `94.23%` | `91.72%` | `$66` / `24%` / `$1,729` | `$691` | `2.5%` | `$1,491` | `$128` |
| **Gold** | `907` | 76%–82% (target 80%) | `78.67%` | `73.16%` | `$1,857` / `26%` / `$8,271` | `$2,240` | `10.8%` | `$1,323` | `$2,079` |
| **Platinum** | `24` | 86%–92% (target 90%) | `88.19%` | `98.90%`\* | `$61` / `3%` / `$5,023` | `$92`\* | `0.4%`\* | `$1,535` | `$30`\* |

\* *Structural copay wedge:* In Bronze/Silver/Gold plans, stylized 3-parameter $(D, c, M)$ re-adjudication sits 2–8 pp below CMS's official AV Calculator because real ACA plans exempt preventive services and offer pre-deductible fixed copays (PCP, generic Rx). Conversely, 21 of 24 PY2026 Platinum plans set $D = \$0$ and $c = 0\%$ and collect cost-sharing exclusively via per-visit copays, which pushes stylized $(D, c, M)$ AV to `98.9%` vs CMS `88.2%`. See **Scope, Limitations & Where We Lose** below.

### 2. Representative PY2026 Metal & CSR Plans with `B = 1,000` Bootstrap 95% CIs

| Tier (Real CMS `PlanId`) | Schedule $(D / c / M)$ | MEPS AV `[95% CI]` | Mean OOP `[95% CI]` | `P90` / `ES_95` | Catastrophic | Stop-Loss (`$50k` / `$100k` / `$250k` / `$45k ACA`) | CARA $\gamma=5\times 10^{-4}$ `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bronze** (`11269WY0070026-01`) | `$10.6k / 0% / $10.6k` | `56.53%` `[54.72, 58.34]` | `$3,628` `[3,560, 3,692]` | `$10.6k` / `$10.6k` | `17.7%` | `$1,267` / `$699` / `$202` / `$1,393` | `$3,938` `[3,910, 3,963]` |
| **Exp. Bronze** (`11269WY0170020-01`) | `$7.5k / 50% / $10.0k` | `58.39%` `[56.65, 60.11]` | `$3,473` `[3,410, 3,533]` | `$10.0k` / `$10.0k` | `17.0%` | `$1,280` / `$704` / `$203` / `$1,409` | `$3,475` `[3,449, 3,500]` |
| **Silver** (`29276OH0970008-01`) | `$6.0k / 40% / $8.9k` | `61.67%` `[60.05, 63.25]` | `$3,200` `[3,144, 3,253]` | `$8.9k` / `$8.9k` | `15.6%` | `$1,305` / `$713` / `$205` / `$1,438` | `$2,753` `[2,730, 2,776]` |
| **Silver CSR-73** (`11269WY0170018-04`) | `$3.0k / 40% / $7.4k` | `68.13%` `[66.79, 69.41]` | `$2,660` `[2,617, 2,702]` | `$7.4k` / `$7.4k` | `12.9%` | `$1,341` / `$725` / `$207` / `$1,479` | `$1,868` `[1,849, 1,888]` |
| **Silver CSR-87** (`11269WY0170018-05`) | `$0.7k / 30% / $3.3k` | `83.43%` `[82.72, 84.12]` | `$1,383` `[1,363, 1,403]` | `$3.3k` / `$3.3k` | `6.0%` | `$1,447` / `$762` / `$213` / `$1,604` | `$387` `[382, 391]` |
| **Silver CSR-94** (`64353OH0010002-06`) | `$0 / 25% / $2.0k` | `90.67%` `[90.27, 91.06]` | `$779` `[766, 792]` | `$2.0k` / `$2.0k` | `3.0%` | `$1,483` / `$774` / `$215` / `$1,647` | `$165` `[163, 167]` |
| **Gold** (`11269WY0170017-01`) | `$2.0k / 25% / $8.2k` | `72.64%` `[71.55, 73.69]` | `$2,283` `[2,244, 2,322]` | `$6.5k` / `$8.2k` | `11.0%` | `$1,322` / `$718` / `$206` / `$1,457` | `$1,980` `[1,947, 2,011]` |
| **Platinum** (`16842FL0120096-01`) | `$0 / 0% / $5.2k` | `100.00%` `[100.0, 100.0]` | `$0` `[0, 0]` | `$0` / `$0` | `0.0%` | `$1,542` / `$794` / `$218` / `$1,716` | `$0` `[0, 0]` |

**Key Health-Economics Insight:** Moving from Standard Silver (`MOOP = $8,900`) to CSR-87 (`MOOP = $3,300`) cuts expected annual OOP by **56.8%** (`$3,200 → $1,383`), cuts catastrophic exposure ($>10\%$ of family income) by **61.6%** (`15.6% → 6.0%`), and collapses the CARA risk premium at $\gamma = 5 \times 10^{-4}$ by **85.9%** (`$2,753 → $387`) — illustrating why MOOP ceilings drive nonlinear welfare gains for risk-averse households far beyond first-moment expected OOP savings. Simultaneously, insurer specific stop-loss exposure (`$50k xs $200k`) rises from `$1,267` (Bronze) to `$1,483` (CSR-94) as richer cost sharing pushes high-cost enrollees across attachment points earlier.

---

## Interleaved Compute-Only Benchmarks on Apple M5

Strictly **equal-rep interleaved** timing (`reps = 3` rounds of `[ARM64, NEON-C, Scalar-C, Python]` after warmup; `open`/`mmap`, validation, and workspace allocations strictly **outside** the timer; C baselines compiled with `Apple clang 21.0.0 -Wall -Wextra -Werror` on macOS 27.3.1, `arm64`). Every number is read directly from `data/benchmark_results.json`:

| Workload | Raw ARM64 NEON (`16.2 KiB`, `0 libc`) | NEON-Intrinsics C (`<arm_neon.h>`, `-O3`) | Scalar C (`-O3 -fno-tree-vectorize`) | Python NumPy/SciPy Oracle | ARM64 vs NEON-C | ARM64 vs Scalar-C | ARM64 vs Python |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full PY2026 Market Sweep** (`6,772` plans $\times$ `18,683` = `126.5M` evals, `B=0`) | **`497.92 ms`** (`254.1 M/s`) | `503.26 ms` (`251.4 M/s`) | `1,240.23 ms` (`102.0 M/s`) | `4,156.17 ms` (`30.4 M/s`) | **`1.01×`** | **`2.49×`** | **`8.35×`** |
| **Survey-Weighted Bootstrap** (`8` tiers $\times$ `18,683` $\times$ `B=1,000` SplitMix64) | **`56.25 ms`** (`17,777 /s`) | **`51.83 ms`** (`19,294 /s`) | `620.40 ms` (`1,612 /s`) | `219.97 ms` (`4,546 /s`) | `0.92×` | **`11.03×`** | **`3.91×`** |

---

## Parity Verification (Independent SciPy `logsumexp` & Matched C Baselines)

Measured across all 15 point metrics (`AV`, `MeanOOP`, `P90`, `P95`, `P99`, `ES_95`, `Catastrophic`, 4 stop-loss layers, 4 CARA $\gamma$) and all 18 bootstrap summary statistics (`SE`, `CI_lo`, `CI_hi` for `AV`, `MeanOOP`, and 4 CARA $\gamma$), from `data/benchmark_results.json`:

| Verification Suite | ARM64 vs NEON-C (`max_rel` / Class) | ARM64 vs Python/SciPy (`max_rel` / Class) | ARM64 vs Scalar-C (`max_rel` / Class) |
| :--- | :---: | :---: | :---: |
| **8-Tier Point Estimates** (`120` outputs) | `6.89e-16` (**Class A**) | `3.84e-13` (**Class A**) | `3.65e-12` (**Class B**) |
| **8-Tier `B = 1,000` Bootstrap SE & 95% CIs** (`144` outputs) | **`0.00e+00`** (**Class A**, bit-exact) | `2.22e-12` (**Class B**) | `1.99e-12` (**Class B**) |
| **Full PY2026 Market Sweep** (`6,772` plans $\times$ `15` = `101,580` outputs) | `7.48e-16` (**Class A**) | `9.15e-12` (**Class B**) | `1.52e-11` (**Class B**) |

*Why CARA at $\gamma = 10^{-4}$ sits at `3.8e-13`–`9.1e-12` against `libm`/SciPy while matching NEON-C to `0.00`–`7.5e-16`:* Because $\pi_p(\gamma) = m_p + \gamma^{-1} \ln(S/W_{\text{tot}}) - \mathbb{E}[\text{OOP}]$ divides by $\gamma = 10^{-4}$, a $10^{-16}$–$10^{-15}$ IEEE-754 FMA reduction-order difference in $\ln(S/W_{\text{tot}})$ is amplified by $1/\gamma = 10^4$ to $\sim 10^{-12}$–$10^{-11}$, while all non-CARA outputs (`AV`, `MeanOOP`, `P90`/`P95`/`P99`, `ES_95`, `Catastrophic`, and all 4 stop-loss layers) agree to `< 1e-13`.

---

## Verified Raw ARM64+NEON Machine Code (`otool -tvj dist/planav_arm64`)

Selected live disassembly from `dist/planav_arm64` (`16,633 B` total, `7,248 B` `__text`, `704 B` `__const`, `181` NEON `.2d` instructions, SHA-256 `4968bbd01e8cb9b8...`):

| Address | Machine Word | Disassembly | Role |
| :--- | :--- | :--- | :--- |
| `0x100001010` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (zero `libc`) |
| `0x100001678` | `d53be049` | `mrs x9, CNTVCT_EL0` | Hardware compute-only virtual timer (`24 MHz`) |
| `0x100001a10` | `4efcf401` | `fmin.2d v1, v0, v28` | Branchless $\min(x, D_p)$ (NaN-propagating) |
| `0x100001a14` | `4efcd402` | `fsub.2d v2, v0, v28` | Excess spending $x - D_p$ |
| `0x100001a18` | `4e7ff442` | `fmax.2d v2, v2, v31` | Branchless $\max(x - D_p, 0)$ |
| `0x100001a1c` | `4e7dcc41` | `fmla.2d v1, v2, v29` | Fused $\min(x, D_p) + c_p \max(x - D_p, 0)$ |
| `0x100001a20` | `4efef421` | `fmin.2d v1, v1, v30` | Branchless MOOP cap $\text{OOP} = \min(M_p, \dots)$ |
| `0x100001a24` | `4ee1d402` | `fsub.2d v2, v0, v1` | Insurer paid $\text{PAY} = x - \text{OOP}$ |
| `0x100001a38` | `6ee4e426` | `fcmgt.2d v6, v1, v4` | Branchless catastrophic mask ($\text{OOP} > 0.10\,\text{inc}$) |
| `0x100001a44` | `4ee8d446` | `fsub.2d v6, v2, v8` | Fused stop-loss layer 0: $\text{PAY} - a_0$ |
| `0x100002a10` | `6ee18403` | `sub.2d v3, v0, v1` | Branch-free NEON `ln_2d` mantissa centering |
| `0x100002a14` | `4f4c0464` | `sshr.2d v4, v3, #0x34` | Extract signed IEEE-754 exponent $k$ (`.2d`) |
| `0x100002a88` | `4e61d884` | `scvtf.2d v4, v4` | Convert 2× int64 exponent $k \to$ FP64 |

### Technical & Safety Guarantees
- **Zero `libc`/`libm`:** `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` appears solely to satisfy macOS `dyld`'s main-executable loader contract; `nm -u dist/planav_arm64` returns `no symbols` (`rc = 0`).
- **Live `CNTFRQ_EL0` Accounting:** `dist/planav_arm64` declares `LC_BUILD_VERSION` macOS 14.0 (`CNTFRQ_EL0 = 24,000,000 Hz`, `41.67 ns` tick resolution), whereas Apple clang 21 binaries targeting macOS 27 receive XNU's scaled `1,000,000,000 Hz` counter. Every binary records its own live `CNTFRQ_EL0` in the output header and converts ticks to nanoseconds using overflow-safe integer arithmetic `(ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq`.
- **Deterministic Exit Codes (`1`–`7`):** All three binaries (`dist/planav_arm64`, `build/planav_c_simd`, `build/planav_c`) enforce identical exit codes: `1` bad `argc`, `2` input open/stat/mmap/short-file error, `3` corrupt header/bounds/overflow/size mismatch, `4` output aliases input (same path OR same `(st_dev, st_ino)` via `fstat64`/`stat64` before `O_TRUNC`), `5` write error, `6` allocation failure, `7` non-finite (`NaN` or `±Inf` via exact IEEE-754 `0x7FF` exponent mask) or domain violation (`x < 0`, `w <= 0`, `c ∉ [0,1]`, `M < D`, `γ <= 0`, `γ M > 600`, or `Σ w x <= 0`).

---

## Scope, Limitations & Where We Lose

1. **Annual Aggregate Spending vs. Claim-by-Claim Adjudication & Copays:** MEPS `TOTEXP24` aggregates annual medical expenditure per person. Real ACA claims adjudication applies service-specific cost sharing (preventive care at `$0`, pre-deductible primary-care/generic-drug copays, separate drug deductibles in non-integrated plans, and tiered hospital/specialist copays). Consequently, stylized 3-parameter $(D, c, M)$ schedules understate Bronze/Silver/Gold AV by ~2–8 pp relative to the CMS AV Calculator while overstating zero-deductible/zero-coinsurance Platinum plans (`98.9%` vs CMS `88.2%`) that rely on per-visit copays.
2. **Static Re-Adjudication (No Moral Hazard or Plan Selection):** Holding `TOTEXP24` fixed across plans abstracts from demand-side utilization responses to cost-sharing changes (e.g., RAND/Oregon HIE arc elasticities) and adverse/advantageous sorting across metal tiers (Einav, Finkelstein & Cullen 2010). Stop-loss expectations likewise reflect population-wide MEPS risk rather than selected individual-market enrollees.
3. **Spending-vs-Plan Nominal Vintage Gap (2024 MEPS vs. PY2026 CMS):** We evaluate unadjusted 2024 MEPS expenditures directly against PY2026 CMS nominal deductibles and MOOP caps (`$10,600` individual cap) so every output reproduces from pinned primary files with zero assumed inflation factors. Trending 2024 spending by 2 years of medical CPI / NHE per-capita growth (~8–12%) would increase stylized MEPS AVs slightly and modestly raise stop-loss layer attachment probabilities.
4. **Individual vs. Family Schedules & Out-of-Network Risk:** All metrics evaluate individual in-network Tier-1 combined medical+drug schedules (`TEHB`) at the person level. Embedded vs. non-embedded family deductibles/MOOPs, out-of-network balance billing, and non-covered services are outside scope.
5. **Where Raw ARM64 Loses (Honest NEON-C & Portability Comparison):**
   - On the `B = 1,000` bootstrap workload (`56.25 ms` vs `51.83 ms`), hand-written `<arm_neon.h>` C compiled with `clang -O3 -mcpu=native` beats `dist/planav_arm64` by **~8.5%** (`0.92×`), largely because clang vectorizes the `cnt_buf` zeroing (`bzero`/32-byte stores) and schedules SplitMix64 count-to-weight materialization slightly tighter. Raw ARM64 edges NEON-C (`1.01×`, `497.9 ms` vs `503.3 ms`) on the compute-dense 6,772-plan market sweep.
   - `dist/planav_arm64` is macOS Apple Silicon (`arm64`) only; Linux/x86_64 users should compile the matched portable C baseline (`baselines/c/planav_c.c`), which includes an `#if defined(__aarch64__)` timer guard with `CLOCK_MONOTONIC` fallback.

---

## Reproducibility & Local Verification (`$0` CI)

```bash
# Run all 6 mandatory local verification gates (dataset SHA-256, Mach-O build/hygiene,
# matched C baselines, 24 pytest safety & Class-A parity tests, receipt/lint/LF checks):
bash scripts/verify.sh

# Re-run interleaved multi-rep benchmarks & regenerate chart from live runs:
.venv/bin/python scripts/benchmark_and_plot.py
```

---

## License

MIT License — Copyright (c) 2026 Md Deluair Hossen.
