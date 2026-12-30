# 200,000-Item Exact-Truth Promotion Gate Benchmark

- Master seed: `20261230` | Pool: `200,000` unique items | SHA-256: `b522c34064ebd066`
- Series per cell: `2,000` | Attempts per series: `T=50` | Alpha: `0.05` | Exact step-by-step (`peek_every=1`)
- Runtime: `109.11s`

## 1. Real Baseline Detector Scored Once on 200,000 Synthetic Items

| Detector | Accuracy | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| `secret_task_baseline` | 0.9248 | 0.9546 | 0.8921 | 0.9223 | 4242 | 10793 |

## 2. Continuous Simulator Sanity Check (`1 - 1/T`)

- `T=8`: empirical `0.8620` vs theory `0.8750` (CI95 `[0.851, 0.8723]`, within_2pp=`True`)
- `T=50`: empirical `0.9792` vs theory `0.9800` (CI95 `[0.9744, 0.9832]`, within_2pp=`True`)

## 3. Lifetime Promotion Rates across 7 Arms (`T=50` attempts, `2,000` series/cell)

Note: Scenarios `S1` through `S7` draw finite samples from calibrated 200,000-item exact-truth binary outcome pools (separate from the Section 1 real-detector baseline scoring). `bonferroni_8` is calibrated for at most 8 unclustered tests; `T=50` demonstrates fixed-K failure under continued peeking, and `S6a` demonstrates unclustered-test failure under clustering. `ladder_variant` applies Blum & Hardt (2015) nearest-multiple rounding on fresh per-attempt samples.

| Scenario (n/attempt) | True diff | Record rule | Fixed +2pp | Unpaired z | McNemar | Bonf-8 (T=8 / T=50) | Ladder variant | **E-value Gate** (CI95 upper) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1_null_200` (200) | +0.000 | 97.4% | 100.0% | 90.8% | 86.8% | 3.4% / 18.0% | 58.0% | **2.60%** (3.39%) |
| `S2_gain_2pp_n200` (200) | +0.020 | 99.3% | 100.0% | 99.8% | 99.6% | 11.4% / 58.5% | 66.2% | **5.85%** (6.97%) |
| `S2_gain_2pp_n2800` (2800) | +0.020 | 100.0% | 100.0% | 100.0% | 100.0% | 93.2% / 100.0% | 98.0% | **46.00%** (48.19%) |
| `S3_gain_5pp_n200` (200) | +0.050 | 100.0% | 100.0% | 100.0% | 100.0% | 52.3% / 99.2% | 68.5% | **24.25%** (26.18%) |
| `S3_gain_5pp_n2800` (2800) | +0.050 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% / 100.0% | 100.0% | **100.00%** (100.00%) |
| `S4_gain_10pp_n200` (200) | +0.100 | 100.0% | 100.0% | 100.0% | 100.0% | 99.7% / 100.0% | 99.8% | **95.85%** (96.64%) |
| `S4_gain_10pp_n800` (800) | +0.100 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% / 100.0% | 100.0% | **100.00%** (100.00%) |
| `S5_regression_minus_5pp` (200) | -0.050 | 67.2% | 86.5% | 5.1% | 5.3% | 0.1% / 0.3% | 3.6% | **0.15%** (0.44%) |
| `S6a_clustered_null` (500) | +0.000 | 97.4% | 100.0% | 100.0% | 100.0% | 42.0% / 97.7% | 64.2% | **1.55%** (2.19%) |
| `S6b_clustered_gain_6pp` (500) | +0.060 | 100.0% | 100.0% | 100.0% | 100.0% | 99.1% / 100.0% | 99.5% | **28.10%** (30.11%) |
| `S6c_clustered_gain_12pp` (500) | +0.120 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% / 100.0% | 100.0% | **98.60%** (99.03%) |
| `S7_drift_null` (200) | +0.000 | 100.0% | 100.0% | 81.2% | 85.7% | 3.6% / 19.4% | 99.6% | **2.40%** (3.17%) |

## 4. Secondary Metrics (`record_rule` vs `evalue_gate`)

| Scenario | Record final true acc | E-value final true acc | E-value median 1st promo | E-value mean items used |
|---|---:|---:|---:|---:|
| `S1_null_200` | 0.8000 | 0.8000 | 1.0 | 9749 |
| `S2_gain_2pp_n200` | 0.8199 | 0.8012 | 1.0 | 9449 |
| `S2_gain_2pp_n2800` | 0.8200 | 0.8092 | 2.0 | 83742 |
| `S3_gain_5pp_n200` | 0.8500 | 0.8121 | 2.0 | 7815 |
| `S3_gain_5pp_n2800` | 0.8500 | 0.8500 | 1.0 | 2936 |
| `S4_gain_10pp_n200` | 0.9000 | 0.8959 | 2.0 | 1152 |
| `S4_gain_10pp_n800` | 0.9000 | 0.9000 | 1.0 | 812 |
| `S5_regression_minus_5pp` | 0.7664 | 0.7999 | 1.0 | 9985 |
| `S6a_clustered_null` | 0.8000 | 0.8000 | 1.0 | 24624 |
| `S6b_clustered_gain_6pp` | 0.8600 | 0.8169 | 1.0 | 18492 |
| `S6c_clustered_gain_12pp` | 0.9100 | 0.9083 | 1.0 | 1661 |
| `S7_drift_null` | 0.8000 | 0.8000 | 1.0 | 9769 |

## 5. Headline Findings & Kill Criteria

- **Null taboo (`S1_null_200`, 0.0 pp true gain, 50 attempts x 200 items):** `record_rule` falsely promoted in **97.4%** of series with an average fake apparent gain of **+6.19 pp** (+6.14 pp over true population accuracy). `evalue_gate` stayed at **2.60%** (95% upper CI `3.39%`).
- **Clustered null & power (`S6a`/`S6b`/`S6c`, 100 clusters x 5 items = 500 items, empirical ICC `0.5`):** unclustered `mcnemar_uncorrected` blew up to **100.0%** on null, while cluster-aware `evalue_gate` stayed at **1.55%** (upper CI `2.19%`) on null AND achieved **28.10%** on `+6.0 pp` and **98.60%** on `+12.0 pp` clustered gain.
- **Drift null (`S7_drift_null`, 200k stratified pool shifting 0.74 -> 0.86, exact 0.0000 diff per stratum):** `record_rule` falsely promoted in **100.0%** and `ladder_variant` in **99.6%**; paired `evalue_gate` stayed at **2.40%**.
- **Kill-1 (FWER <= 5.0%):** `{'passed': True, 'max_evalue_gate_ci95_upper_across_nulls': 0.0339, 'checked_cells': ['S1_null_200', 'S5_regression_minus_5pp', 'S6a_clustered_null', 'S7_drift_null']}`
- **Kill-2 (Power at +5 pp >= 50% of fixed-horizon McNemar at alpha_k):** `{'passed': True, 'attempt_1': {'evalue_gate_power': 0.9535, 'fixed_horizon_mcnemar_power': 0.9965, 'ratio': 0.9568}, 'attempt_50': {'evalue_gate_power': 0.4085, 'fixed_horizon_mcnemar_power': 0.71, 'ratio': 0.5754}}`
- **Kill-3 (Record rule misleads >= 50% in >= 3 cells):** `{'passed': True, 'cells_above_50pct': 3, 'checked_cells': ['S1_null_200', 'S6a_clustered_null', 'S7_drift_null']}`
- **Clustered power sanity (`S6b` > 5x null & `S6c` >= 80%):** `{'passed': True, 'S6a_clustered_null_promo_rate': 0.0155, 'S6b_clustered_gain_6pp_promo_rate': 0.281, 'S6c_clustered_gain_12pp_promo_rate': 0.986}`
- **ALL KILL CRITERIA PASSED:** `True`
