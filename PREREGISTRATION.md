# Pre-Registration: Anti-Self-Deception Promotion Gate Benchmark (200,000 Exact-Truth Items)

Date: 2026-12-30 (original pre-registration written BEFORE running the benchmark; post-review amendments and deviations appended verbatim in Section 6).
Scope: Exact-truth Monte Carlo comparison of 7 promotion rules for self-improving AI loops.

## 1. Exact-Truth Pool (200,000 Unique Items)
- Generator: `secret_task.py` runtime fake-secret generators (no real secrets or key literals in source), scaled to `N_POOL = 200,000` unique items using fixed pre-registered master seed `20261230`.
- Pool composition (50% positive / 50% negative, balanced across positive and negative kinds):
  - Positive (`100,000` items): `cloud_key`, `git_token`, `llm_key`, `private_key`, `password_assign`, `jwt`, `conn_string`, `hex_secret`, `b64_json`, `nl_password` (with unique contextual IDs so all 200,000 items are distinct).
  - Negative (`100,000` items): `sha_hash`, `uuid`, `code`, `commit_sha`, `test_fixture`, `placeholder`, `prose`, `docs_example` (with unique contextual IDs so all 200,000 items are distinct).
- Real detectors scored once on the full 200,000-item pool:
  - `secret_task.baseline_detector` (plus any external detector when benchmarked alongside an application plugin).
- Every simulated evaluation arm draws finite samples from exact pre-scored 200,000-item binary outcome vectors, so the population mean across all 200,000 items is the **exact ground truth**.

## 2. Seven Promotion Arms
1. `record_rule`: promote whenever sample accuracy strictly exceeds the best sample accuracy observed so far (standard naive hill-climbing / keep-best loop).
2. `fixed_margin`: promote whenever `cand_acc - inc_acc >= 0.02` (+2 percentage points).
3. `unpaired_z`: one-sided unpaired two-proportion z-test at `alpha = 0.05` (no multiplicity correction).
4. `mcnemar_uncorrected`: paired one-sided McNemar test at `alpha = 0.05` (no multiplicity correction).
5. `bonferroni_8`: paired one-sided McNemar test with fixed `alpha / 8` (calibrated for 8 looks; evaluated at both `T = 8` and `T = 50` to expose fixed-K failure under continued peeking).
6. `ladder`: Blum & Hardt (2015) Ladder threshold (promote only when `cand_acc > best_acc + 1 / sqrt(n)`, quantized to step `1 / sqrt(n)`).
7. `evalue_gate`: anytime-valid sequential betting e-value (`E_n = mean_{lambda in (0,1)} prod(1 + lambda * D_t)`), promoting attempt `k` when `max E_m >= 1 / alpha_k` with `alpha_k = 6 * 0.05 / (pi^2 * k^2)`, using cluster means on the clustered scenario.

## 3. Scenarios & Scale (`>= 2,000` Series per Cell)
Base incumbent accuracy = `0.8000` on the 200,000-item pool; discordant rate = `0.30` (realistic non-identical candidate pairs).
- `S0_continuous_sanity`: Continuous Gaussian null check (`T = 8` and `T = 50`, `4,000` series) verifying `record_rule` false-record rate matches `1 - 1/T` (`87.5%` at `T = 8`, `98.0%` at `T = 50`).
- `S1_null_200` (`0.0 pp`, `n = 200`, `T = 50`, `2,000` series): Zero net gain (15% wins, 15% losses). Also measures average fake gain claimed by `record_rule`.
- `S2_gain_2pp` (`+2.0 pp`, `n = 200` and `n = 2,800`, `T = 50`, `2,000` series): Small real gain.
- `S3_gain_5pp` (`+5.0 pp`, `n = 200` and `n = 2,800`, `T = 50`, `2,000` series): Moderate real gain (primary power comparison vs oracle-effect test).
- `S4_gain_10pp` (`+10.0 pp`, `n = 200` and `n = 800`, `T = 50`, `2,000` series): Strong real gain.
- `S5_regression_minus_5pp` (`-5.0 pp`, `n = 200`, `T = 50`, `2,000` series): True regression (must not promote).
- `S6_clustered_null` (`0.0 pp`, `20` clusters x `10` correlated items = `200` items/attempt, positive intra-cluster correlation `ICC ~ 0.45`, `T = 50`, `2,000` series): Tests cluster-level robustness.
- `S7_drift_null` (`0.0 pp`, `n = 200`, `T = 50`, `2,000` series): Underlying item difficulty drifts across attempts (incumbent accuracy shifts from `0.74` to `0.86` while `candidate - incumbent == 0.0 pp` on every item).

## 4. Fixed Pre-Registered Metrics
- Primary: lifetime false-promotion rate (fraction of series with `>= 1` false promotion) + 95% Wilson confidence interval.
- Secondary: time to first promotion (median attempt), final true score, items used, apparent fake gain on null (`record_rule`).

## 5. Pre-Registered Kill Criteria
1. **Kill-1 (FWER Bug):** If `evalue_gate`'s 95% Wilson upper bound on lifetime false promotions exceeds `5.0%` in any null/regression/clustered/drift cell (`S1`, `S5`, `S6`, `S7`), that is a bug -> STOP and fix.
2. **Kill-2 (Power):** If `evalue_gate` power at `+5 pp` (`S3`, `n = 2,800`) is below `50%` of an oracle-effect paired test at the same attempt budget `alpha_k`, publish only the negative result.
3. **Kill-3 (Story):** If `record_rule` misleads in fewer than `50%` of series in 3 or more realistic null/drift/clustered settings (`S1`, `S6`, `S7`), there is no story -> STOP.

## 6. Post-Review Amendments & Deviations (2026-12-30)
Sections 1-5 preserve the original pre-registration protocol and kill criteria, with four standalone-release wording edits relative to the internal research copy: (a) module path prefixes (`src/`) generalized to standalone filenames, (b) the private second plugin detector (not shipped in this standalone repo) generalized to "any external detector", (c) the redundant phrase "high-cardinality `secret_task`" removed in Section 1, and (d) the internal "(Gate v2)" nickname removed from `bonferroni_8` in Section 2. Independent Four-Eyes reviews identified flaws in the first run that were corrected and disclosed transparently:
1. **Exact step-by-step evaluation (`peek_every = 1`, `GRID_SIZE = 64`):** Removed `peek_every = 25` block-skipping for `n > 250` so the vectorized simulator matches `betting_evalue_path()` identically at every step (`n = 200, 500, 800, 2800`), verified directly by `verify_vectorized_matches_gate()`. The vectorized benchmark uses a 64-point lambda grid (`GRID_SIZE = 64`, valid exact convex supermartingale mixture), whereas `PromotionGate` defaults to `grid_size = 200`.
2. **Restored missing cell (`S2_gain_2pp_n2800`):** Added the originally pre-registered `+2.0 pp, n = 2,800` cell.
3. **Clustered scenario upgraded (`S6a_clustered_null` + `S6b_clustered_gain_6pp` + `S6c_clustered_gain_12pp`):** With only 20 clusters, `E_max` was capped around 139 (`< 1/alpha_3 = 296`), meaning zero rejection power rather than genuine error control. Upgraded to `100` clusters x `5` items (`n = 500`, `40,000`-cluster / 200,000-item pool): `S6a` (`0.0 pp`, `inc=0.8000`, `ICC=0.5000`), `S6b` (`+6.0 pp`, `inc=0.8000`, `ICC=0.4939`), and `S6c` (`+12.0 pp`, neutral cluster clamp gives `inc=0.7900`, `ICC=0.4748`), plus an added fourth diagnostic check verifying non-trivial clustered detection power (`S6b > 5x S6a` and `S6c >= 80%`).
4. **Stratified 200,000-item drift pool (`S7_drift_null`):** Replaced ad-hoc Bernoulli draws with a 200,000-item difficulty-stratified pool (`10` strata x `20,000` items, incumbent accuracy `0.74 -> 0.86`, exact `0.0000` net diff with `24%` symmetric discordant pairs inside every stratum; deviation from "0.0 pp on every item" is noted because zero discordants produce zero variance on paired tests).
5. **Ladder comparator corrected (`ladder_variant`):** Switched from floor rounding to exact Blum & Hardt (2015) nearest-multiple rounding (`floor(x/eta + 0.5) * eta`) and renamed to `ladder_variant` because this benchmark draws fresh per-attempt samples rather than reusing a single holdout set.
6. **Comparator naming, Part 1 localization, and secondary metrics:** The Kill-2 comparator originally phrased as "oracle-effect paired test" in Sections 3 and 5 is implemented and reported accurately as `fixed_horizon_mcnemar` (exact paired binomial test at the same attempt budget `alpha_k`). In this standalone English release, localizing `nl_password` in `helios_gate/secret_task.py` from Dutch (`wachtwoord:`) to English (`passphrase:`) caused `baseline_detector`'s `pass(word)?` regex to match it, shifting Part 1 baseline recall from `0.7999` to `0.8921` (Part 2 calibrated outcome pools `S1..S7` are unaffected). Real baseline scoring (Part 1) and calibrated Monte Carlo pools (Part 2) are reported separately, and all secondary metrics (`median_first_promo_attempt`, `mean_final_true_acc`, `mean_items_until_first_promo_or_end`) are reported for every arm.
