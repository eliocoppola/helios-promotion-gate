# Helios Promotion Gate: Stopping Self-Improving AI Loops from Fooling Themselves

Automated prompt, rule, and agent optimization loops usually share one silent flaw: they keep whichever candidate scores highest on an evaluation set. On 200 items at 80% base accuracy, 50 candidate changes that add **zero real improvement** still fool a naive "keep-the-best" rule in **97.4% of runs**, inflating the apparent score by **+6.19 percentage points** of pure noise (+6.14 pp over true population accuracy). Even a **-5.0 pp regression** gets falsely promoted in **67.2% of runs**, dragging true deployed accuracy down from 0.8000 to 0.7664.

This repository provides a compact, zero-GPU, reproducible reference implementation and exact-truth benchmark to prevent that failure mode:

1. **Anytime-valid sequential promotion gate (`helios_gate/gate.py`):** Uses a betting e-value supermartingale over paired item (or cluster) differences with Basel alpha-spending (`alpha_k = 6 * alpha / (pi^2 * k^2)`). Under `E[D_t | F_{t-1}] <= 0`, Ville's inequality and the union bound keep lifetime family-wise false promotions `<= 5%` across unlimited attempts and optional stopping. Enforces a single transactional ledger (`dossier.jsonl`), pre-committed candidate and incumbent hashes, stale-incumbent refusal, an on-disk test-set lock, and a fresh post-submission `order_seed` drawn after `diffs` arrive (logged alongside `diffs_sha256`) so neither accidental sorting nor pre-inverting `eval_seed` can manipulate the running maximum.
2. **Tamper-evident hash-chained audit ledger (`helios_gate/dossier.py`):** Append-only JSONL ledger chaining `prev_hash`, `seq`, `ts`, `kind`, and `payload` into `entry_hash`, with cross-platform file locking, `fsync` state persistence, chain verification, missing-newline protection, and fresh-instance torn-tail quarantine.
3. **Runtime-generated 63-bit seeded secret-detection generator (`helios_gate/secret_task.py`):** Constructs synthetic secrets strictly at runtime (zero raw key literals in source) with SHA-256 dataset digests (note: some negative fixture families use small template pools).
4. **200,000-item exact-truth benchmark (`helios_gate/benchmark_gate.py`):** Separately reports (Part 1) real baseline detector scoring on 200,000 synthetic items and (Part 2) calibrated 200,000-item exact-truth binary outcome-pool Monte Carlo simulations across 7 promotion rules (`record_rule`, `fixed_margin`, `unpaired_z`, `mcnemar_uncorrected`, `bonferroni_8`, `ladder_variant`, and `evalue_gate`) at exact step-by-step evaluation (`peek_every=1`, 64-point lambda grid) under pre-registered kill criteria (`PREREGISTRATION.md`, `RESULTS.md`).

## Headline Numbers (Exact Step-by-Step, Standard CPU, Zero GPU)

| Scenario (`n`/attempt, `T=50`, `2,000` series) | True diff | Record rule | Unpaired z | McNemar | Bonf-8 (`T=8 / T=50`) | Ladder variant | **E-value Gate** (CI95 upper) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Null (`n=200`) | 0.0 pp | **97.4%** (+6.19 pp fake) | 90.8% | 86.8% | 3.4% / 18.0% | 58.0% | **2.60%** (3.39%) |
| Regression (`n=200`) | -5.0 pp | **67.2%** | 5.1% | 5.3% | 0.1% / 0.3% | 3.6% | **0.15%** (0.44%) |
| Clustered null (`100x5=500`, ICC=0.50) | 0.0 pp | 97.4% | 100.0% | **100.0%** | 42.0% / **97.7%** | 64.2% | **1.55%** (2.19%) |
| Clustered gain (`100x5=500`, ICC=0.49 / 0.47; S6c inc=0.79) | +6.0 pp / +12.0 pp | 100.0% | 100.0% | 100.0% | 99.1% / 100.0% (`S6b`); 100.0% / 100.0% (`S6c`) | 99.5% / 100.0% | **28.10%** / **98.60%** |
| Drift null (`n=200`, 0.74 -> 0.86) | 0.0 pp | **100.0%** | 81.2% | 85.7% | 3.6% / 19.4% | **99.6%** | **2.40%** (3.17%) |
| True +5 pp gain (`n=200` / `n=2,800`) | +5.0 pp | 100.0% | 100.0% | 100.0% | 52.3% / 99.2% (`n=200`) | 68.5% / 100.0% | **24.25%** / **100.00%** |

**Honest power trade-off:** Anytime-valid protection is not free. At `+5.0 pp` on small samples (`n=200`), `evalue_gate` detects the gain in `24.25%` of 50-attempt runs (`5.85%` at `+2.0 pp, n=200`; `46.00%` at `+2.0 pp, n=2,800`, where single-attempt power is `34%` at `k=1` and `25%` at `k=50` relative to fixed-horizon exact McNemar at the same `alpha_k`). At `+5.0 pp, n=2,800`, single-attempt power is `95.35%` vs `99.65%` for fixed-horizon exact McNemar at `alpha_1` (ratio `0.9568`), and `40.85%` vs `71.00%` at attempt 50's tighter `alpha_50` budget (ratio `0.5754`). All pre-registered kill criteria and the clustered-power check passed; `RESULTS.md` is a saved copy of `benchmark_output/report.md` produced by `python -B reproduce.py`. Note: in the `S0` continuous sanity check (`n=4,000`), `T=8` sampled `0.8620` (95% CI `[0.8510, 0.8723]`) vs theoretical `0.8750`, a normal ~2.5-sigma Monte Carlo draw within the 2 pp sanity tolerance.

## Quick Start & Reproduction

The core library (`helios_gate/gate.py`, `helios_gate/dossier.py`, `helios_gate/secret_task.py`) uses only the Python standard library. The vectorized 200,000-item benchmark and parity tests require `numpy`.

```bash
# Install optional benchmark dependency
pip install numpy

# Run unit tests (including direct vectorized-vs-pure-Python parity tests)
python -B -m unittest discover -s tests -t . -v

# Run fast smoke reproduction (unit tests + 200 series/cell)
python -B reproduce.py --quick

# Run full pre-registered 200,000-item benchmark (2,000 series/cell, writes benchmark_output/report.{json,md})
python -B reproduce.py
```

## Honest Scope Boundaries & Retired Ideas

This project practices strict pre-registration, post-review deviation logging, and public retraction of ideas that fail falsification:

- **Not a novel statistical theorem:** The mathematical building blocks (Ville's inequality, betting e-values, Basel alpha-spending, Ladder, paired evaluation) are established statistical tools. The contribution here is an auditable engineering harness and an exact-truth empirical benchmark for self-improving agent loops.
- **Technical evidence only, not certification:** These benchmark results apply strictly under the stated synthetic test conditions. They are not general error rates for all AI systems, do not establish performance in every production environment, and do not constitute legal advice, certification, or proof of regulatory compliance.
- **What is not guaranteed:** A local hash chain provides tamper evidence, not tamper prevention if an attacker controls the host account (or deletes both the ledger and state file); anchor the head hash externally (for example, in signed commits or separate storage). Anytime-valid control requires genuinely fresh, unseen units per attempt and a trusted evaluator that does not forge `diffs` or reuse overlapping samples under new hashes.
- **Retired earlier hypotheses:**
  - *Lattice parity wire checks as corruption detection:* Retired after independent audit showed a simple parity/sum-mod-4 lattice check detects only bits 0 and 1 (25% of single-bit flips, missing 75% including the sign bit). Standard authenticated framing (AEAD or CRC + MAC) strictly dominates it.
  - *Unverified adaptive-memory claims without strong fixed baselines:* Earlier positive results that failed independent replication against a strong fixed baseline were formally withdrawn rather than retained.

## License

MIT (`LICENSE`).
