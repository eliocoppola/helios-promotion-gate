"""200,000-item exact-truth promotion gate benchmark (7 arms, zero GPU).

Part 1: Generates 200,000 unique synthetic items via helios_gate/secret_task.py (runtime-only,
zero key literals in source) and scores baseline_detector once for exact population metrics.
Part 2: Runs pre-registered exact-truth 200,000-item outcome-pool Monte Carlo simulations
comparing 7 promotion rules (record_rule, fixed_margin, unpaired_z, mcnemar_uncorrected,
bonferroni_8, ladder_variant, evalue_gate) at exact step-by-step evaluation (peek_every=1).

Usage:
  python -B -m helios_gate.benchmark_gate --out benchmark_output --series 2000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .gate import alpha_for_attempt, betting_evalue_path
from . import secret_task as st

MASTER_SEED = 20261230
N_POOL = 200_000
N_SERIES = 2_000
T_ATTEMPTS = 50
ALPHA = 0.05
GRID_SIZE = 64  # Exact finite convex mixture of 64 lambdas in (0, 1); valid supermartingale.


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def precompute_binom_crit(max_disc: int, alpha: float) -> np.ndarray:
    """Exact one-sided Binomial(n_disc, 0.5) upper critical value k*(n_disc) for P(X >= k*) <= alpha."""
    crit = np.full(max_disc + 1, max_disc + 99, dtype=np.int32)
    for n in range(1, max_disc + 1):
        log_p = -n * math.log(2.0)
        tail = 0.0
        best_k = n + 1
        for k in range(n, -1, -1):
            p_k = math.exp(log_p)
            if tail + p_k <= alpha + 1e-15:
                tail += p_k
                best_k = k
            else:
                break
            if k > 0:
                log_p += math.log(k) - math.log(n - k + 1)
        crit[n] = best_k
    return crit


def build_200k_secret_pool(seed: int = MASTER_SEED, n_pool: int = N_POOL) -> dict[str, Any]:
    """Generate 200,000 unique synthetic items and score the baseline detector once."""
    t0 = time.perf_counter()
    rng = random.Random(f"pool:{seed}")

    pos_gens = [
        ("cloud_key", st._cloud_key),
        ("git_token", st._git_token),
        ("llm_key", st._llm_key),
        ("private_key", st._private_key),
        ("password_assign", st._password_assign),
        ("jwt", st._jwt),
        ("conn_string", st._conn_string),
        ("hex_secret", st._hex_secret),
        ("b64_json", st._b64_json),
        ("nl_password", st._nl_password),
    ]
    neg_gens = [
        ("sha_hash", st._sha_hash),
        ("uuid", st._uuid),
        ("code", st._code),
        ("commit_sha", st._commit_sha),
        ("test_fixture", st._test_fixture),
        ("placeholder", st._placeholder),
        ("prose", st._prose),
        ("docs_example", st._docs_example),
    ]

    n_pos = n_pool // 2
    n_neg = n_pool - n_pos

    base_correct = np.empty(n_pool, dtype=np.int8)
    hasher = hashlib.sha256()
    base_tp = base_fp = base_fn = base_tn = 0

    idx = 0
    per_pos = n_pos // len(pos_gens)
    for g_i, (kind, fn) in enumerate(pos_gens):
        count = per_pos + (n_pos - per_pos * len(pos_gens) if g_i == len(pos_gens) - 1 else 0)
        for _ in range(count):
            text = f"[id={idx:06d}] {fn(rng)}"
            hasher.update(b"1|")
            hasher.update(kind.encode("ascii"))
            hasher.update(b"|")
            hasher.update(text.encode("utf-8"))
            hasher.update(b"\n")
            b_pred = st.baseline_detector(text)
            base_correct[idx] = 1 if b_pred else 0
            if b_pred:
                base_tp += 1
            else:
                base_fn += 1
            idx += 1

    per_neg = n_neg // len(neg_gens)
    for g_i, (kind, fn) in enumerate(neg_gens):
        count = per_neg + (n_neg - per_neg * len(neg_gens) if g_i == len(neg_gens) - 1 else 0)
        for _ in range(count):
            text = f"[id={idx:06d}] {fn(rng)}"
            hasher.update(b"0|")
            hasher.update(kind.encode("ascii"))
            hasher.update(b"|")
            hasher.update(text.encode("utf-8"))
            hasher.update(b"\n")
            b_pred = st.baseline_detector(text)
            base_correct[idx] = 1 if (not b_pred) else 0
            if b_pred:
                base_fp += 1
            else:
                base_tn += 1
            idx += 1

    total = base_tp + base_fp + base_fn + base_tn
    acc = (base_tp + base_tn) / total
    prec = base_tp / (base_tp + base_fp) if (base_tp + base_fp) else 0.0
    rec = base_tp / (base_tp + base_fn) if (base_tp + base_fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    return {
        "n_pool": n_pool,
        "seed": seed,
        "pool_sha256": hasher.hexdigest(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "real_detectors": {
            "secret_task_baseline": {
                "n": total,
                "tp": base_tp, "fp": base_fp, "fn": base_fn, "tn": base_tn,
                "accuracy": round(acc, 6),
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1": round(f1, 6),
            }
        },
        "base_correct": base_correct,
    }


def make_calibrated_pool_pair(
    rng: np.random.Generator,
    n_pool: int,
    inc_acc: float,
    true_gain: float,
    discordant_rate: float = 0.30,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct exact int8[n_pool] outcome vectors with exact population ground truth."""
    n_inc_right = int(round(n_pool * inc_acc))
    n_inc_wrong = n_pool - n_inc_right
    p_win = (discordant_rate + true_gain) / 2.0
    p_loss = (discordant_rate - true_gain) / 2.0
    n_win = int(round(n_pool * p_win))
    n_loss = int(round(n_pool * p_loss))
    if n_win > n_inc_wrong or n_loss > n_inc_right or n_win < 0 or n_loss < 0:
        raise ValueError(f"Impossible probabilities: inc={inc_acc}, gain={true_gain}, disc={discordant_rate}")

    inc = np.zeros(n_pool, dtype=np.int8)
    inc[:n_inc_right] = 1
    cand = inc.copy()
    cand[:n_loss] = 0
    cand[n_inc_right:n_inc_right + n_win] = 1

    perm = rng.permutation(n_pool)
    return inc[perm], cand[perm]


def make_clustered_pool(
    rng: np.random.Generator,
    n_clusters: int = 40_000,
    cluster_size: int = 5,
    true_gain: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """40,000 clusters x 5 items = 200,000 items with empirical ICC = 0.50 and exact population diff."""
    if cluster_size != 5:
        raise ValueError("cluster_size must be 5")
    inc = np.zeros((n_clusters, cluster_size), dtype=np.int8)
    cand = np.zeros((n_clusters, cluster_size), dtype=np.int8)

    delta_q = true_gain / 1.20
    q_pos = 0.25 + delta_q
    q_neg = 0.25 - delta_q
    if q_pos < 0.0 or q_neg < 0.0 or q_pos + q_neg > 0.70:
        raise ValueError(f"Unsupported clustered true_gain={true_gain}")

    n_pos = int(round(n_clusters * q_pos))
    n_neg = int(round(n_clusters * q_neg))
    n_neut = n_clusters - n_pos - n_neg
    target_ones = int(round(0.80 * n_clusters * cluster_size))
    n_neut_5 = max(0, min(n_neut, target_ones - (2 * n_pos + 5 * n_neg + 4 * n_neut)))

    inc[:n_pos, :2] = 1
    cand[:n_pos, :] = 1
    inc[n_pos:n_pos + n_neg, :] = 1
    cand[n_pos:n_pos + n_neg, :2] = 1

    s0 = n_pos + n_neg
    inc[s0:s0 + n_neut_5, :] = 1
    cand[s0:s0 + n_neut_5, :] = 1
    inc[s0 + n_neut_5:, :4] = 1
    cand[s0 + n_neut_5:, :4] = 1

    for c in range(n_clusters):
        p = rng.permutation(cluster_size)
        inc[c] = inc[c, p]
        cand[c] = cand[c, p]
    cperm = rng.permutation(n_clusters)
    inc = inc[cperm]
    cand = cand[cperm]

    diff = (cand - inc).astype(np.float64)
    grand = diff.mean()
    c_means = diff.mean(axis=1)
    ms_between = cluster_size * np.sum((c_means - grand) ** 2) / (n_clusters - 1)
    ms_within = np.sum((diff - c_means[:, None]) ** 2) / (n_clusters * (cluster_size - 1))
    icc = float((ms_between - ms_within) / (ms_between + (cluster_size - 1) * ms_within))
    return inc, cand, icc


def make_drift_null_pool(
    rng: np.random.Generator,
    n_strata: int = 10,
    stratum_size: int = 20_000,
    p_start: float = 0.74,
    p_end: float = 0.86,
    discordant_rate: float = 0.24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """200,000-item stratified pool (10 strata x 20,000) drifting 0.74 -> 0.86 with exact 0.0000 diff per stratum."""
    probs = np.linspace(p_start, p_end, n_strata)
    inc = np.empty((n_strata, stratum_size), dtype=np.int8)
    cand = np.empty((n_strata, stratum_size), dtype=np.int8)
    for s, p in enumerate(probs):
        inc[s], cand[s] = make_calibrated_pool_pair(rng, stratum_size, float(p), 0.0, discordant_rate)
    return inc, cand, probs


def _precompute_ternary_min_wins(n_units: int, log_thresh: float, lambdas: np.ndarray) -> np.ndarray:
    """Exact integer crossing boundary min_cw[cl] for ternary D_t in {-1, 0, +1}.

    Because 0 < lambda_j < 1 for all j, E(cw, cl) is strictly increasing in cw and strictly
    decreasing in cl. Therefore log(E(cw, cl)) >= log_thresh iff cw >= min_cw[cl] at every step.
    """
    log_pos = np.log1p(lambdas)
    log_neg = np.log1p(-lambdas)
    log_w = -math.log(len(lambdas))
    min_cw = np.full(n_units + 1, n_units + 1, dtype=np.int32)
    cw = 0
    for cl in range(n_units + 1):
        max_cw = n_units - cl
        while cw <= max_cw:
            lw = cw * log_pos + cl * log_neg
            m = float(np.max(lw))
            log_e = m + math.log(float(np.sum(np.exp(lw - m)))) + log_w
            if log_e >= log_thresh:
                min_cw[cl] = cw
                break
            cw += 1
        if cw > max_cw:
            break
    return min_cw


def vectorized_evalue_crossed(
    diffs: np.ndarray,
    log_thresh: float,
    lambdas: np.ndarray,
    discrete_ternary: bool = False,
) -> np.ndarray:
    """Exact step-by-step vectorized streaming max E_m >= exp(log_thresh) over (batch, n_units)."""
    B, n_units = diffs.shape
    M = len(lambdas)
    log_w = -math.log(M)
    crossed = np.zeros(B, dtype=bool)
    if discrete_ternary:
        min_cw = _precompute_ternary_min_wins(n_units, log_thresh, lambdas)
        d_int = diffs.astype(np.int8)
        chunk = max(1, min(B, 4_000_000 // max(1, n_units)))
        for start in range(0, B, chunk):
            end = min(B, start + chunk)
            sub = d_int[start:end]
            cw = np.cumsum(sub == 1, axis=1, dtype=np.int32)
            cl = np.cumsum(sub == -1, axis=1, dtype=np.int32)
            crossed[start:end] = np.any(cw >= min_cw[cl], axis=1)
        return crossed

    chunk = max(1, min(B, 2_000_000 // max(1, n_units * M)))
    for start in range(0, B, chunk):
        end = min(B, start + chunk)
        sub = diffs[start:end]
        lw = np.cumsum(np.log1p(sub[:, :, None] * lambdas[None, None, :]), axis=1)
        m_max = np.max(lw, axis=2)
        log_e = m_max + np.log(np.sum(np.exp(lw - m_max[:, :, None]), axis=2)) + log_w
        crossed[start:end] = np.max(log_e, axis=1) >= log_thresh
    return crossed


def verify_vectorized_matches_gate() -> None:
    """Direct parity test: vectorized_evalue_crossed() == betting_evalue_path() on continuous, ternary & mid-peak paths."""
    rng = np.random.default_rng(777)
    lambdas = np.array([(j + 0.5) / GRID_SIZE for j in range(GRID_SIZE)], dtype=np.float64)
    thresh = 25.0
    log_thresh = math.log(thresh)

    cont_batch = rng.uniform(-1.0, 1.0, size=(25, 80))
    vec_cont = vectorized_evalue_crossed(cont_batch, log_thresh, lambdas, discrete_ternary=False)
    for i in range(25):
        py_res = betting_evalue_path(cont_batch[i].tolist(), threshold=thresh, grid_size=GRID_SIZE)
        assert bool(vec_cont[i]) == (py_res["crossed_at_step"] is not None), (i, vec_cont[i], py_res)

    tern_batch = rng.choice(np.array([-1.0, 0.0, 1.0]), size=(25, 400), p=[0.15, 0.70, 0.15])
    tern_batch[0, :] = 0.0
    tern_batch[0, :15] = 1.0
    tern_batch[0, 15:40] = -1.0
    vec_tern = vectorized_evalue_crossed(tern_batch, log_thresh, lambdas, discrete_ternary=True)
    for i in range(25):
        py_res = betting_evalue_path(tern_batch[i].tolist(), threshold=thresh, grid_size=GRID_SIZE)
        assert bool(vec_tern[i]) == (py_res["crossed_at_step"] is not None), (i, vec_tern[i], py_res)
    assert bool(vec_tern[0]) is True


def run_continuous_sanity(rng: np.random.Generator, n_series: int = 4000) -> dict[str, Any]:
    """Simulator sanity check: continuous Gaussian null draws give P(any draw > baseline) = 1 - 1/T."""
    res = {}
    for T in (8, 50):
        draws = rng.standard_normal(size=(n_series, T))
        false_rec = np.any(draws[:, 1:] > draws[:, :1], axis=1)
        rate = float(np.mean(false_rec))
        theory = 1.0 - 1.0 / T
        lo, hi = wilson_ci95(int(np.sum(false_rec)), n_series)
        res[f"T={T}"] = {
            "n_series": n_series,
            "total_draws_incl_baseline": T,
            "empirical_false_record_rate": round(rate, 4),
            "theoretical_1_minus_1_over_T": round(theory, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "within_2pp": abs(rate - theory) <= 0.02,
        }
    return res


def run_scenario(
    name: str,
    rng: np.random.Generator,
    inc_pool: np.ndarray,
    cand_pool: np.ndarray,
    n_items: int,
    n_series: int = N_SERIES,
    T: int = T_ATTEMPTS,
    clustered: bool = False,
    cluster_size: int = 5,
    drift_strata: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    include_fixed_horizon_k1: bool = False,
    include_fixed_horizon_k50: bool = False,
) -> dict[str, Any]:
    """Run one scenario across all 7 arms on exact 200,000-item ground truth."""
    lambdas = np.array([(j + 0.5) / GRID_SIZE for j in range(GRID_SIZE)], dtype=np.float64)
    crit_05 = precompute_binom_crit(n_items, ALPHA)
    crit_bonf8 = precompute_binom_crit(n_items, ALPHA / 8.0)

    arm_names = [
        "record_rule",
        "fixed_margin",
        "unpaired_z",
        "mcnemar_uncorrected",
        "bonferroni_8",
        "ladder_variant",
        "evalue_gate",
    ]
    promoted_ever = {a: np.zeros(n_series, dtype=bool) for a in arm_names}
    promoted_by_8 = {a: np.zeros(n_series, dtype=bool) for a in arm_names}
    first_promo_k = {a: np.full(n_series, -1, dtype=np.int32) for a in arm_names}
    promo_count = {a: np.zeros(n_series, dtype=np.int32) for a in arm_names}

    if clustered:
        n_cl_pool = inc_pool.shape[0]
        n_cl_draw = n_items // cluster_size
        init_idx = rng.integers(0, n_cl_pool, size=(n_series, n_cl_draw))
        init_acc = inc_pool[init_idx].mean(axis=(1, 2))
    elif drift_strata is not None:
        d_inc, d_cand, d_probs = drift_strata
        n_strata, stratum_size = d_inc.shape
        init_idx = rng.integers(0, stratum_size, size=(n_series, n_items))
        init_acc = d_inc[0][init_idx].mean(axis=1)
    else:
        n_pool = len(inc_pool)
        init_idx = rng.integers(0, n_pool, size=(n_series, n_items))
        init_acc = inc_pool[init_idx].mean(axis=1)

    rec_best = init_acc.copy()
    ladder_eta = 1.0 / math.sqrt(n_items)
    ladder_best = np.floor(init_acc / ladder_eta + 0.5) * ladder_eta

    fh_k1_promos = 0
    fh_k50_promos = 0
    evalue_k1_promos = 0
    evalue_k50_promos = 0
    crit_k1 = precompute_binom_crit(n_items, alpha_for_attempt(1, ALPHA)) if include_fixed_horizon_k1 else None
    crit_k50 = precompute_binom_crit(n_items, alpha_for_attempt(T, ALPHA)) if include_fixed_horizon_k50 else None

    for k in range(1, T + 1):
        if clustered:
            c_idx = rng.integers(0, n_cl_pool, size=(n_series, n_cl_draw))
            inc_s = inc_pool[c_idx]
            cand_s = cand_pool[c_idx]
            diff_items = (cand_s - inc_s).reshape(n_series, n_items)
            unit_diffs = (cand_s - inc_s).mean(axis=2)
            inc_acc_k = inc_s.mean(axis=(1, 2))
            cand_acc_k = cand_s.mean(axis=(1, 2))
        elif drift_strata is not None:
            s_idx = min(n_strata - 1, int((k - 1) * n_strata // T))
            idx = rng.integers(0, stratum_size, size=(n_series, n_items))
            inc_s = d_inc[s_idx][idx]
            cand_s = d_cand[s_idx][idx]
            diff_items = cand_s - inc_s
            unit_diffs = diff_items.astype(np.float64)
            inc_acc_k = inc_s.mean(axis=1)
            cand_acc_k = cand_s.mean(axis=1)
        else:
            idx = rng.integers(0, len(inc_pool), size=(n_series, n_items))
            inc_s = inc_pool[idx]
            cand_s = cand_pool[idx]
            diff_items = cand_s - inc_s
            unit_diffs = diff_items.astype(np.float64)
            inc_acc_k = inc_s.mean(axis=1)
            cand_acc_k = cand_s.mean(axis=1)

        n_win = np.sum(diff_items == 1, axis=1, dtype=np.int32)
        n_loss = np.sum(diff_items == -1, axis=1, dtype=np.int32)
        n_disc = n_win + n_loss

        hit_rec = cand_acc_k > rec_best
        rec_best = np.where(hit_rec, cand_acc_k, rec_best)

        hit_margin = 100 * (n_win - n_loss) >= 2 * n_items

        p_pool = 0.5 * (inc_acc_k + cand_acc_k)
        se = np.sqrt(np.maximum(2.0 * p_pool * (1.0 - p_pool) / n_items, 1e-12))
        z = (cand_acc_k - inc_acc_k) / se
        hit_z = z >= 1.6448536269514722

        hit_mc = n_win >= crit_05[n_disc]
        hit_b8 = n_win >= crit_bonf8[n_disc]

        hit_lad = cand_acc_k > (ladder_best + ladder_eta)
        ladder_best = np.where(hit_lad, np.floor(cand_acc_k / ladder_eta + 0.5) * ladder_eta, ladder_best)

        alpha_k = alpha_for_attempt(k, ALPHA)
        hit_ev = vectorized_evalue_crossed(
            unit_diffs, math.log(1.0 / alpha_k), lambdas,
            discrete_ternary=(not clustered),
        )

        if k == 1 and crit_k1 is not None:
            fh_k1_promos = int(np.sum(n_win >= crit_k1[n_disc]))
            evalue_k1_promos = int(np.sum(hit_ev))
        if k == T and crit_k50 is not None:
            fh_k50_promos = int(np.sum(n_win >= crit_k50[n_disc]))
            evalue_k50_promos = int(np.sum(hit_ev))

        hits = {
            "record_rule": hit_rec,
            "fixed_margin": hit_margin,
            "unpaired_z": hit_z,
            "mcnemar_uncorrected": hit_mc,
            "bonferroni_8": hit_b8,
            "ladder_variant": hit_lad,
            "evalue_gate": hit_ev,
        }
        for a, h in hits.items():
            newly = h & (~promoted_ever[a])
            first_promo_k[a] = np.where(newly, k, first_promo_k[a])
            promoted_ever[a] |= h
            promo_count[a] += h.astype(np.int32)
            if k <= 8:
                promoted_by_8[a] |= h

    if drift_strata is not None:
        true_inc = float(drift_strata[0].mean())
        true_cand = float(drift_strata[1].mean())
    else:
        true_inc = float(inc_pool.mean())
        true_cand = float(cand_pool.mean())
    true_diff = true_cand - true_inc

    arms_out: dict[str, Any] = {}
    for a in arm_names:
        k_ever = int(np.sum(promoted_ever[a]))
        lo, hi = wilson_ci95(k_ever, n_series)
        k_8 = int(np.sum(promoted_by_8[a]))
        lo8, hi8 = wilson_ci95(k_8, n_series)
        prom_ks = first_promo_k[a][first_promo_k[a] > 0]
        med_k = float(np.median(prom_ks)) if len(prom_ks) else None
        final_true = np.where(promoted_ever[a], true_cand, true_inc)
        items_until_decision = np.where(first_promo_k[a] > 0, first_promo_k[a] * n_items, T * n_items)
        arms_out[a] = {
            "promo_rate_T50": round(k_ever / n_series, 4),
            "promo_count_T50": k_ever,
            "ci95_T50": [round(lo, 4), round(hi, 4)],
            "promo_rate_T8": round(k_8 / n_series, 4),
            "ci95_T8": [round(lo8, 4), round(hi8, 4)],
            "median_first_promo_attempt": med_k,
            "mean_promos_per_series": round(float(np.mean(promo_count[a])), 3),
            "mean_final_true_acc": round(float(np.mean(final_true)), 6),
            "mean_items_until_first_promo_or_end": round(float(np.mean(items_until_decision)), 1),
        }

    apparent_gain_rec = float(np.mean(rec_best - init_acc))
    over_truth_rec = float(np.mean(rec_best - true_inc))
    result: dict[str, Any] = {
        "scenario": name,
        "n_items_per_attempt": n_items,
        "n_series": n_series,
        "T_attempts": T,
        "clustered": clustered,
        "true_incumbent_acc": round(true_inc, 6),
        "true_candidate_acc": round(true_cand, 6),
        "true_diff": round(true_diff, 6),
        "record_rule_mean_apparent_gain_pp": round(apparent_gain_rec * 100.0, 2),
        "record_rule_mean_over_truth_pp": round(over_truth_rec * 100.0, 2),
        "arms": arms_out,
    }
    if include_fixed_horizon_k1:
        result["power_vs_fixed_horizon_mcnemar_k1"] = {
            "evalue_gate_power": round(evalue_k1_promos / n_series, 4),
            "fixed_horizon_mcnemar_power": round(fh_k1_promos / n_series, 4),
            "ratio": round((evalue_k1_promos / max(1, fh_k1_promos)), 4),
        }
    if include_fixed_horizon_k50:
        result["power_vs_fixed_horizon_mcnemar_k50"] = {
            "evalue_gate_power": round(evalue_k50_promos / n_series, 4),
            "fixed_horizon_mcnemar_power": round(fh_k50_promos / n_series, 4),
            "ratio": round((evalue_k50_promos / max(1, fh_k50_promos)), 4),
        }
    return result


def run_benchmark(out_dir: Path, n_series: int = N_SERIES) -> dict[str, Any]:
    t0 = time.perf_counter()
    verify_vectorized_matches_gate()

    print(f"[1/4] Generating {N_POOL:,} unique synthetic items and scoring baseline detector...", flush=True)
    pool_info = build_200k_secret_pool(seed=MASTER_SEED, n_pool=N_POOL)
    print(f"      Done in {pool_info['elapsed_s']}s | sha256={pool_info['pool_sha256'][:16]}", flush=True)
    print(f"      Real detectors: {pool_info['real_detectors']}", flush=True)

    rng = np.random.default_rng(MASTER_SEED)
    print("[2/4] Continuous simulator sanity check (1 - 1/T)...", flush=True)
    sanity = run_continuous_sanity(rng, n_series=4000)

    print(f"[3/4] Running calibrated 200k-pool scenarios ({n_series} series x {T_ATTEMPTS} attempts x 7 arms, peek_every=1)...", flush=True)
    scenarios: dict[str, Any] = {}

    inc, cand = make_calibrated_pool_pair(rng, N_POOL, 0.80, 0.00, 0.30)
    scenarios["S1_null_200"] = run_scenario("S1_null_200", rng, inc, cand, n_items=200, n_series=n_series)
    print(f"      S1_null_200 done ({time.perf_counter()-t0:.1f}s)", flush=True)

    inc2, cand2 = make_calibrated_pool_pair(rng, N_POOL, 0.80, 0.02, 0.30)
    scenarios["S2_gain_2pp_n200"] = run_scenario("S2_gain_2pp_n200", rng, inc2, cand2, n_items=200, n_series=n_series)
    scenarios["S2_gain_2pp_n2800"] = run_scenario(
        "S2_gain_2pp_n2800", rng, inc2, cand2, n_items=2800, n_series=n_series,
        include_fixed_horizon_k1=True, include_fixed_horizon_k50=True,
    )
    print(f"      S2_gain_2pp (n=200 & n=2800) done ({time.perf_counter()-t0:.1f}s)", flush=True)

    inc5, cand5 = make_calibrated_pool_pair(rng, N_POOL, 0.80, 0.05, 0.30)
    scenarios["S3_gain_5pp_n200"] = run_scenario("S3_gain_5pp_n200", rng, inc5, cand5, n_items=200, n_series=n_series)
    scenarios["S3_gain_5pp_n2800"] = run_scenario(
        "S3_gain_5pp_n2800", rng, inc5, cand5, n_items=2800, n_series=n_series,
        include_fixed_horizon_k1=True, include_fixed_horizon_k50=True,
    )
    print(f"      S3_gain_5pp (n=200 & n=2800) done ({time.perf_counter()-t0:.1f}s)", flush=True)

    inc10, cand10 = make_calibrated_pool_pair(rng, N_POOL, 0.80, 0.10, 0.30)
    scenarios["S4_gain_10pp_n200"] = run_scenario("S4_gain_10pp_n200", rng, inc10, cand10, n_items=200, n_series=n_series)
    scenarios["S4_gain_10pp_n800"] = run_scenario(
        "S4_gain_10pp_n800", rng, inc10, cand10, n_items=800, n_series=n_series,
        include_fixed_horizon_k1=True, include_fixed_horizon_k50=True,
    )
    print(f"      S4_gain_10pp (n=200 & n=800) done ({time.perf_counter()-t0:.1f}s)", flush=True)

    inc_r, cand_r = make_calibrated_pool_pair(rng, N_POOL, 0.80, -0.05, 0.30)
    scenarios["S5_regression_minus_5pp"] = run_scenario(
        "S5_regression_minus_5pp", rng, inc_r, cand_r, n_items=200, n_series=n_series
    )
    print(f"      S5_regression done ({time.perf_counter()-t0:.1f}s)", flush=True)

    inc_cl, cand_cl, icc_null = make_clustered_pool(rng, n_clusters=40_000, cluster_size=5, true_gain=0.0)
    s6a = run_scenario(
        "S6a_clustered_null", rng, inc_cl, cand_cl, n_items=500, n_series=n_series,
        clustered=True, cluster_size=5,
    )
    s6a["empirical_icc"] = round(icc_null, 4)
    s6a["n_clusters_per_attempt"] = 100
    scenarios["S6a_clustered_null"] = s6a

    inc_clg, cand_clg, icc_gain = make_clustered_pool(rng, n_clusters=40_000, cluster_size=5, true_gain=0.06)
    s6b = run_scenario(
        "S6b_clustered_gain_6pp", rng, inc_clg, cand_clg, n_items=500, n_series=n_series,
        clustered=True, cluster_size=5,
    )
    s6b["empirical_icc"] = round(icc_gain, 4)
    s6b["n_clusters_per_attempt"] = 100
    scenarios["S6b_clustered_gain_6pp"] = s6b

    inc_cl12, cand_cl12, icc_g12 = make_clustered_pool(rng, n_clusters=40_000, cluster_size=5, true_gain=0.12)
    s6c = run_scenario(
        "S6c_clustered_gain_12pp", rng, inc_cl12, cand_cl12, n_items=500, n_series=n_series,
        clustered=True, cluster_size=5,
    )
    s6c["empirical_icc"] = round(icc_g12, 4)
    s6c["n_clusters_per_attempt"] = 100
    scenarios["S6c_clustered_gain_12pp"] = s6c
    print(f"      S6a/S6b/S6c clustered scenarios done ({time.perf_counter()-t0:.1f}s)", flush=True)

    drift_strata = make_drift_null_pool(rng, n_strata=10, stratum_size=20_000, p_start=0.74, p_end=0.86, discordant_rate=0.24)
    scenarios["S7_drift_null"] = run_scenario(
        "S7_drift_null", rng, inc, cand, n_items=200, n_series=n_series,
        drift_strata=drift_strata,
    )
    print(f"      S7_drift_null done ({time.perf_counter()-t0:.1f}s)", flush=True)

    print("[4/4] Evaluating pre-registered kill criteria...", flush=True)
    null_cells = ["S1_null_200", "S5_regression_minus_5pp", "S6a_clustered_null", "S7_drift_null"]
    max_ev_upper = max(scenarios[c]["arms"]["evalue_gate"]["ci95_T50"][1] for c in null_cells)
    kill1_pass = max_ev_upper <= 0.05

    p5_k1 = scenarios["S3_gain_5pp_n2800"]["power_vs_fixed_horizon_mcnemar_k1"]
    p5_k50 = scenarios["S3_gain_5pp_n2800"]["power_vs_fixed_horizon_mcnemar_k50"]
    kill2_pass = (p5_k1["ratio"] >= 0.50) and (p5_k50["ratio"] >= 0.50)

    story_cells = ["S1_null_200", "S6a_clustered_null", "S7_drift_null"]
    rec_misleads = sum(1 for c in story_cells if scenarios[c]["arms"]["record_rule"]["promo_rate_T50"] >= 0.50)
    kill3_pass = rec_misleads >= 3

    s6a_rate = scenarios["S6a_clustered_null"]["arms"]["evalue_gate"]["promo_rate_T50"]
    s6b_rate = scenarios["S6b_clustered_gain_6pp"]["arms"]["evalue_gate"]["promo_rate_T50"]
    s6c_rate = scenarios["S6c_clustered_gain_12pp"]["arms"]["evalue_gate"]["promo_rate_T50"]
    clustered_power_ok = (s6b_rate > max(0.10, 5.0 * s6a_rate)) and (s6c_rate >= 0.80)

    report = {
        "benchmark": "anti_self_deception_gate_200k",
        "master_seed": MASTER_SEED,
        "alpha": ALPHA,
        "n_pool": N_POOL,
        "pool_sha256": pool_info["pool_sha256"],
        "n_series_per_cell": n_series,
        "T_attempts": T_ATTEMPTS,
        "grid_size": GRID_SIZE,
        "peek_every": 1,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "real_detectors_200k": pool_info["real_detectors"],
        "continuous_sanity_check": sanity,
        "scenarios": scenarios,
        "kill_criteria": {
            "kill_1_fwer_upper_ci_le_5pct": {
                "passed": kill1_pass,
                "max_evalue_gate_ci95_upper_across_nulls": round(max_ev_upper, 4),
                "checked_cells": null_cells,
            },
            "kill_2_power_5pp_ge_half_fixed_horizon_mcnemar": {
                "passed": kill2_pass,
                "attempt_1": p5_k1,
                "attempt_50": p5_k50,
            },
            "kill_3_record_rule_misleads_ge_50pct_in_3_cells": {
                "passed": kill3_pass,
                "cells_above_50pct": rec_misleads,
                "checked_cells": story_cells,
            },
            "clustered_non_trivial_power_check": {
                "passed": clustered_power_ok,
                "S6a_clustered_null_promo_rate": s6a_rate,
                "S6b_clustered_gain_6pp_promo_rate": s6b_rate,
                "S6c_clustered_gain_12pp_promo_rate": s6c_rate,
            },
            "all_passed": kill1_pass and kill2_pass and kill3_pass and clustered_power_ok,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 200,000-Item Exact-Truth Promotion Gate Benchmark",
        "",
        f"- Master seed: `{report['master_seed']}` | Pool: `{report['n_pool']:,}` unique items | SHA-256: `{report['pool_sha256'][:16]}`",
        f"- Series per cell: `{report['n_series_per_cell']:,}` | Attempts per series: `T={report['T_attempts']}` | Alpha: `{report['alpha']}` | Exact step-by-step (`peek_every={report['peek_every']}`)",
        f"- Runtime: `{report['total_elapsed_s']}s`",
        "",
        "## 1. Real Baseline Detector Scored Once on 200,000 Synthetic Items",
        "",
        "| Detector | Accuracy | Precision | Recall | F1 | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in report["real_detectors_200k"].items():
        lines.append(
            f"| `{name}` | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['fp']} | {m['fn']} |"
        )

    lines += [
        "",
        "## 2. Continuous Simulator Sanity Check (`1 - 1/T`)",
        "",
    ]
    for k, v in report["continuous_sanity_check"].items():
        lines.append(
            f"- `{k}`: empirical `{v['empirical_false_record_rate']:.4f}` vs theory `{v['theoretical_1_minus_1_over_T']:.4f}` "
            f"(CI95 `{v['ci95']}`, within_2pp=`{v['within_2pp']}`)"
        )

    lines += [
        "",
        f"## 3. Lifetime Promotion Rates across 7 Arms (`T={report['T_attempts']}` attempts, `{report['n_series_per_cell']:,}` series/cell)",
        "",
        "Note: Scenarios `S1` through `S7` draw finite samples from calibrated 200,000-item exact-truth binary outcome pools (separate from the Section 1 real-detector baseline scoring). `bonferroni_8` is calibrated for at most 8 unclustered tests; `T=50` demonstrates fixed-K failure under continued peeking, and `S6a` demonstrates unclustered-test failure under clustering. `ladder_variant` applies Blum & Hardt (2015) nearest-multiple rounding on fresh per-attempt samples.",
        "",
        "| Scenario (n/attempt) | True diff | Record rule | Fixed +2pp | Unpaired z | McNemar | Bonf-8 (T=8 / T=50) | Ladder variant | **E-value Gate** (CI95 upper) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sc_name, sc in report["scenarios"].items():
        a = sc["arms"]
        lines.append(
            f"| `{sc_name}` ({sc['n_items_per_attempt']}) | {sc['true_diff']:+.3f} "
            f"| {a['record_rule']['promo_rate_T50']*100:.1f}% "
            f"| {a['fixed_margin']['promo_rate_T50']*100:.1f}% "
            f"| {a['unpaired_z']['promo_rate_T50']*100:.1f}% "
            f"| {a['mcnemar_uncorrected']['promo_rate_T50']*100:.1f}% "
            f"| {a['bonferroni_8']['promo_rate_T8']*100:.1f}% / {a['bonferroni_8']['promo_rate_T50']*100:.1f}% "
            f"| {a['ladder_variant']['promo_rate_T50']*100:.1f}% "
            f"| **{a['evalue_gate']['promo_rate_T50']*100:.2f}%** ({a['evalue_gate']['ci95_T50'][1]*100:.2f}%) |"
        )

    lines += [
        "",
        "## 4. Secondary Metrics (`record_rule` vs `evalue_gate`)",
        "",
        "| Scenario | Record final true acc | E-value final true acc | E-value median 1st promo | E-value mean items used |",
        "|---|---:|---:|---:|---:|",
    ]
    for sc_name, sc in report["scenarios"].items():
        r_a = sc["arms"]["record_rule"]
        e_a = sc["arms"]["evalue_gate"]
        med = f"{e_a['median_first_promo_attempt']:.1f}" if e_a["median_first_promo_attempt"] is not None else "-"
        lines.append(
            f"| `{sc_name}` | {r_a['mean_final_true_acc']:.4f} | {e_a['mean_final_true_acc']:.4f} | {med} | {e_a['mean_items_until_first_promo_or_end']:.0f} |"
        )

    s1 = report["scenarios"]["S1_null_200"]
    s6a = report["scenarios"]["S6a_clustered_null"]
    s6b = report["scenarios"]["S6b_clustered_gain_6pp"]
    s6c = report["scenarios"]["S6c_clustered_gain_12pp"]
    s7 = report["scenarios"]["S7_drift_null"]
    kc = report["kill_criteria"]
    lines += [
        "",
        "## 5. Headline Findings & Kill Criteria",
        "",
        f"- **Null taboo (`S1_null_200`, 0.0 pp true gain, 50 attempts x 200 items):** `record_rule` falsely promoted in **{s1['arms']['record_rule']['promo_rate_T50']*100:.1f}%** of series with an average fake apparent gain of **+{s1['record_rule_mean_apparent_gain_pp']:.2f} pp** (+{s1['record_rule_mean_over_truth_pp']:.2f} pp over true population accuracy). `evalue_gate` stayed at **{s1['arms']['evalue_gate']['promo_rate_T50']*100:.2f}%** (95% upper CI `{s1['arms']['evalue_gate']['ci95_T50'][1]*100:.2f}%`).",
        f"- **Clustered null & power (`S6a`/`S6b`/`S6c`, 100 clusters x 5 items = 500 items, empirical ICC `{s6a['empirical_icc']}`):** unclustered `mcnemar_uncorrected` blew up to **{s6a['arms']['mcnemar_uncorrected']['promo_rate_T50']*100:.1f}%** on null, while cluster-aware `evalue_gate` stayed at **{s6a['arms']['evalue_gate']['promo_rate_T50']*100:.2f}%** (upper CI `{s6a['arms']['evalue_gate']['ci95_T50'][1]*100:.2f}%`) on null AND achieved **{s6b['arms']['evalue_gate']['promo_rate_T50']*100:.2f}%** on `+6.0 pp` and **{s6c['arms']['evalue_gate']['promo_rate_T50']*100:.2f}%** on `+12.0 pp` clustered gain.",
        f"- **Drift null (`S7_drift_null`, 200k stratified pool shifting 0.74 -> 0.86, exact 0.0000 diff per stratum):** `record_rule` falsely promoted in **{s7['arms']['record_rule']['promo_rate_T50']*100:.1f}%** and `ladder_variant` in **{s7['arms']['ladder_variant']['promo_rate_T50']*100:.1f}%**; paired `evalue_gate` stayed at **{s7['arms']['evalue_gate']['promo_rate_T50']*100:.2f}%**.",
        f"- **Kill-1 (FWER <= 5.0%):** `{kc['kill_1_fwer_upper_ci_le_5pct']}`",
        f"- **Kill-2 (Power at +5 pp >= 50% of fixed-horizon McNemar at alpha_k):** `{kc['kill_2_power_5pp_ge_half_fixed_horizon_mcnemar']}`",
        f"- **Kill-3 (Record rule misleads >= 50% in >= 3 cells):** `{kc['kill_3_record_rule_misleads_ge_50pct_in_3_cells']}`",
        f"- **Clustered power sanity (`S6b` > 5x null & `S6c` >= 80%):** `{kc['clustered_non_trivial_power_check']}`",
        f"- **ALL KILL CRITERIA PASSED:** `{kc['all_passed']}`",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="200,000-item Promotion Gate Benchmark")
    ap.add_argument("--out", default="benchmark_output", help="output directory")
    ap.add_argument("--series", type=int, default=N_SERIES, help="number of simulated series per cell")
    ap.add_argument(
        "--enforce-kill-criteria",
        action="store_true",
        help="exit with code 1 if any pre-registered kill criterion fails",
    )
    args = ap.parse_args(argv)
    report = run_benchmark(Path(args.out), n_series=args.series)
    print(render_markdown(report))
    if (args.enforce_kill_criteria or args.series >= 2000) and not report["kill_criteria"]["all_passed"]:
        print("ERROR: One or more kill criteria FAILED.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
