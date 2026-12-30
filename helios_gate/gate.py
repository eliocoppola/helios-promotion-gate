"""Anytime-valid sequential betting e-value promotion gate with on-disk test-set lock.

Statistical guarantee (Ville's inequality + union bound):
  D_t = (candidate_correct - incumbent_correct), averaged per independent unit (item or cluster) in [-1, 1].
  E_n = mean over lambda in (0, 1) of prod_{t=1..n} (1 + lambda * D_t).
  Promote attempt k iff max_{m <= n} E_m >= 1 / alpha_k, where alpha_k = 6 * alpha / (pi^2 * k^2).

Because any finite convex mixture of (1 + lambda_j * D_t) is an exact nonnegative supermartingale
under H0 (E[D_t | F_{t-1}] <= 0) and sum_{k=1..inf} alpha_k = alpha, lifetime family-wise false
promotions remain <= alpha across unlimited attempts and optional stopping, provided each attempt
evaluates genuinely unseen units whose ordering is independent of outcomes.

Operational invariants enforced by this gate:
  1. Single transactional source of truth: dossier.jsonl is authoritative; deleting gate_state.json
     cannot reset the error budget or test-set lock, and crashes between log and state reconcile forward.
  2. Candidate and incumbent hashes are committed before drawing eval_seed; a stale candidate cannot
     overwrite a newer promoted incumbent.
  3. After diffs arrive in evaluate_attempt(), a fresh post-submission order_seed is drawn via CSPRNG
     (and logged alongside diffs_sha256) to permute evaluation units, preventing even a caller who knows
     eval_seed from pre-inverting the shuffle to inflate the running maximum.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import secrets
from pathlib import Path
from typing import Any, Sequence

from .dossier import Dossier, canonical_json, _file_lock


class GateViolationError(RuntimeError):
    """Fail-closed error raised on test-set lock, pre-commit, incumbent, or chain violations."""


def alpha_for_attempt(attempt_k: int, alpha: float = 0.05) -> float:
    """Basel-series error budget per attempt: sum_{k=1..inf} alpha_k = alpha."""
    if not isinstance(attempt_k, int) or isinstance(attempt_k, bool) or attempt_k < 1:
        raise ValueError("attempt_k must be an integer >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly between 0 and 1")
    return 6.0 * alpha / (math.pi * math.pi * attempt_k * attempt_k)


def _lambda_grid(grid_size: int = 200) -> list[float]:
    if grid_size < 8:
        raise ValueError("grid_size must be at least 8")
    return [(j + 0.5) / grid_size for j in range(grid_size)]


def _logsumexp(values: Sequence[float]) -> float:
    m = max(values)
    if not math.isfinite(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in values))


def _normalize_hash(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise GateViolationError(f"{label} must be a string")
    norm = value.strip().lower()
    if len(norm) < 16 or any(ch.isspace() for ch in norm):
        raise GateViolationError(f"{label} must be a valid hash (>= 16 non-whitespace characters)")
    return norm


def aggregate_units(
    diffs: Sequence[float],
    cluster_ids: Sequence[Any] | None = None,
    *,
    canonical_cluster_order: bool = False,
) -> list[float]:
    """Validate paired differences in [-1, 1] and optionally compute unweighted cluster means."""
    if not diffs:
        raise GateViolationError("diffs must not be empty")
    cleaned: list[float] = []
    for idx, val in enumerate(diffs):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise GateViolationError(f"diff[{idx}] is not a finite number")
        fval = float(val)
        if not math.isfinite(fval) or not (-1.0 <= fval <= 1.0):
            raise GateViolationError(f"diff[{idx}]={fval} is outside [-1, 1]")
        cleaned.append(fval)

    if cluster_ids is None:
        return cleaned
    if len(cluster_ids) != len(cleaned):
        raise GateViolationError("cluster_ids must have the same length as diffs")

    sums: dict[Any, float] = {}
    counts: dict[Any, int] = {}
    order: list[Any] = []
    for cid, d in zip(cluster_ids, cleaned):
        if cid not in sums:
            order.append(cid)
            sums[cid] = 0.0
            counts[cid] = 0
        sums[cid] += d
        counts[cid] += 1
    if canonical_cluster_order:
        order.sort(key=lambda c: str(c))
    return [sums[cid] / counts[cid] for cid in order]


def betting_evalue_path(
    unit_diffs: Sequence[float],
    threshold: float | None = None,
    grid_size: int = 200,
) -> dict[str, Any]:
    """Compute log(E_n) and its running maximum in log-space (overflow/underflow safe)."""
    if not unit_diffs:
        raise GateViolationError("unit_diffs must not be empty")
    lambdas = _lambda_grid(grid_size)
    log_weight = -math.log(len(lambdas))
    log_wealth = [0.0] * len(lambdas)

    log_thresh = math.log(threshold) if threshold is not None else None
    log_e_max = 0.0
    max_at_step = 0
    crossed_at: int | None = None
    log_e_cur = 0.0

    for step, d_t in enumerate(unit_diffs, start=1):
        for j, lam in enumerate(lambdas):
            log_wealth[j] += math.log1p(lam * d_t)
        log_e_cur = _logsumexp(log_wealth) + log_weight
        if log_e_cur > log_e_max:
            log_e_max = log_e_cur
            max_at_step = step
        if log_thresh is not None and crossed_at is None and log_e_cur >= log_thresh:
            crossed_at = step

    e_final = math.exp(min(log_e_cur, 700.0))
    e_max = math.exp(min(log_e_max, 700.0))
    return {
        "n_units": len(unit_diffs),
        "log_e_final": round(log_e_cur, 8),
        "log_e_max": round(log_e_max, 8),
        "log_e_max_exact": log_e_max,
        "e_final": e_final,
        "e_max": e_max,
        "max_at_step": max_at_step,
        "crossed_at_step": crossed_at,
        "grid_size": grid_size,
    }


def hash_artifact(data: str | bytes | dict[str, Any]) -> str:
    if isinstance(data, bytes):
        raw = data
    elif isinstance(data, str):
        raw = data.encode("utf-8")
    else:
        raw = canonical_json(data).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _replay_dossier_state(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Deterministically reconstruct full gate state from the hash-chained dossier."""
    state: dict[str, Any] | None = None
    for row in entries:
        kind = row.get("kind")
        payload = row.get("payload")
        if not isinstance(payload, dict):
            continue
        if kind == "gate_init":
            if state is not None:
                raise GateViolationError("Duplicate gate_init record in dossier.jsonl")
            state = {
                "alpha": float(payload["alpha"]),
                "grid_size": int(payload["grid_size"]),
                "attempt_count": 0,
                "incumbent_id": str(payload["incumbent_id"]),
                "incumbent_hash": _normalize_hash(str(payload["incumbent_hash"]), "incumbent_hash"),
                "used_datasets": {},
                "pending_attempts": {},
                "history": [],
            }
        elif kind == "gate_attempt_committed":
            if state is None:
                raise GateViolationError("gate_attempt_committed before gate_init in dossier.jsonl")
            att_id = str(payload["attempt_id"])
            att_k = int(payload["attempt_k"])
            if att_k != state["attempt_count"] + 1:
                raise GateViolationError(
                    f"Non-sequential attempt_k in dossier: expected {state['attempt_count'] + 1}, got {att_k}"
                )
            state["attempt_count"] = att_k
            state["pending_attempts"][att_id] = {
                "attempt_k": att_k,
                "alpha_k": float(payload["alpha_k"]),
                "threshold": float(payload["threshold"]),
                "grid_size": int(payload.get("grid_size", state["grid_size"])),
                "candidate_id": str(payload["candidate_id"]),
                "candidate_hash": _normalize_hash(str(payload["candidate_hash"]), "candidate_hash"),
                "incumbent_id": str(payload["incumbent_id"]),
                "incumbent_hash": _normalize_hash(str(payload["incumbent_hash"]), "incumbent_hash"),
                "eval_seed": None,
                "seed_source": None,
                "commit_entry_hash": str(row.get("entry_hash", "")),
                "seed_entry_hash": None,
                "created_at": float(row.get("ts", 0.0)),
            }
        elif kind == "gate_seed_drawn":
            if state is None:
                raise GateViolationError("gate_seed_drawn before gate_init in dossier.jsonl")
            att_id = str(payload["attempt_id"])
            if att_id not in state["pending_attempts"]:
                raise GateViolationError(f"gate_seed_drawn for unknown attempt_id {att_id}")
            state["pending_attempts"][att_id]["eval_seed"] = int(payload["eval_seed"])
            state["pending_attempts"][att_id]["seed_source"] = str(payload.get("seed_source", "gate_csprng"))
            state["pending_attempts"][att_id]["seed_entry_hash"] = str(row.get("entry_hash", ""))
        elif kind == "gate_decision":
            if state is None:
                raise GateViolationError("gate_decision before gate_init in dossier.jsonl")
            att_id = str(payload["attempt_id"])
            ds_hash = _normalize_hash(str(payload["dataset_hash"]), "dataset_hash")
            state["pending_attempts"].pop(att_id, None)
            state["used_datasets"][ds_hash] = att_id
            decision = dict(payload)
            decision["decision_entry_hash"] = str(row.get("entry_hash", ""))
            decision["dossier_seq"] = int(row.get("seq", 0))
            if decision.get("promoted"):
                state["incumbent_id"] = str(decision["candidate_id"])
                state["incumbent_hash"] = _normalize_hash(str(decision["candidate_hash"]), "candidate_hash")
            state["history"].append(decision)
    return state


def _states_core_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    keys = ("alpha", "grid_size", "attempt_count", "incumbent_id", "incumbent_hash", "used_datasets")
    for k in keys:
        if a.get(k) != b.get(k):
            return False
    if len(a.get("history", [])) != len(b.get("history", [])):
        return False
    if set(a.get("pending_attempts", {}).keys()) != set(b.get("pending_attempts", {}).keys()):
        return False
    return True


def _is_valid_prefix_state(disk: dict[str, Any], entries: list[dict[str, Any]]) -> bool:
    if not entries:
        return False
    start_idx = max(1, len(entries) - 4)
    for cut in range(len(entries) - 1, start_idx - 1, -1):
        try:
            prefix_state = _replay_dossier_state(entries[:cut])
        except GateViolationError:
            continue
        if prefix_state is not None and _states_core_equal(disk, prefix_state):
            return True
    return False


class PromotionGate:
    """Persistent promotion gate backed by a single transactional hash-chained dossier."""

    def __init__(
        self,
        directory: str | Path,
        alpha: float = 0.05,
        grid_size: int = 200,
        incumbent_id: str = "baseline",
        incumbent_hash: str | None = None,
        allow_caller_seed: bool = False,
    ):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie strictly between 0 and 1")
        _lambda_grid(int(grid_size))
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dossier = Dossier(self.dir)
        self.state_path = self.dir / "gate_state.json"
        self.lock_path = self.dir / "gate.lock"
        self.alpha = float(alpha)
        self.grid_size = int(grid_size)
        self.allow_caller_seed = bool(allow_caller_seed)

        with _file_lock(self.lock_path):
            self.state = self._init_or_reconcile(incumbent_id, incumbent_hash)

    def _init_or_reconcile(self, incumbent_id: str, incumbent_hash: str | None) -> dict[str, Any]:
        ok, errs = self.dossier.verify_chain()
        if not ok:
            raise GateViolationError(f"Dossier hash chain invalid: {'; '.join(errs)}")
        entries = self.dossier.entries()
        replayed = _replay_dossier_state(entries)

        if replayed is None:
            if entries:
                raise GateViolationError("Dossier contains entries without gate_init; refusing start.")
            if self.state_path.exists():
                raise GateViolationError("gate_state.json exists while dossier.jsonl is empty.")
            inc_hash = _normalize_hash(incumbent_hash or hash_artifact(incumbent_id), "incumbent_hash")
            self.dossier.append(
                "gate_init",
                {
                    "alpha": self.alpha,
                    "grid_size": self.grid_size,
                    "incumbent_id": incumbent_id,
                    "incumbent_hash": inc_hash,
                },
            )
            state = _replay_dossier_state(self.dossier.entries())
            assert state is not None
            self.state = state
            self._save_state()
            return state

        if abs(float(replayed["alpha"]) - self.alpha) > 1e-12:
            raise GateViolationError(
                f"alpha ({self.alpha}) does not match dossier ({replayed['alpha']})"
            )
        if int(replayed["grid_size"]) != self.grid_size:
            raise GateViolationError(
                f"grid_size ({self.grid_size}) does not match dossier ({replayed['grid_size']})"
            )
        if not self.state_path.exists():
            raise GateViolationError(
                "gate_state.json is missing while dossier.jsonl already exists; "
                "call PromotionGate.recover_state() to reconstruct state safely from the dossier."
            )
        disk_state = self._load_state()
        if _states_core_equal(disk_state, replayed):
            return replayed
        if _is_valid_prefix_state(disk_state, entries):
            self.state = replayed
            self._save_state()
            return replayed
        raise GateViolationError("gate_state.json contradicts dossier.jsonl.")

    @classmethod
    def recover_state(cls, directory: str | Path) -> dict[str, Any]:
        """Reconstruct a missing gate_state.json strictly from a verified dossier.jsonl."""
        root = Path(directory)
        lock_path = root / "gate.lock"
        state_path = root / "gate_state.json"
        dossier = Dossier(root)
        with _file_lock(lock_path):
            ok, errs = dossier.verify_chain()
            if not ok:
                raise GateViolationError(f"Cannot recover from invalid hash chain: {'; '.join(errs)}")
            entries = dossier.entries()
            replayed = _replay_dossier_state(entries)
            if replayed is None:
                raise GateViolationError("No gate_init entry found in dossier.jsonl.")
            tmp = state_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(replayed, indent=2, ensure_ascii=False))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, state_path)
            return replayed

    def _load_state(self) -> dict[str, Any]:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise GateViolationError(f"Corrupt gate_state.json: {exc}") from exc
        if not isinstance(data, dict) or "attempt_count" not in data:
            raise GateViolationError("Invalid gate_state.json")
        return data

    def _sync_locked_state(self) -> dict[str, Any]:
        ok, errs = self.dossier.verify_chain()
        if not ok:
            raise GateViolationError(f"Dossier hash chain invalid: {'; '.join(errs)}")
        entries = self.dossier.entries()
        replayed = _replay_dossier_state(entries)
        if replayed is None:
            raise GateViolationError("Dossier is missing gate_init.")
        if not self.state_path.exists():
            raise GateViolationError("gate_state.json is missing; call recover_state() first.")
        disk_state = self._load_state()
        if not _states_core_equal(disk_state, replayed):
            if _is_valid_prefix_state(disk_state, entries):
                self.state = replayed
                self._save_state()
            else:
                raise GateViolationError("gate_state.json contradicts dossier.jsonl.")
        self.state = replayed
        return replayed

    def _save_state(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(self.state, indent=2, ensure_ascii=False))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.state_path)

    def begin_attempt(
        self,
        candidate_id: str,
        candidate_hash: str,
        notes: str = "",
        eval_seed: int | None = None,
    ) -> dict[str, Any]:
        """Log candidate and incumbent hashes BEFORE drawing the evaluation seed."""
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise GateViolationError("candidate_id is required")
        norm_cand_hash = _normalize_hash(candidate_hash, "candidate_hash")
        if eval_seed is not None and not self.allow_caller_seed:
            raise GateViolationError(
                "Caller-supplied eval_seed is disabled (set allow_caller_seed=True only for deterministic tests)."
            )

        with _file_lock(self.lock_path):
            state = self._sync_locked_state()
            attempt_k = int(state["attempt_count"]) + 1
            alpha_k = alpha_for_attempt(attempt_k, self.alpha)
            threshold = 1.0 / alpha_k
            attempt_id = f"att-{attempt_k:06d}-{secrets.token_hex(4)}"

            commit_rec = self.dossier.append(
                "gate_attempt_committed",
                {
                    "attempt_id": attempt_id,
                    "attempt_k": attempt_k,
                    "alpha_k": alpha_k,
                    "threshold": threshold,
                    "grid_size": self.grid_size,
                    "candidate_id": candidate_id,
                    "candidate_hash": norm_cand_hash,
                    "incumbent_id": state["incumbent_id"],
                    "incumbent_hash": state["incumbent_hash"],
                    "notes": notes,
                },
            )
            if eval_seed is None:
                seed = secrets.randbits(63)
                seed_source = "gate_csprng"
            else:
                seed = int(eval_seed)
                seed_source = "caller_override"
            self.dossier.append(
                "gate_seed_drawn",
                {
                    "attempt_id": attempt_id,
                    "attempt_k": attempt_k,
                    "eval_seed": seed,
                    "seed_source": seed_source,
                    "commit_entry_hash": commit_rec["entry_hash"],
                },
            )

            replayed = _replay_dossier_state(self.dossier.entries())
            assert replayed is not None
            self.state = replayed
            self._save_state()
            return {
                "attempt_id": attempt_id,
                "attempt_k": attempt_k,
                "alpha_k": alpha_k,
                "threshold": threshold,
                "eval_seed": seed,
                "seed_source": seed_source,
                "commit_entry_hash": commit_rec["entry_hash"],
            }

    def evaluate_attempt(
        self,
        attempt_id: str,
        dataset_hash: str,
        diffs: Sequence[float],
        cluster_ids: Sequence[Any] | None = None,
        incumbent_score: float | None = None,
        candidate_score: float | None = None,
        reference_baselines: dict[str, float] | None = None,
        order_seed: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate a pre-committed attempt on an unseen dataset with post-submission order_seed permutation."""
        norm_ds_hash = _normalize_hash(dataset_hash, "dataset_hash")
        if order_seed is not None and not self.allow_caller_seed:
            raise GateViolationError(
                "Caller-supplied order_seed is disabled (set allow_caller_seed=True only for deterministic tests)."
            )

        with _file_lock(self.lock_path):
            state = self._sync_locked_state()
            if attempt_id not in state["pending_attempts"]:
                raise GateViolationError(
                    f"attempt_id '{attempt_id}' was not pre-committed or was already evaluated"
                )
            if norm_ds_hash in state["used_datasets"]:
                prev = state["used_datasets"][norm_ds_hash]
                raise GateViolationError(
                    f"Test-set lock violated: dataset_hash '{norm_ds_hash[:16]}' was already used in {prev}"
                )

            pending = state["pending_attempts"][attempt_id]
            if pending["incumbent_hash"] != state["incumbent_hash"]:
                raise GateViolationError(
                    "Stale attempt: the incumbent changed after begin_attempt(). Re-commit against the current incumbent."
                )
            if pending["eval_seed"] is None:
                raise GateViolationError(f"attempt_id '{attempt_id}' has no logged eval_seed")
            pending_grid = int(pending.get("grid_size", self.grid_size))
            if pending_grid != self.grid_size:
                raise GateViolationError(
                    f"grid_size ({self.grid_size}) does not match committed attempt ({pending_grid})"
                )

            unit_diffs = aggregate_units(
                diffs, cluster_ids=cluster_ids, canonical_cluster_order=(cluster_ids is not None)
            )
            cluster_sizes_uniform = True
            if cluster_ids is not None:
                c_counts: dict[Any, int] = {}
                for cid in cluster_ids:
                    c_counts[cid] = c_counts.get(cid, 0) + 1
                cluster_sizes_uniform = len(set(c_counts.values())) <= 1

            diffs_sha256 = hash_artifact({
                "diffs": [float(d) for d in diffs],
                "cluster_ids": [str(c) for c in cluster_ids] if cluster_ids is not None else None,
            })
            if order_seed is None:
                perm_seed = secrets.randbits(63)
                order_seed_source = "evaluate_csprng"
            else:
                perm_seed = int(order_seed)
                order_seed_source = "caller_override"
            perm_diffs = list(unit_diffs)
            random.Random(perm_seed).shuffle(perm_diffs)

            alpha_k = float(pending["alpha_k"])
            threshold = float(pending["threshold"])
            path = betting_evalue_path(perm_diffs, threshold=threshold, grid_size=pending_grid)

            log_thresh = math.log(threshold)
            promoted = path["crossed_at_step"] is not None
            n_win = sum(1 for d in diffs if d > 0)
            n_loss = sum(1 for d in diffs if d < 0)
            mean_diff = sum(perm_diffs) / len(perm_diffs)

            decision = {
                "attempt_id": attempt_id,
                "attempt_k": pending["attempt_k"],
                "candidate_id": pending["candidate_id"],
                "candidate_hash": pending["candidate_hash"],
                "incumbent_id": pending["incumbent_id"],
                "incumbent_hash": pending["incumbent_hash"],
                "dataset_hash": norm_ds_hash,
                "diffs_sha256": diffs_sha256,
                "eval_seed": int(pending["eval_seed"]),
                "seed_source": pending.get("seed_source", "gate_csprng"),
                "order_seed": perm_seed,
                "order_seed_source": order_seed_source,
                "grid_size": pending_grid,
                "n_items": len(diffs),
                "n_units": path["n_units"],
                "clustered": cluster_ids is not None,
                "cluster_sizes_uniform": cluster_sizes_uniform,
                "order_permuted_post_submission": True,
                "n_win": n_win,
                "n_loss": n_loss,
                "mean_unit_diff": round(mean_diff, 6),
                "incumbent_score": incumbent_score,
                "candidate_score": candidate_score,
                "reference_baselines": reference_baselines or {},
                "alpha_k": alpha_k,
                "threshold": threshold,
                "log_threshold": round(log_thresh, 8),
                "log_e_final": path["log_e_final"],
                "log_e_max": path["log_e_max"],
                "e_final": path["e_final"],
                "e_max": path["e_max"],
                "crossed_at_step": path["crossed_at_step"],
                "promoted": promoted,
            }

            rec = self.dossier.append("gate_decision", decision)
            replayed = _replay_dossier_state(self.dossier.entries())
            assert replayed is not None
            self.state = replayed
            self._save_state()

            decision["decision_entry_hash"] = rec["entry_hash"]
            decision["dossier_seq"] = rec["seq"]
            return decision
