"""Unit tests for the standalone Helios Promotion Gate release."""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from helios_gate.benchmark_gate import verify_vectorized_matches_gate
from helios_gate.dossier import Dossier, DossierError, GENESIS_HASH
from helios_gate.gate import (
    GateViolationError,
    PromotionGate,
    aggregate_units,
    alpha_for_attempt,
    betting_evalue_path,
    hash_artifact,
)
from helios_gate import secret_task as st


class TestDossier(unittest.TestCase):
    def test_hash_chain_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Dossier(Path(tmp))
            r1 = d.append("a", {"v": 1})
            r2 = d.append("b", {"v": 2})
            self.assertEqual(r1["prev_hash"], GENESIS_HASH)
            self.assertEqual(r2["prev_hash"], r1["entry_hash"])
            self.assertTrue(d.verify_chain()[0])

            lines = d.log_path.read_text(encoding="utf-8").splitlines()
            row = json.loads(lines[1])
            row["ts"] += 5.0
            lines[1] = json.dumps(row, sort_keys=True, separators=(",", ":"))
            d.log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            self.assertFalse(d.verify_chain()[0])

    def test_fresh_instance_quarantine_torn_tail_and_missing_newline(self):
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Dossier(Path(tmp))
            d1.append("ok", {"v": 1})
            with open(d1.log_path, "a", encoding="utf-8") as fh:
                fh.write('{"seq":2,"kind":"torn')

            d2 = Dossier(Path(tmp))
            self.assertFalse(d2.verify_chain()[0])
            self.assertIsNotNone(d2.quarantine_torn_tail())
            self.assertTrue(d2.verify_chain()[0])

            # Strip trailing newline from valid line and append cleanly.
            raw = d2.log_path.read_text(encoding="utf-8").rstrip("\n")
            d2.log_path.write_text(raw, encoding="utf-8")
            r2 = Dossier(Path(tmp)).append("after", {"v": 2})
            self.assertEqual(r2["seq"], 2)
            self.assertTrue(Dossier(Path(tmp)).verify_chain()[0])

    def test_corrupt_state_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Dossier(Path(tmp))
            d.state_path.write_text("{broken", encoding="utf-8")
            with self.assertRaises(DossierError):
                d.load_state()


class TestPromotionGate(unittest.TestCase):
    def test_basel_alpha_budget_sums_below_alpha(self):
        total = sum(alpha_for_attempt(k, 0.05) for k in range(1, 5000))
        self.assertLess(total, 0.05)
        self.assertGreater(total, 0.0499)

    def test_cluster_aggregation(self):
        self.assertEqual(aggregate_units([1.0, 0.0, -1.0, 1.0], ["c1", "c1", "c2", "c2"]), [0.5, 0.0])

    def test_precommit_testset_lock_and_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            gate = PromotionGate(Path(tmp), alpha=0.05)
            with self.assertRaises(GateViolationError):
                gate.evaluate_attempt("uncommitted", "a" * 32, [1.0] * 50)

            att1 = gate.begin_attempt("noop", hash_artifact("noop"))
            ds1 = hash_artifact("dataset-1")
            res1 = gate.evaluate_attempt(att1["attempt_id"], ds1, [0.0] * 100)
            self.assertFalse(res1["promoted"])

            att2 = gate.begin_attempt("reuse", hash_artifact("reuse"))
            with self.assertRaises(GateViolationError):
                gate.evaluate_attempt(att2["attempt_id"], " " + ds1.upper() + "\n", [1.0] * 100)

            with self.assertRaises(GateViolationError):
                gate.begin_attempt("caller-seed", hash_artifact("caller-seed"), eval_seed=7)

            with self.assertRaises(GateViolationError):
                PromotionGate(Path(tmp), alpha=0.05, grid_size=64)

            att3 = gate.begin_attempt("better", hash_artifact("better"))
            rng = random.Random(42)
            diffs = [1.0 if (u := rng.random()) < 0.225 else (-1.0 if u < 0.30 else 0.0) for _ in range(400)]
            res3 = gate.evaluate_attempt(att3["attempt_id"], hash_artifact("dataset-3"), diffs)
            self.assertTrue(res3["promoted"])
            self.assertEqual(gate.state["incumbent_id"], "better")
            self.assertTrue(gate.dossier.verify_chain()[0])

    def test_order_manipulation_defeated_even_against_eval_seed_inversion(self):
        wanted = [1.0] * 30 + [0.0] * 140 + [-1.0] * 30
        self.assertIsNotNone(betting_evalue_path(wanted, threshold=1.0 / alpha_for_attempt(1, 0.05))["crossed_at_step"])
        with tempfile.TemporaryDirectory() as tmp:
            gate = PromotionGate(Path(tmp), alpha=0.05)
            promos = 0
            for i in range(40):
                att = gate.begin_attempt(f"adv-{i}", hash_artifact(f"adv-{i}"))
                idx = list(range(len(wanted)))
                random.Random(att["eval_seed"]).shuffle(idx)
                pre_inverted = [0.0] * len(wanted)
                for pos, src in enumerate(idx):
                    pre_inverted[src] = wanted[pos]
                res = gate.evaluate_attempt(att["attempt_id"], hash_artifact(f"ds-adv-{i}"), pre_inverted)
                self.assertEqual(res["order_seed_source"], "evaluate_csprng")
                self.assertNotEqual(res["order_seed"], att["eval_seed"])
                self.assertEqual(len(res["diffs_sha256"]), 64)
                if res["promoted"]:
                    promos += 1
            self.assertEqual(promos, 0)

    def test_stale_candidate_cannot_overwrite_newer_incumbent(self):
        with tempfile.TemporaryDirectory() as tmp:
            gate = PromotionGate(Path(tmp), alpha=0.05, allow_caller_seed=True)
            att_b = gate.begin_attempt("cand-B", hash_artifact("cand-B"), eval_seed=1)
            att_c = gate.begin_attempt("cand-C", hash_artifact("cand-C"), eval_seed=2)
            self.assertTrue(gate.evaluate_attempt(att_b["attempt_id"], hash_artifact("ds-b"), [1.0] * 30)["promoted"])
            with self.assertRaises(GateViolationError):
                gate.evaluate_attempt(att_c["attempt_id"], hash_artifact("ds-c"), [1.0] * 30)

    def test_deleted_state_and_crash_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gate = PromotionGate(root, alpha=0.05)
            att = gate.begin_attempt("cand-1", hash_artifact("cand-1"))
            pre_decision = (root / "gate_state.json").read_text(encoding="utf-8")
            ds1 = hash_artifact("ds-1")
            gate.evaluate_attempt(att["attempt_id"], ds1, [0.0] * 50)

            # Crash between dossier append and state save reconciles strictly forward.
            (root / "gate_state.json").write_text(pre_decision, encoding="utf-8")
            gate2 = PromotionGate(root, alpha=0.05)
            with self.assertRaises(GateViolationError):
                gate2.evaluate_attempt(att["attempt_id"], hash_artifact("ds-2"), [1.0] * 50)

            # Deleting gate_state.json refuses silent reset and recovers via dossier.
            (root / "gate_state.json").unlink()
            with self.assertRaises(GateViolationError):
                PromotionGate(root, alpha=0.05)
            recovered = PromotionGate.recover_state(root)
            self.assertEqual(recovered["attempt_count"], 1)
            self.assertIn(ds1, recovered["used_datasets"])

    def test_vectorized_parity_with_pure_python_gate(self):
        verify_vectorized_matches_gate()

    def test_secret_task_determinism_and_no_raw_prefixes(self):
        items1 = st.build_dataset(seed=20261230, n_per_kind=5, split="base")
        items2 = st.build_dataset(seed=20261230, n_per_kind=5, split="base")
        self.assertEqual(st.dataset_hash(items1), st.dataset_hash(items2))
        src_text = Path(st.__file__).read_text(encoding="utf-8")
        for forbidden in ("AK" + "IA", "gh" + "p_", "-----BEGIN PRIVATE" + " KEY-----"):
            self.assertNotIn(forbidden, src_text)


if __name__ == "__main__":
    unittest.main()
