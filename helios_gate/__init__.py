"""Helios Promotion Gate: anytime-valid sequential e-value promotion gate and exact-truth benchmark."""
from .dossier import Dossier, DossierError, GENESIS_HASH
from .gate import (
    GateViolationError,
    PromotionGate,
    aggregate_units,
    alpha_for_attempt,
    betting_evalue_path,
    hash_artifact,
)

__all__ = [
    "Dossier",
    "DossierError",
    "GENESIS_HASH",
    "GateViolationError",
    "PromotionGate",
    "aggregate_units",
    "alpha_for_attempt",
    "betting_evalue_path",
    "hash_artifact",
]
