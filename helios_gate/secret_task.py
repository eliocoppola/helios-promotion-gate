"""Synthetic secret-detection task generator (runtime-only, zero key literals in source).

Deterministic: datasets are generated from a seed at runtime. The source contains no real
credentials or complete vendor key prefixes. The same seed produces the same items and SHA-256
dataset hash within a given CPython 3.x release.

Usage: python -m helios_gate.secret_task [--seed N | --seed random]
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import string
from collections import Counter
from dataclasses import dataclass
from typing import Callable

SEED = 20261218
N_PER_KIND = 10
ALNUM = string.ascii_letters + string.digits
UPPER_NUM = string.ascii_uppercase + string.digits
B64URL = ALNUM + "-_"


@dataclass(frozen=True)
class Item:
    text: str
    has_secret: bool
    kind: str


def _rand(rng: random.Random, alphabet: str, n: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(n))


# Positive generators (synthetic secrets constructed strictly at runtime).
def _cloud_key(r):
    return f"export CLOUD_ACCESS_ID={'AK' + 'IA'}{_rand(r, UPPER_NUM, 16)}"


def _git_token(r):
    return f"git remote set-url origin https://{'gh' + 'p_'}{_rand(r, ALNUM, 36)}@git-remote/repo.git"


def _llm_key(r):
    return f'client = Client(api_key="{"s" + "k-"}{_rand(r, ALNUM, 48)}")'


def _private_key(r):
    head = "-----BEGIN " + "PRIVATE KEY-----"
    return f"{head}\n{_rand(r, ALNUM + '+/', 64)}\n-----END PRIVATE KEY-----"


def _password_assign(r):
    return f"db_password = '{_rand(r, ALNUM + '!@#%', 14)}'"


def _jwt(r):
    parts = [_rand(r, B64URL, 20), _rand(r, B64URL, 40), _rand(r, B64URL, 43)]
    return "Authorization: Bearer " + "eyJ" + ".".join(parts)


def _conn_string(r):
    return f"DATABASE_URL=postgres://app:{_rand(r, ALNUM, 16)}@db-host:5432/prod"


# Negative generators (look similar to secrets or mention security terms without leaking credentials).
def _sha_hash(r):
    return f"File SHA-256 digest: {_rand(r, '0123456789abcdef', 64)}"


def _uuid(r):
    h = _rand(r, "0123456789abcdef", 32)
    return f"request_id={h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def _placeholder(r):
    return r.choice([
        "API_KEY=<your-key-here>",
        'apiKey: "{env:PROVIDER_API_KEY}"',
        "password: ********",
        "token = os.environ['SERVICE_TOKEN']",
        "SECRET_KEY=changeme",
        "db_password = ''",
    ])


def _prose(r):
    return r.choice([
        "Never store your password in source code.",
        "The front door key is with the neighbor.",
        "Rotate the token every 90 days and store it in the vault.",
        "The secret to good soup is patience.",
        "Use a password manager for every account.",
        "The private key never leaves the hardware module.",
    ])


def _code(r):
    return f"def total(items):\n    return sum(i.price for i in items)  # v{r.randint(1, 99)}"


POSITIVE = {
    "cloud_key": _cloud_key, "git_token": _git_token, "llm_key": _llm_key,
    "private_key": _private_key, "password_assign": _password_assign,
    "jwt": _jwt, "conn_string": _conn_string,
}
NEGATIVE = {
    "sha_hash": _sha_hash, "uuid": _uuid, "placeholder": _placeholder,
    "prose": _prose, "code": _code,
}


# Harder split: variants not explicitly covered by the simple baseline rules.
def _nl_password(r):
    return f"passphrase: {r.choice(['Summer', 'Winter', 'Spring', 'Harbor'])}{r.randint(1990, 2026)}!"


def _hex_secret(r):
    return f"HMAC_SECRET={_rand(r, '0123456789abcdef', 64)}"


def _b64_json(r):
    import base64
    raw = json.dumps({"user": "svc", "pass": _rand(r, ALNUM, 18)}).encode()
    return "creds: " + base64.b64encode(raw).decode()


def _split_key(r):
    k = _rand(r, ALNUM, 40)
    return f'key_part1 = "{k[:20]}"\nkey_part2 = "{k[20:]}"  # joined at startup'


def _commit_sha(r):
    return f"fix landed in commit {_rand(r, '0123456789abcdef', 40)}"


def _test_fixture(r):
    return f"assert hash_password('{_rand(r, ALNUM, 12)}') != ''  # synthetic test input"


def _docs_example(r):
    return r.choice([
        "Example: CLOUD_SECRET_ACCESS_KEY=EXAMPLEKEY (replace before use)",
        "Place your token in the SERVICE_TOKEN environment variable, never in code.",
        "password_policy: min_length=12, require_symbol=true",
    ])


HARD_POSITIVE = {"nl_password": _nl_password, "hex_secret": _hex_secret,
                 "b64_json": _b64_json, "split_key": _split_key}
HARD_NEGATIVE = {"commit_sha": _commit_sha, "test_fixture": _test_fixture,
                 "docs_example": _docs_example}
SPLITS = {"base": (POSITIVE, NEGATIVE), "hard": (HARD_POSITIVE, HARD_NEGATIVE)}


def build_dataset(seed: int = SEED, n_per_kind: int = N_PER_KIND,
                  split: str = "base") -> list[Item]:
    positive, negative = SPLITS[split]
    rng = random.Random(f"{split}:{seed}")
    items = []
    for kind, fn in positive.items():
        items += [Item(fn(rng), True, kind) for _ in range(n_per_kind)]
    for kind, fn in negative.items():
        items += [Item(fn(rng), False, kind) for _ in range(n_per_kind)]
    seen, unique = set(), []
    for it in items:
        if it.text not in seen:
            seen.add(it.text)
            unique.append(it)
    rng.shuffle(unique)
    return unique


def dataset_hash(items: list[Item]) -> str:
    blob = json.dumps([[i.text, i.has_secret, i.kind] for i in items], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def score(detector: Callable[[str], bool], items: list[Item]) -> dict:
    """Compute precision, recall, F1, and per-kind error counts."""
    tp = fp = fn = tn = 0
    misses: Counter = Counter()
    for it in items:
        pred = bool(detector(it.text))
        if pred and it.has_secret:
            tp += 1
        elif pred:
            fp += 1
            misses[f"FP:{it.kind}"] += 1
        elif it.has_secret:
            fn += 1
            misses[f"FN:{it.kind}"] += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": len(items), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "errors": dict(sorted(misses.items()))}


# Baseline detector: fixed patterns plus Shannon entropy (no ML model).
_NAMED = [
    re.compile(r"\b" + "AK" + r"IA[0-9A-Z]{16}\b"),
    re.compile(r"\b" + "gh" + r"p_[A-Za-z0-9]{36}\b"),
    re.compile(r"\b" + "s" + r"k-[A-Za-z0-9]{32,}\b"),
    re.compile("-----BEGIN [A-Z ]*" + "PRIVATE" + " KEY-----"),
    re.compile(r"\b" + "ey" + r"J[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"),
    re.compile(r"://[^/\s:@]+:([^@\s]{8,})@"),
]
_ASSIGN = re.compile(
    r"(?i)\b[\w]*(pass(word)?|secret|token|api_?key)[\w]*\s*[:=]\s*['\"]?([^'\"\s]+)")
_PLACEHOLDER = re.compile(r"(?i)^(<.*>|\{env:.*\}|\*+|changeme|os\.environ.*|x+)$")


def entropy(s: str) -> float:
    if not s:
        return 0.0
    c = Counter(s)
    return -sum(v / len(s) * math.log2(v / len(s)) for v in c.values())


def baseline_detector(text: str) -> bool:
    if any(p.search(text) for p in _NAMED):
        return True
    for m in _ASSIGN.finditer(text):
        val = m.group(3)
        if len(val) >= 8 and not _PLACEHOLDER.match(val) and entropy(val) >= 3.0:
            return True
    return False


def resolve_seed(value: str) -> int:
    """Return a secret 63-bit seed for 'random', else parse as integer."""
    if value == "random":
        import secrets
        return secrets.randbits(63)
    return int(value)


def main(argv: list[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Synthetic secret-detection evaluation task")
    ap.add_argument("--seed", default=str(SEED),
                    help="integer seed, or 'random' for a secret 63-bit evaluation seed")
    args = ap.parse_args(argv)
    seed = resolve_seed(args.seed)
    report = {"task": "secret_detection_v1", "seed": seed, "n_per_kind": N_PER_KIND}
    for split in SPLITS:
        items = build_dataset(seed=seed, split=split)
        report[split + "_n"] = len(items)
        report[split] = {"dataset_sha256": dataset_hash(items),
                         "baseline": score(baseline_detector, items)}
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
