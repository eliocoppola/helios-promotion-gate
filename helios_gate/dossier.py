"""Append-only SHA-256 hash-chained audit ledger with atomic state persistence.

Each JSONL entry binds seq, ts, kind, prev_hash, and payload into entry_hash.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


class DossierError(RuntimeError):
    """Fail-closed error raised on corrupt audit log or state files."""


def canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def payload_hash(payload: dict[str, Any]) -> str:
    return sha256_text(canonical_json(payload))


def compute_entry_hash(
    seq: int, ts: float, kind: str, prev_hash: str, payload: dict[str, Any]
) -> str:
    envelope = {
        "seq": seq,
        "ts": ts,
        "kind": kind,
        "prev_hash": prev_hash,
        "payload": payload,
    }
    return sha256_text(canonical_json(envelope))


@contextmanager
def _file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+b") as fh:
        fh.seek(0)
        if os.name == "nt":
            import msvcrt

            if fh.tell() == 0 and os.path.getsize(lock_path) == 0:
                fh.write(b"0")
                fh.flush()
                fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class Dossier:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "dossier.jsonl"
        self.state_path = self.dir / "state.json"
        self.lock_path = self.dir / "dossier.lock"
        self.quarantine_path = self.dir / "dossier.quarantine.jsonl"
        self._cached_seq: int = 0
        self._cached_head: str = GENESIS_HASH
        self._cached_size: int = -1

    def _sync_tail(self) -> None:
        if not self.log_path.exists():
            self._cached_seq = 0
            self._cached_head = GENESIS_HASH
            self._cached_size = 0
            return
        size = self.log_path.stat().st_size
        if size == self._cached_size:
            return
        if size == 0:
            self._cached_seq = 0
            self._cached_head = GENESIS_HASH
            self._cached_size = 0
            return
        last_line = self._read_last_nonempty_line()
        if not last_line:
            self._cached_seq = 0
            self._cached_head = GENESIS_HASH
            self._cached_size = size
            return
        try:
            row = json.loads(last_line)
        except ValueError as exc:
            raise DossierError(
                f"Corrupt final line in {self.log_path}; call quarantine_torn_tail(): {exc}"
            ) from exc
        if not isinstance(row, dict) or "seq" not in row:
            raise DossierError(f"Invalid final record in {self.log_path}")
        self._cached_seq = int(row["seq"])
        self._cached_head = str(row.get("entry_hash") or row.get("hash") or GENESIS_HASH)
        self._cached_size = size

    def _read_last_nonempty_line(self) -> str:
        with open(self.log_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            end = fh.tell()
            chunk_size = 8192
            pos = end
            buf = b""
            while pos > 0:
                read_len = min(chunk_size, pos)
                pos -= read_len
                fh.seek(pos)
                buf = fh.read(read_len) + buf
                lines = [ln for ln in buf.splitlines() if ln.strip()]
                if len(lines) >= 2 or pos == 0:
                    return lines[-1].decode("utf-8") if lines else ""
        return ""

    def _needs_leading_newline(self) -> bool:
        if not self.log_path.exists():
            return False
        size = self.log_path.stat().st_size
        if size == 0:
            return False
        with open(self.log_path, "rb") as fh:
            fh.seek(size - 1)
            return fh.read(1) != b"\n"

    def append(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        with _file_lock(self.lock_path):
            self._sync_tail()
            seq = self._cached_seq + 1
            ts = time.time()
            prev_hash = self._cached_head
            p_hash = payload_hash(payload)
            e_hash = compute_entry_hash(seq, ts, kind, prev_hash, payload)
            record = {
                "seq": seq,
                "ts": ts,
                "kind": kind,
                "prev_hash": prev_hash,
                "hash": p_hash,
                "entry_hash": e_hash,
                "payload": payload,
            }
            prefix = "\n" if self._needs_leading_newline() else ""
            line = prefix + canonical_json(record) + "\n"
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            self._cached_seq = seq
            self._cached_head = e_hash
            self._cached_size = self.log_path.stat().st_size
            return record

    def entries(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        out: list[dict[str, Any]] = []
        with open(self.log_path, "r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    raise DossierError(f"Corrupt JSON on line {line_no}: {exc}") from exc
                if not isinstance(row, dict):
                    raise DossierError(f"Expected JSON object on line {line_no}")
                out.append(row)
        return out

    def verify_chain(self) -> tuple[bool, list[str]]:
        """Verify the full hash chain (seq, prev_hash, payload hash, entry_hash)."""
        if not self.log_path.exists():
            return True, []
        errors: list[str] = []
        expected_seq = 1
        expected_prev = GENESIS_HASH
        with open(self.log_path, "r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    errors.append(f"line {line_no}: invalid JSON ({exc})")
                    break
                if not isinstance(row, dict):
                    errors.append(f"line {line_no}: not a JSON object")
                    break
                seq = row.get("seq")
                if seq != expected_seq:
                    errors.append(f"line {line_no}: expected seq {expected_seq}, got {seq}")
                prev_hash = row.get("prev_hash")
                if prev_hash != expected_prev:
                    errors.append(f"line {line_no}: prev_hash mismatch")
                payload = row.get("payload")
                if not isinstance(payload, dict):
                    errors.append(f"line {line_no}: missing or invalid payload")
                    break
                if row.get("hash") != payload_hash(payload):
                    errors.append(f"line {line_no}: payload hash mismatch")
                ts = row.get("ts")
                kind = row.get("kind")
                expected_entry = compute_entry_hash(
                    int(seq) if isinstance(seq, int) else -1,
                    float(ts) if isinstance(ts, (int, float)) else -1.0,
                    str(kind),
                    str(prev_hash),
                    payload,
                )
                entry_hash = row.get("entry_hash")
                if entry_hash != expected_entry:
                    errors.append(f"line {line_no}: entry_hash mismatch")
                expected_prev = str(entry_hash)
                expected_seq += 1
        return len(errors) == 0, errors

    def quarantine_torn_tail(self) -> str | None:
        """Move a truncated final line to quarantine while refusing mid-log corruption."""
        with _file_lock(self.lock_path):
            if not self.log_path.exists():
                return None
            raw_text = self.log_path.read_text(encoding="utf-8", errors="replace")
            raw_lines = [ln + "\n" for ln in raw_text.replace("\r\n", "\n").split("\n")]
            while raw_lines and not raw_lines[-1].strip():
                raw_lines.pop()
            if not raw_lines:
                return None
            last = raw_lines[-1]
            try:
                parsed = json.loads(last)
                if isinstance(parsed, dict) and "entry_hash" in parsed:
                    self._cached_size = -1
                    self._sync_tail()
                    return None
            except ValueError:
                pass
            for idx, prev_raw in enumerate(raw_lines[:-1], start=1):
                if prev_raw.strip():
                    try:
                        json.loads(prev_raw)
                    except ValueError as exc:
                        raise DossierError(
                            f"Mid-log corruption on line {idx}; refusing automatic tail quarantine"
                        ) from exc
            with open(self.quarantine_path, "a", encoding="utf-8") as qfh:
                qfh.write(last if last.endswith("\n") else last + "\n")
                qfh.flush()
                os.fsync(qfh.fileno())
            tmp = self.log_path.with_suffix(".jsonl.tmp")
            with open(tmp, "w", encoding="utf-8") as tfh:
                for prev in raw_lines[:-1]:
                    tfh.write(prev if prev.endswith("\n") else prev + "\n")
                tfh.flush()
                os.fsync(tfh.fileno())
            os.replace(tmp, self.log_path)
            self._cached_size = -1
            self._sync_tail()
            return last

    def last_seq(self) -> int:
        self._sync_tail()
        return self._cached_seq

    def head_hash(self) -> str:
        self._sync_tail()
        return self._cached_head

    def save_state(self, state: dict[str, Any]) -> None:
        with _file_lock(self.lock_path):
            tmp = self.state_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(state, indent=2, ensure_ascii=False))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.state_path)

    def load_state(self) -> dict[str, Any] | None:
        if not self.state_path.exists():
            return None
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DossierError(f"Corrupt state in {self.state_path}: {exc}") from exc
        if not isinstance(data, dict):
            raise DossierError(f"Invalid state in {self.state_path}: expected JSON object")
        return data
