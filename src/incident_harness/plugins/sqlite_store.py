import asyncio
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from incident_harness.core.lease import LeaseUnavailable, current_lease
from incident_harness.core.models import ActionReceipt, AppliedPatch, Event, EvidencePatch, Run

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, status TEXT NOT NULL,
    config_json TEXT NOT NULL, budget_spent_cny TEXT NOT NULL, step_count INTEGER NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    seq_id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id), step_id TEXT,
    event_type TEXT NOT NULL, payload_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_by_run ON events(run_id, seq_id);
CREATE UNIQUE INDEX IF NOT EXISTS one_start ON events(run_id) WHERE event_type='RUN_STARTED';
CREATE UNIQUE INDEX IF NOT EXISTS one_decision ON events(run_id,json_extract(payload_json,'$.request_id'))
    WHERE event_type='APPROVAL_DECIDED';
CREATE TABLE IF NOT EXISTS leases (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id), owner_id TEXT NOT NULL,
    acquired_at TEXT NOT NULL, expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evidence_patches (
    patch_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id), worker_id TEXT NOT NULL,
    target_key TEXT NOT NULL, base_version INTEGER NOT NULL, new_version INTEGER,
    content_json TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS applied_versions ON evidence_patches(run_id,target_key,new_version)
    WHERE status='APPLIED';
CREATE TABLE IF NOT EXISTS action_receipts (
    idempotency_key TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id), step_id TEXT NOT NULL,
    action_name TEXT NOT NULL, args_hash TEXT NOT NULL, status TEXT NOT NULL,
    result_json TEXT, updated_at TEXT NOT NULL
);
"""


class SQLiteEventStore:
    """File-backed WAL store. Each operation owns its connection."""

    def __init__(self, path: Path):
        self.path = path
        with closing(self._connect()) as db:
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise RuntimeError("SQLite could not enable WAL")
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=5000")
        db.execute("PRAGMA synchronous=NORMAL")
        return db

    async def append_trace(self, run_id: str, payload: dict) -> None:
        def append():
            with self._transaction(run_id) as db:
                db.execute("INSERT INTO events(run_id,event_type,payload_json,created_at) VALUES (?,?,?,?)",
                           (run_id, "TRACE_SPAN", json.dumps(payload), datetime.now(timezone.utc).isoformat()))
        await asyncio.to_thread(append)

    async def save_run(self, run: Run, events: list[Event]) -> None:
        await asyncio.to_thread(self._save_run, run, events)

    @contextmanager
    def _transaction(self, run_id: str | None = None):
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                lease = current_lease.get()
                if run_id is not None and lease is not None:
                    now = datetime.now(timezone.utc).isoformat()
                    if lease.run_id != run_id or not db.execute(
                        "SELECT 1 FROM leases WHERE run_id=? AND owner_id=? AND expires_at>?",
                        (run_id, lease.owner, now),
                    ).fetchone():
                        raise LeaseUnavailable(f"stale writer for {run_id}")
                yield db
                db.execute("COMMIT")
            finally:
                if db.in_transaction:
                    db.execute("ROLLBACK")

    async def start_leased(self, run: Run, start: Event, owner_id: str, expires_at: datetime) -> bool:
        await asyncio.to_thread(self._save_run, run, [start], (owner_id, expires_at))
        return True

    def _save_run(self, run: Run, events: list[Event], initial_lease: tuple[str, datetime] | None = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._transaction(run.run_id) as db:
            db.execute("""
                INSERT INTO runs (run_id, task_id, status, config_json, budget_spent_cny,
                                  step_count, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET status=excluded.status,
                    budget_spent_cny=excluded.budget_spent_cny, step_count=excluded.step_count,
                    updated_at=excluded.updated_at
            """, (run.run_id, run.task_id, run.status, json.dumps(run.config),
                  str(run.budget_spent_cny), run.step_count, now, now))
            for event in events:
                if event.run_id != run.run_id:
                    raise ValueError("event belongs to a different run")
                db.execute("""
                    INSERT INTO events(run_id, step_id, event_type, payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                """, (event.run_id, event.step_id, event.event_type, json.dumps(event.payload),
                      event.created_at.isoformat()))
            if initial_lease is not None:
                owner, expiry = initial_lease
                if expiry <= datetime.now(timezone.utc):
                    raise LeaseUnavailable("initial lease expired during startup")
                db.execute("INSERT INTO leases VALUES (?,?,?,?)", (run.run_id, owner, now, expiry.isoformat()))

    async def load_run(self, run_id: str) -> Run:
        return await asyncio.to_thread(self._load_run, run_id)

    async def apply_patch(self, patch: EvidencePatch) -> bool:
        return await asyncio.to_thread(self._apply_patch, patch)

    def _apply_patch(self, patch: EvidencePatch) -> bool:
        with self._transaction(patch.run_id) as db:
            version, = db.execute("""
                SELECT COALESCE(MAX(new_version), 0) FROM evidence_patches
                WHERE run_id=? AND target_key=? AND status='APPLIED'
            """, (patch.run_id, patch.target_key)).fetchone()
            if version != patch.base_version:
                payload = {"agent": patch.worker_id, "operation": "apply_patch", "error_type": "VersionConflict",
                           "target_key": patch.target_key, "expected": patch.base_version, "actual": version}
                db.execute("INSERT INTO events(run_id,event_type,payload_json,created_at) VALUES (?,?,?,?)",
                           (patch.run_id, "TRACE_SPAN", json.dumps(payload), datetime.now(timezone.utc).isoformat()))
                return False
            db.execute("""
                INSERT INTO evidence_patches(patch_id, run_id, worker_id, target_key, base_version,
                    new_version, content_json, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'APPLIED', ?)
            """, (patch.patch_id, patch.run_id, patch.worker_id, patch.target_key, version, version + 1,
                  json.dumps(patch.content), datetime.now(timezone.utc).isoformat()))
        return True

    async def patches(self, run_id: str, target_key: str) -> list[AppliedPatch]:
        return await asyncio.to_thread(self._patches, run_id, target_key)

    def _patches(self, run_id: str, target_key: str) -> list[AppliedPatch]:
        with closing(self._connect()) as db:
            rows = db.execute("""
                SELECT * FROM evidence_patches WHERE run_id=? AND target_key=? AND status='APPLIED'
                ORDER BY new_version
            """, (run_id, target_key))
            return [AppliedPatch(**dict(row), content=json.loads(row["content_json"])) for row in rows]

    def _load_run(self, run_id: str) -> Run:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return Run(**dict(row), config=json.loads(row["config_json"]))

    async def events(self, run_id: str) -> list[Event]:
        return await asyncio.to_thread(self._events, run_id)

    def _events(self, run_id: str) -> list[Event]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT * FROM events WHERE run_id=? ORDER BY seq_id", (run_id,))
            return [Event(**dict(row), payload=json.loads(row["payload_json"])) for row in rows]

    async def acquire_lease(self, run_id: str, owner_id: str, expires_at: datetime) -> bool:
        return await asyncio.to_thread(self._lease, run_id, owner_id, expires_at, acquire=True)

    async def renew_lease(self, run_id: str, owner_id: str, expires_at: datetime) -> bool:
        return await asyncio.to_thread(self._lease, run_id, owner_id, expires_at, acquire=False)

    def _lease(self, run_id, owner, expiry, *, acquire):
        with self._transaction() as db:
            now = datetime.now(timezone.utc)
            if expiry <= now:
                return False
            until = expiry.astimezone(timezone.utc).isoformat()
            stamp = now.isoformat()
            if acquire:
                result = db.execute("""
                    INSERT INTO leases VALUES (?, ?, ?, ?) ON CONFLICT(run_id) DO UPDATE SET
                    owner_id=excluded.owner_id, acquired_at=excluded.acquired_at, expires_at=excluded.expires_at
                    WHERE leases.expires_at<=excluded.acquired_at
                """, (run_id, owner, stamp, until))
            else:
                result = db.execute("UPDATE leases SET expires_at=MAX(expires_at,?) WHERE run_id=? AND owner_id=? AND expires_at>?",
                                    (until, run_id, owner, stamp))
            return result.rowcount == 1

    async def release_lease(self, run_id: str, owner_id: str) -> bool:
        return await asyncio.to_thread(self._release, run_id, owner_id)

    def _release(self, run_id, owner):
        with self._transaction() as db:
            return db.execute("DELETE FROM leases WHERE run_id=? AND owner_id=?", (run_id, owner)).rowcount == 1

    async def get_receipt(self, idempotency_key: str) -> ActionReceipt | None:
        return await asyncio.to_thread(self._receipt, idempotency_key)

    def _receipt(self, key):
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM action_receipts WHERE idempotency_key=?", (key,)).fetchone()
            if row is None:
                return None
            return ActionReceipt(**dict(row), result=json.loads(row["result_json"] or "null"))

    async def save_receipt(self, receipt: ActionReceipt, expected_status: str | None) -> bool:
        return await asyncio.to_thread(self._save_receipt, receipt, expected_status)

    def _save_receipt(self, r, expected):
        values = (r.idempotency_key, r.run_id, r.step_id, r.action_name, r.args_hash)
        update = (r.status, json.dumps(r.result), datetime.now(timezone.utc).isoformat())
        with self._transaction(r.run_id) as db:
            if expected is None:
                cursor = db.execute("INSERT INTO action_receipts VALUES (?,?,?,?,?,?,?,?) "
                                    "ON CONFLICT(idempotency_key) DO NOTHING", values + update)
            else:
                cursor = db.execute("""UPDATE action_receipts SET status=?,result_json=?,updated_at=?
                    WHERE idempotency_key=? AND run_id=? AND step_id=? AND action_name=? AND args_hash=? AND status=?""",
                                    update + values + (expected,))
            return cursor.rowcount == 1
