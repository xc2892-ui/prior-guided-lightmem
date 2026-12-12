"""Single-host, cross-process OpenAI budget gate (SQLite DELETE journal/FULL).

Set both HW3_GLOBAL_API_LEDGER and HW3_GLOBAL_API_CAP_USD to enable the gate in
api_meter. A later context never resets spend or increases an existing cap;
lower caps persist. Unknown charges, dead owners and sticky worker failures
block new reservations by default. A new ledger can explicitly permit bounded
provider failures without releasing any reservation. Only metadata/costs are
stored, never request bodies.
The read_summary function and --summary CLI open SQLite read-only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
import uuid


GLOBAL_GATE_VERSION = 1
NUSD = 1_000_000_000
TRANSIENT_ERRORS = frozenset({"InternalServerError", "APITimeoutError", "APIConnectionError", "RateLimitError"})
TRANSIENT_LIMITS = (500_000_000, 24)


class GlobalBudgetError(RuntimeError):
    pass


class GlobalBudgetExceeded(GlobalBudgetError):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat()


def _amount(value):
    try:
        number = Decimal(str(value))
        if not number.is_finite() or number <= 0:
            raise ValueError()
        amount = int((number * NUSD).to_integral_value(rounding=ROUND_FLOOR))
        if not 0 < amount <= 9_000_000_000_000_000_000:
            raise ValueError()
        return amount
    except (InvalidOperation, ValueError):
        raise GlobalBudgetError("Global cap must be finite and positive.") from None


def _label(reason):
    return reason if isinstance(reason, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,79}", reason) else "RequestFailure"


def _alive(pid, host):
    if host != socket.gethostname():
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except ProcessLookupError:
        return False


def _meta(connection):
    row = connection.execute("SELECT * FROM metadata WHERE id=1").fetchone()
    if row is None or row["version"] != GLOBAL_GATE_VERSION:
        raise GlobalBudgetError("Global ledger schema is unrecognized.")
    return row


def _stop(connection, reason):
    connection.execute("UPDATE metadata SET hard_stop_reason=COALESCE(hard_stop_reason,?), stopped_at=COALESCE(stopped_at,?) WHERE id=1", (_label(reason), _now()))


def _recover(connection):
    owners = connection.execute("SELECT DISTINCT owner_pid,owner_host FROM requests WHERE status='in_flight'").fetchall()
    for owner in owners:
        if _alive(owner["owner_pid"], owner["owner_host"]):
            continue
        amount = connection.execute("SELECT COALESCE(SUM(reserved_nusd),0) FROM requests WHERE status='in_flight' AND owner_pid=? AND owner_host=?", tuple(owner)).fetchone()[0]
        connection.execute("UPDATE requests SET status='unknown',error_type='InterruptedOwner',ended_at=? WHERE status='in_flight' AND owner_pid=? AND owner_host=?", (_now(), *tuple(owner)))
        connection.execute("UPDATE metadata SET reserved_nusd=reserved_nusd-?,unknown_nusd=unknown_nusd+? WHERE id=1", (amount, amount))
        _stop(connection, "InterruptedOwner")


def _transient_policy():
    configured = (os.environ.get("HW3_GLOBAL_API_TRANSIENT_UNKNOWN_MAX_NUSD"),
                  os.environ.get("HW3_GLOBAL_API_TRANSIENT_UNKNOWN_MAX_COUNT"))
    if configured == (None, None):
        return None
    if configured != tuple(str(limit) for limit in TRANSIENT_LIMITS):
        raise GlobalBudgetError("Transient policy requires the exact reviewed amount and count limits.")
    return TRANSIENT_LIMITS


def _stored_policy(connection):
    table = connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='transient_policy'").fetchone()
    if table is None:
        return None
    row = connection.execute("SELECT max_nusd,max_count FROM transient_policy WHERE id=1").fetchone()
    if row is None or tuple(row) != TRANSIENT_LIMITS:
        raise GlobalBudgetError("Unrecognized or changed transient ledger policy.")
    return TRANSIENT_LIMITS


def _unhealthy(connection, policy):
    value = _meta(connection)
    if value["unknown_nusd"]:
        if policy is None:
            _stop(connection, "UnknownCharge")
        else:
            placeholders = ",".join("?" for _ in TRANSIENT_ERRORS)
            count, proven, amount = connection.execute(
                "SELECT COUNT(*),COUNT(t.request_id),SUM(r.reserved_nusd) FROM requests r "
                f"LEFT JOIN transient_unknowns t ON r.id=t.request_id AND r.error_type IN ({placeholders}) "
                "WHERE r.status='unknown'", tuple(sorted(TRANSIENT_ERRORS))).fetchone()
            if count != proven or not count or amount != value["unknown_nusd"]:
                _stop(connection, "UnknownCharge")
            elif amount > policy[0] or count > policy[1]:
                _stop(connection, "TransientUnknownLimitExceeded")
    if value["spent_nusd"] + value["reserved_nusd"] + value["unknown_nusd"] > value["cap_nusd"]:
        _stop(connection, "BudgetExceeded")
    return _meta(connection)["hard_stop_reason"]


class GlobalBudgetGate:
    def __init__(self, path, cap_usd):
        self.path = Path(path).absolute()
        self.cap_nusd = _amount(cap_usd)
        self.transient_policy = _transient_policy()
        self.owner_pid, self.owner_host = os.getpid(), socket.gethostname()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise GlobalBudgetError("Symlinked global ledger is refused.")
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)
        with self._transaction(initializing=True) as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY CHECK(id=1),version INTEGER NOT NULL,cap_nusd INTEGER NOT NULL,spent_nusd INTEGER NOT NULL DEFAULT 0 CHECK(spent_nusd>=0),reserved_nusd INTEGER NOT NULL DEFAULT 0 CHECK(reserved_nusd>=0),unknown_nusd INTEGER NOT NULL DEFAULT 0 CHECK(unknown_nusd>=0),hard_stop_reason TEXT,stopped_at TEXT,created_at TEXT NOT NULL)")
            connection.execute("CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY,run_tag TEXT NOT NULL,stage TEXT NOT NULL,model TEXT,status TEXT NOT NULL CHECK(status IN ('in_flight','success','unknown','cancelled')),reserved_nusd INTEGER NOT NULL CHECK(reserved_nusd>=0),actual_nusd INTEGER CHECK(actual_nusd>=0),owner_pid INTEGER NOT NULL,owner_host TEXT NOT NULL,started_at TEXT NOT NULL,ended_at TEXT,error_type TEXT,usage_json TEXT)")
            connection.execute("CREATE INDEX IF NOT EXISTS requests_owners ON requests(status,owner_host,owner_pid)")
            initialized = connection.execute("INSERT OR IGNORE INTO metadata(id,version,cap_nusd,created_at) VALUES(1,?,?,?)", (GLOBAL_GATE_VERSION, self.cap_nusd, _now())).rowcount == 1
            _meta(connection)
            policy = _stored_policy(connection)
            if initialized and self.transient_policy is not None:
                if policy is not None or connection.execute("SELECT 1 FROM requests LIMIT 1").fetchone():
                    raise GlobalBudgetError("Transient isolation needs a new ledger.")
                connection.execute("CREATE TABLE transient_policy (id INTEGER PRIMARY KEY CHECK(id=1),max_nusd INTEGER NOT NULL,max_count INTEGER NOT NULL)")
                connection.execute("INSERT INTO transient_policy VALUES(1,?,?)", self.transient_policy)
                connection.execute("CREATE TABLE transient_unknowns (request_id TEXT PRIMARY KEY REFERENCES requests(id))")
                policy = _stored_policy(connection)
            if policy != self.transient_policy:
                raise GlobalBudgetError("Transient isolation is immutable and needs matching environment controls.")
            # Raising the environment cap can never implicitly expand spending.
            connection.execute("UPDATE metadata SET cap_nusd=MIN(cap_nusd,?) WHERE id=1", (self.cap_nusd,))
            _recover(connection)
            _unhealthy(connection, self.transient_policy)

    @classmethod
    def from_environment(cls):
        path, cap = os.environ.get("HW3_GLOBAL_API_LEDGER"), os.environ.get("HW3_GLOBAL_API_CAP_USD")
        if path is None and cap is None:
            if _transient_policy() is not None:
                raise GlobalBudgetError("Transient isolation requires a shared global ledger.")
            return None
        if not path or not cap:
            raise GlobalBudgetError("Both global budget environment variables must be set.")
        return cls(path, cap)

    @contextmanager
    def _transaction(self, *, initializing=False):
        connection = None
        try:
            connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA busy_timeout=30000")
            mode = connection.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
            if mode.lower() != "delete":
                raise GlobalBudgetError("Global ledger requires DELETE journal mode.")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("BEGIN IMMEDIATE")
            if not initializing and _stored_policy(connection) != self.transient_policy:
                raise GlobalBudgetError("Transient ledger policy changed after opening.")
            yield connection
            connection.commit()
        except sqlite3.Error as exc:
            if connection is not None:
                connection.rollback()
            raise GlobalBudgetError(f"Global budget storage failed ({type(exc).__name__}).") from None
        except BaseException:
            if connection is not None:
                connection.rollback()
            raise
        finally:
            if connection is not None:
                connection.close()

    def reserve(self, *, run_tag, stage, reserved_nusd, model=None):
        if type(reserved_nusd) is not int or not 0 < reserved_nusd <= 9_000_000_000_000_000_000:
            raise GlobalBudgetError("Invalid global reservation.")
        if not isinstance(run_tag, str) or not isinstance(stage, str):
            raise GlobalBudgetError("Invalid global request metadata.")
        failure, identifier = None, None
        with self._transaction() as connection:
            _recover(connection)
            reason = _unhealthy(connection, self.transient_policy)
            value = _meta(connection)
            if reason:
                failure = GlobalBudgetError("Global API gate is stopped; review ledger state.")
            elif value["spent_nusd"] + value["reserved_nusd"] + value["unknown_nusd"] + reserved_nusd > value["cap_nusd"]:
                _stop(connection, "BudgetExceeded")
                failure = GlobalBudgetExceeded("Global cumulative API cap cannot cover this reservation.")
            else:
                identifier = uuid.uuid4().hex
                connection.execute("INSERT INTO requests(id,run_tag,stage,model,status,reserved_nusd,owner_pid,owner_host,started_at) VALUES(?,?,?,?, 'in_flight',?,?,?,?)", (identifier, run_tag, stage, model, reserved_nusd, self.owner_pid, self.owner_host, _now()))
                connection.execute("UPDATE metadata SET reserved_nusd=reserved_nusd+? WHERE id=1", (reserved_nusd,))
        if failure:
            raise failure
        return identifier

    def cancel(self, identifier):
        """Release only a reservation known by the caller to be pre-send."""
        with self._transaction() as connection:
            row = connection.execute("SELECT * FROM requests WHERE id=?", (identifier,)).fetchone()
            if row is None:
                raise GlobalBudgetError("Global reservation is missing.")
            if row["status"] == "cancelled":
                return
            if row["status"] != "in_flight":
                raise GlobalBudgetError("Only an unsent in-flight reservation can be cancelled.")
            connection.execute("UPDATE requests SET status='cancelled',ended_at=? WHERE id=?", (_now(), identifier))
            connection.execute("UPDATE metadata SET reserved_nusd=reserved_nusd-? WHERE id=1", (row["reserved_nusd"],))

    def unknown(self, identifier, reason="RequestFailure", *, dispatched_transient=False):
        """Retain the full reservation and report whether this failure is isolated."""
        with self._transaction() as connection:
            row = connection.execute("SELECT * FROM requests WHERE id=?", (identifier,)).fetchone()
            if row is None:
                raise GlobalBudgetError("Global reservation is missing.")
            if row["status"] == "in_flight":
                label = _label(reason)
                connection.execute("UPDATE requests SET status='unknown',error_type=?,ended_at=? WHERE id=?", (label, _now(), identifier))
                connection.execute("UPDATE metadata SET reserved_nusd=reserved_nusd-?,unknown_nusd=unknown_nusd+? WHERE id=1", (row["reserved_nusd"], row["reserved_nusd"]))
                if self.transient_policy is not None and dispatched_transient is True and label in TRANSIENT_ERRORS:
                    connection.execute("INSERT INTO transient_unknowns VALUES(?)", (identifier,))
                    return _unhealthy(connection, self.transient_policy) is None
                _stop(connection, "UnknownCharge")
        return False

    def settle(self, identifier, actual_nusd, usage=None):
        if type(actual_nusd) is not int or not 0 <= actual_nusd <= 9_000_000_000_000_000_000:
            raise GlobalBudgetError("Invalid global actual cost.")
        # Only numeric usage fields can enter SQLite; arbitrary body metadata is excluded.
        safe_usage = {key: value for key, value in (usage or {}).items() if key in {"prompt_tokens", "completion_tokens", "cached_prompt_tokens"} and type(value) is int and value >= 0}
        failure = None
        with self._transaction() as connection:
            row = connection.execute("SELECT * FROM requests WHERE id=?", (identifier,)).fetchone()
            if row is None or row["status"] == "cancelled":
                raise GlobalBudgetError("Cannot settle a missing or cancelled global request.")
            if row["status"] == "success":
                if row["actual_nusd"] != actual_nusd:
                    raise GlobalBudgetError("Conflicting actual usage for settled global request.")
                return
            if row["status"] == "unknown" and self.transient_policy is not None:
                _stop(connection, "UnknownSettlementRefused")
                failure = GlobalBudgetError("Unknown charges in this ledger remain fully reserved.")
            else:
                column = "reserved_nusd" if row["status"] == "in_flight" else "unknown_nusd"
                connection.execute(f"UPDATE metadata SET {column}={column}-?,spent_nusd=spent_nusd+? WHERE id=1", (row["reserved_nusd"], actual_nusd))
                connection.execute("UPDATE requests SET status='success',actual_nusd=?,usage_json=?,ended_at=? WHERE id=?", (actual_nusd, json.dumps(safe_usage, sort_keys=True), _now(), identifier))
                if actual_nusd > row["reserved_nusd"]:
                    _stop(connection, "ReservationExceeded")
                    failure = GlobalBudgetError("Actual global usage exceeded its reservation; cost was committed.")
            _unhealthy(connection, self.transient_policy)
        if failure:
            raise failure

    def fail(self, reason):
        with self._transaction() as connection:
            _stop(connection, reason)

    def assert_healthy(self):
        with self._transaction() as connection:
            _recover(connection)
            reason = _unhealthy(connection, self.transient_policy)
        if reason:
            raise GlobalBudgetError("Global API gate is stopped; stage must remain incomplete.")

    def summary(self):
        return read_summary(self.path)


def read_summary(path):
    """Open only mode=ro; never initialize, recover, migrate or alter a ledger."""
    connection = None
    try:
        connection = sqlite3.connect(Path(path).absolute().as_uri() + "?mode=ro", uri=True, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("BEGIN")
        value = _meta(connection)
        counts = {row["status"]: row["n"] for row in connection.execute("SELECT status,COUNT(*) n FROM requests GROUP BY status")}
        stale = 0
        for row in connection.execute("SELECT owner_pid,owner_host,COUNT(*) n FROM requests WHERE status='in_flight' GROUP BY owner_pid,owner_host"):
            if not _alive(row["owner_pid"], row["owner_host"]):
                stale += row["n"]
        result = {"version": GLOBAL_GATE_VERSION, "budget_usd": value["cap_nusd"] / NUSD,
                "spent_usd": value["spent_nusd"] / NUSD, "in_flight_reserved_usd": value["reserved_nusd"] / NUSD,
                "unknown_reserved_usd": value["unknown_nusd"] / NUSD,
                "committed_usd": (value["spent_nusd"] + value["reserved_nusd"] + value["unknown_nusd"]) / NUSD,
                "successful_requests": counts.get("success", 0), "in_flight_requests": counts.get("in_flight", 0),
                "unknown_requests": counts.get("unknown", 0), "cancelled_requests": counts.get("cancelled", 0),
                "stale_in_flight_requests": stale, "hard_stop_reason": value["hard_stop_reason"]}
        policy = _stored_policy(connection)
        if policy is not None:
            result["transient_unknown_policy"] = dict(zip(("max_nusd", "max_count"), policy))
        return result
    except sqlite3.Error as exc:
        raise GlobalBudgetError(f"Global summary unavailable ({type(exc).__name__}).") from None
    finally:
        if connection is not None:
            connection.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--summary", action="store_true", help="Read-only summary (the only CLI operation)")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(read_summary(args.ledger), sort_keys=True))
        return 0
    except GlobalBudgetError:
        print(json.dumps({"status": "error", "error_type": "GlobalBudgetError"}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
