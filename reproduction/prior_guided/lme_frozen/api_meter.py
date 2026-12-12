"""Fail-closed metering for the official LightMem OpenAI chat calls.

Only GPT-4o-mini text requests to the official endpoint are supported.  This
module neither stores prompts/credentials nor retries requests.  Call
``meter.assert_healthy()`` before committing a stage's success marker: upstream
code sometimes swallows exceptions in worker threads.  A process-wide patch
also covers SDK clients created before entering the context.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from decimal import Decimal, ROUND_FLOOR
import fcntl
import functools
import json
import os
from pathlib import Path
import socket
import threading
import time
from typing import Any
import uuid

if __package__:
    from .api_global_budget import GLOBAL_GATE_VERSION, GlobalBudgetError, GlobalBudgetExceeded, GlobalBudgetGate
else:
    from api_global_budget import GLOBAL_GATE_VERSION, GlobalBudgetError, GlobalBudgetExceeded, GlobalBudgetGate


NUSD = 1_000_000_000
ALLOWED_MODELS = {"gpt-4o-mini", "gpt-4o-mini-2024-07-18"}
# Nanodollars per token: standard input $0.15/M, cached $0.075/M,
# output $0.60/M.  Reservation never assumes a cache discount.
INPUT_RATE, CACHED_RATE, OUTPUT_RATE = 150, 75, 600
_stage_local: ContextVar[str | None] = ContextVar("lightmem_api_stage", default=None)
_stages: Counter = Counter()
_stage_lock = threading.RLock()
_patch_lock = threading.RLock()
_active_meter = None


class MeteringError(RuntimeError):
    """Safe error: contains no request body, credential or provider message."""


class BudgetExceeded(MeteringError):
    pass


class UnresolvedCharge(MeteringError):
    pass


class IsolatedProviderError(MeteringError):
    """This arm is blocked after a metered provider error; no request will be replayed."""


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def stage(name: str):
    """Label calls; a unique active label also applies to newly spawned threads.

    Concurrent threads with different stages must each enter ``stage``.  An
    unlabeled worker faced with multiple active labels is rejected, not guessed.
    """
    if not isinstance(name, str) or not name or len(name) > 100:
        raise ValueError("Stage must be a short nonempty label.")
    token = _stage_local.set(name)
    with _stage_lock:
        _stages[name] += 1
    try:
        yield
    finally:
        _stage_local.reset(token)
        with _stage_lock:
            _stages[name] -= 1
            if not _stages[name]:
                del _stages[name]


def _stage_name() -> str:
    own = _stage_local.get()
    if own:
        return own
    with _stage_lock:
        labels = list(_stages)
    if len(labels) > 1:
        raise MeteringError("Cannot attribute unlabeled worker across multiple active stages.")
    return labels[0] if labels else "unclassified"


def _get(obj: Any, name: str, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _amount(value: float) -> int:
    amount = Decimal(str(value))
    if not amount.is_finite() or amount <= 0:
        raise ValueError("Budget must be finite and positive.")
    return int((amount * NUSD).to_integral_value(rounding=ROUND_FLOOR))


def _totals(data: dict) -> tuple[int, int, int]:
    spent = reserved = unknown = 0
    for item in data["entries"]:
        if item["status"] == "success":
            spent += item["actual_nusd"]
        elif item["status"] == "in_flight":
            reserved += item["reserved_nusd"]
        elif item["status"] == "unknown":
            unknown += item["reserved_nusd"]
    return spent, reserved, unknown


def _actual_usage(response):
    usage = _get(response, "usage")
    prompt, output = _get(usage, "prompt_tokens"), _get(usage, "completion_tokens")
    cached = _get(_get(usage, "prompt_tokens_details"), "cached_tokens", 0) or 0
    if any(type(n) is not int or n < 0 for n in (prompt, output, cached)) or cached > prompt:
        raise MeteringError("API response lacks valid actual usage; reservation remains unresolved.")
    if _get(response, "model") not in ALLOWED_MODELS:
        raise MeteringError("Response model has unrecognized pricing; reservation remains unresolved.")
    return ((prompt - cached) * INPUT_RATE + cached * CACHED_RATE + output * OUTPUT_RATE,
            {"prompt_tokens": prompt, "completion_tokens": output, "cached_prompt_tokens": cached})


def _global_call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except GlobalBudgetExceeded:
        raise BudgetExceeded("Global cumulative API cap cannot cover this reservation.") from None
    except GlobalBudgetError:
        raise MeteringError("Global API budget gate stopped or could not commit safely.") from None


class _Ledger:
    def __init__(self, path: Path, budget: float):
        self.path = Path(path)
        self.limit = _amount(budget)
        self.owner = uuid.uuid4().hex
        self.host = socket.gethostname()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as data:
            data["budget_nusd"] = self.limit
            # Never erase reservations after interruption.  Keep live requests
            # from other local processes in flight; dead/remote owners are unknown.
            for item in data["entries"]:
                if item["status"] != "in_flight":
                    continue
                alive = False
                if item.get("owner_host") == self.host:
                    try:
                        os.kill(item["owner_pid"], 0)
                        alive = True
                    except PermissionError:
                        alive = True
                    except (ProcessLookupError, KeyError):
                        pass
                if not alive:
                    item.update(status="unknown", recovery_reason="interrupted_owner", ended_at=_utc())

    @contextmanager
    def transaction(self):
        lock_path = self.path.with_name(self.path.name + ".lock")
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        with os.fdopen(fd, "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                if self.path.exists():
                    try:
                        data = json.loads(self.path.read_text())
                        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("entries"), list):
                            raise ValueError()
                        if type(data.get("budget_nusd")) is not int or data["budget_nusd"] < 0:
                            raise ValueError()
                        for item in data["entries"]:
                            if (not isinstance(item, dict)
                                    or item.get("status") not in {"success", "in_flight", "unknown"}
                                    or type(item.get("reserved_nusd")) is not int
                                    or item["reserved_nusd"] < 0
                                    or not isinstance(item.get("id"), str)
                                    or not isinstance(item.get("stage"), str)):
                                raise ValueError()
                            if item["status"] == "in_flight" and (
                                    type(item.get("owner_pid")) is not int or item["owner_pid"] <= 0
                                    or not isinstance(item.get("owner_host"), str)):
                                raise ValueError()
                            if item["status"] == "success" and (
                                    type(item.get("actual_nusd")) is not int
                                    or item["actual_nusd"] < 0
                                    or not isinstance(item.get("usage"), dict)):
                                raise ValueError()
                    except (ValueError, OSError):
                        raise MeteringError("Ledger is unreadable; no request can be sent.") from None
                else:
                    data = {"version": 1, "created_at": _utc(), "budget_nusd": self.limit, "entries": []}
                yield data
                data["updated_at"] = _utc()
                temporary = self.path.with_name(self.path.name + "." + uuid.uuid4().hex + ".tmp")
                temp_fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    with os.fdopen(temp_fd, "w") as stream:
                        json.dump(data, stream, indent=2)
                        stream.write("\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, self.path)
                    directory_fd = os.open(self.path.parent, os.O_RDONLY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
                finally:
                    temporary.unlink(missing_ok=True)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def reserve(self, metadata: dict) -> str:
        with self.transaction() as data:
            spent, reserved, unknown = _totals(data)
            if unknown:
                raise UnresolvedCharge("Unresolved billing reservation exists; reconcile it before sending more requests.")
            limit = min(self.limit, data["budget_nusd"])
            if spent + reserved + unknown + metadata["reserved_nusd"] > limit:
                raise BudgetExceeded("Cumulative API budget cannot cover this request's conservative reservation.")
            request_id = uuid.uuid4().hex
            data["entries"].append({
                "id": request_id, "status": "in_flight", "started_at": _utc(),
                "owner_id": self.owner, "owner_pid": os.getpid(), "owner_host": self.host,
                **metadata,
            })
            return request_id

    def unknown(self, request_id: str, reason: str):
        with self.transaction() as data:
            item = next(x for x in data["entries"] if x["id"] == request_id)
            # A settlement is authoritative even when a later local check fails.
            if item["status"] == "in_flight":
                item.update(status="unknown", error_type=reason, ended_at=_utc())
                return True
        return False

    def settle(self, request_id: str, response: Any, seconds: float):
        try:
            actual, usage = _actual_usage(response)
        except MeteringError:
            self.unknown(request_id, "MissingOrInvalidUsage")
            raise
        exceeded = False
        with self.transaction() as data:
            item = next(x for x in data["entries"] if x["id"] == request_id)
            item.update(
                status="success", actual_nusd=actual, ended_at=_utc(), elapsed_seconds=seconds,
                request_id=_get(response, "_request_id"), response_model=_get(response, "model"),
                usage=usage,
            )
            if actual > item["reserved_nusd"]:
                item["reservation_exceeded"] = True
                exceeded = True
        if exceeded:
            raise MeteringError("Actual usage exceeded the reservation; stop and inspect metering bounds.")

    def summary(self) -> dict:
        with self.transaction() as data:
            spent, reserved, unknown = _totals(data)
            counts = Counter(x["status"] for x in data["entries"])
            by_stage = {}
            for item in data["entries"]:
                stats = by_stage.setdefault(item["stage"], {"attempts": 0, "successful_requests": 0, "input_tokens": 0, "output_tokens": 0, "actual_usd": 0})
                stats["attempts"] += 1
                if item["status"] == "success":
                    stats["successful_requests"] += 1
                    stats["input_tokens"] += item["usage"]["prompt_tokens"]
                    stats["output_tokens"] += item["usage"]["completion_tokens"]
                    stats["actual_usd"] += item["actual_nusd"] / NUSD
            return {
                "budget_usd": min(self.limit, data["budget_nusd"]) / NUSD,
                "spent_usd": spent / NUSD, "in_flight_reserved_usd": reserved / NUSD,
                "unknown_reserved_usd": unknown / NUSD,
                "committed_usd": (spent + reserved + unknown) / NUSD,
                "successful_requests": counts["success"], "in_flight_requests": counts["in_flight"],
                "unknown_requests": counts["unknown"], "by_stage": by_stage,
            }


def _request_bounds(resource, kwargs: dict) -> tuple[dict, dict]:
    import tiktoken
    import openai._types as sdk_types

    absent_types = tuple(t for t in (getattr(sdk_types, "NotGiven", None), getattr(sdk_types, "Omit", None)) if isinstance(t, type))

    def present(value):
        return value is not None and not isinstance(value, absent_types)

    client = resource._client
    if str(client.base_url).rstrip("/") != "https://api.openai.com/v1":
        raise MeteringError("Meter supports only the official OpenAI endpoint.")
    if kwargs.get("model") not in ALLOWED_MODELS:
        raise MeteringError("Meter supports only the selected GPT-4o-mini model IDs.")
    if present(kwargs.get("stream")) and kwargs["stream"] is not False:
        raise MeteringError("Streaming requires a different usage collector and is disabled.")
    if any(present(kwargs.get(k)) and kwargs[k] for k in ("extra_body", "web_search_options", "audio", "prediction")):
        raise MeteringError("Unmetered body overrides, search, audio or prediction are disabled.")
    if present(kwargs.get("modalities")) and kwargs["modalities"] != ["text"]:
        raise MeteringError("Only text generation is supported by this budget.")
    if present(kwargs.get("service_tier")) and kwargs["service_tier"] not in {"default", "auto"}:
        raise MeteringError("Only standard-tier pricing is supported.")
    kwargs = dict(kwargs)
    kwargs["service_tier"] = "default"
    for field in ("messages", "tools", "functions"):
        if present(kwargs.get(field)):
            if isinstance(kwargs[field], (str, bytes, dict)):
                raise MeteringError("Request field must be a JSON sequence.")
            kwargs[field] = list(kwargs[field])
    messages = kwargs.get("messages")
    if not isinstance(messages, list) or not messages:
        raise MeteringError("A nonempty text-message list is required.")
    for message in messages:
        if not isinstance(message, dict):
            raise MeteringError("Messages must be JSON objects.")
        content = message.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise MeteringError("Only text message content is supported.")
        if isinstance(content, list) and any(not isinstance(p, dict) or p.get("type") != "text" or not isinstance(p.get("text"), str) for p in content):
            raise MeteringError("Image/audio input is outside this text-only budget.")
    cap = kwargs.get("max_completion_tokens")
    if present(cap) and present(kwargs.get("max_tokens")):
        raise MeteringError("Specify one output-token cap to avoid ambiguous billing bounds.")
    if not present(cap):
        cap = kwargs.get("max_tokens")
    n = kwargs.get("n", 1)
    if not present(n):
        n = 1
    if type(cap) is not int or not 1 <= cap <= 16384 or type(n) is not int or n < 1:
        raise MeteringError("An explicit valid output-token cap and completion count are required.")
    body = {k: v for k, v in kwargs.items() if k not in {"extra_headers", "extra_query", "timeout"} and present(v)}
    try:
        serialized = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    except (ValueError, TypeError):
        raise MeteringError("Request body cannot be conservatively token-counted.") from None
    count = len(tiktoken.get_encoding("o200k_base").encode(serialized, disallowed_special=()))
    # Byte length is an additional conservative bound for arbitrary UTF-8 text;
    # overhead covers chat framing and tool-schema serialization. Nothing is saved.
    prompt_bound = max(count * 2 + 512 + 64 * len(messages), len(serialized.encode()) + 1024 + 128 * len(messages))
    metadata = {
        "stage": _stage_name(), "model": kwargs["model"],
        "estimated_serialized_tokens": count, "prompt_token_reserve": prompt_bound,
        "output_token_reserve": cap * n,
        "reserved_nusd": prompt_bound * INPUT_RATE + cap * n * OUTPUT_RATE,
        "sdk_retries": 0,
    }
    return kwargs, metadata


class APIMeter:
    def __init__(self, ledger_path: Path, budget_usd: float):
        self.ledger_path = Path(ledger_path)
        self.global_gate = _global_call(GlobalBudgetGate.from_environment)
        self.ledger = _Ledger(self.ledger_path, budget_usd)
        self._state_lock = threading.RLock()
        self.hard_stop_reason = None
        self.isolated_provider_failure = False
        self.failures = []
        self._global_ids = {}

    def fail(self, exc: BaseException, *, isolated=False):
        label = type(exc).__name__
        with self._state_lock:
            self.isolated_provider_failure = isolated and (
                self.hard_stop_reason is None or self.isolated_provider_failure)
            self.hard_stop_reason = self.hard_stop_reason or label
            self.failures.append(label)
            if self.global_gate is not None and not self.isolated_provider_failure:
                _global_call(self.global_gate.fail, label)

    def assert_healthy(self):
        if self.global_gate is not None:
            _global_call(self.global_gate.assert_healthy)
        with self._state_lock:
            if self.isolated_provider_failure:
                raise IsolatedProviderError("This arm is stopped; its provider reservation is retained.")
            if self.hard_stop_reason:
                raise MeteringError(f"Meter stopped after {self.hard_stop_reason}; stage must remain incomplete.")
        summary = self.summary()
        if summary["unknown_requests"]:
            raise UnresolvedCharge("Unresolved billing reservation exists; stage must remain incomplete.")
        if summary["in_flight_requests"]:
            raise MeteringError("Requests remain in flight; stage must remain incomplete.")
        if summary["committed_usd"] > summary["budget_usd"]:
            raise BudgetExceeded("Committed usage exceeds this ledger's cumulative cap.")

    def summary(self) -> dict:
        return self.ledger.summary()

    def prepare(self, resource, args, kwargs):
        if args:
            raise MeteringError("Only keyword chat-completion arguments are supported.")
        prepared, metadata = _request_bounds(resource, kwargs)
        # with_options shares the transport while disabling all SDK-internal retries.
        effective = resource._client.with_options(max_retries=0).chat.completions
        with self._state_lock:
            if self.isolated_provider_failure:
                raise IsolatedProviderError("This arm is stopped; no further request was sent.")
            if self.hard_stop_reason:
                raise MeteringError("Meter has stopped; no further request was sent.")
            global_id = None
            if self.global_gate is not None:
                global_id = _global_call(self.global_gate.reserve,
                    run_tag=str(self.ledger_path.parent.absolute()), stage=metadata["stage"],
                    model=metadata["model"], reserved_nusd=metadata["reserved_nusd"])
            try:
                request_id = self.ledger.reserve(metadata)
            except BaseException:
                if global_id is not None:
                    _global_call(self.global_gate.cancel, global_id)
                raise
            if global_id is not None:
                self._global_ids[request_id] = global_id
        return effective, prepared, request_id

    def settle(self, request_id, response, seconds):
        # Always attempt both settlements: one ledger failing must not hide a
        # provider's known usage in the other ledger.
        failures = []
        global_id = self._global_ids.get(request_id)
        if global_id is not None:
            try:
                try:
                    actual, usage = _actual_usage(response)
                except MeteringError:
                    _global_call(self.global_gate.unknown, global_id, "MissingOrInvalidUsage")
                    raise
                _global_call(self.global_gate.settle, global_id, actual, usage)
            except BaseException as exc:
                failures.append(exc)
        try:
            self.ledger.settle(request_id, response, seconds)
        except BaseException as exc:
            failures.append(exc)
        if failures:
            raise failures[0]
        self._global_ids.pop(request_id, None)

    def unknown(self, request_id, reason, *, dispatched_transient=False):
        global_id = self._global_ids.get(request_id)
        global_isolated = False
        try:
            if global_id is not None:
                global_isolated = _global_call(self.global_gate.unknown, global_id, reason,
                    dispatched_transient=dispatched_transient)
        finally:
            local_retained = self.ledger.unknown(request_id, reason)
        return global_isolated and local_retained

    def record_failure(self, request_id, exc, *, dispatched_transient):
        # Serialize this transition with reserving requests in the same arm.
        # Collateral unsent calls cannot reopen the meter or stop other arms.
        with self._state_lock:
            isolated = request_id is None and type(exc) is IsolatedProviderError and self.isolated_provider_failure
            try:
                if request_id is not None:
                    isolated = self.unknown(request_id, type(exc).__name__, dispatched_transient=dispatched_transient)
            finally:
                self.fail(exc, isolated=isolated)
            return self.isolated_provider_failure


@contextmanager
def metered_openai(ledger_path: Path, budget_usd: float):
    """Meter all sync/async SDK chat calls in this process.

    Use one context per process. The same ledger can be shared by multiple
    processes. budget_usd is a cumulative ledger cap, not a per-run allowance.
    An explicit larger cap can be supplied for a later authorized run; spending
    and unresolved reservations are never reset. Fixed prices exclude GPU costs.

    Only direct, nonstreaming text ``chat.completions.create`` calls are covered;
    embeddings, Responses, Batch and SDK raw-response wrappers are unsupported.
    The cap uses deliberately conservative token reservations, so it may stop
    before the provider's actual spend reaches the cap. A timeout/cancellation
    or missing usage blocks further requests by default. In the opt-in shared
    policy, only specific dispatched provider or transport failures can stop the
    affected arm while unrelated work continues. The full reservation is retained.
    Use this ledger only for the authorized experiment;
    it is not a provider-enforced account-wide billing limit.
    """
    global _active_meter
    from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
    from openai.resources.chat.completions import Completions, AsyncCompletions

    def failed(meter, identifier, exc, dispatched):
        kind = type(exc)
        transient = dispatched and (
            kind in (APIConnectionError, APITimeoutError)
            or (kind is InternalServerError and 500 <= exc.status_code <= 599)
            or (kind is RateLimitError and exc.status_code == 429))
        if meter.record_failure(identifier, exc, dispatched_transient=transient):
            if kind is IsolatedProviderError:
                raise exc
            raise IsolatedProviderError(f"API call failed ({kind.__name__}); billing reservation retained for this arm.") from None
        if isinstance(exc, MeteringError) or not isinstance(exc, Exception):
            raise exc
        raise MeteringError(f"API call failed ({kind.__name__}); billing reservation retained.") from None

    with _patch_lock:
        if _active_meter is not None:
            raise MeteringError("Only one metering context may be active in a process.")
        meter = APIMeter(Path(ledger_path), budget_usd)
        original_sync, original_async = Completions.create, AsyncCompletions.create

        @functools.wraps(original_sync)
        def sync_create(resource, *args, **kwargs):
            identifier = None
            dispatched = False
            try:
                effective, prepared, identifier = meter.prepare(resource, args, kwargs)
                started = time.monotonic()
                dispatched = True
                response = original_sync(effective, **prepared)
                dispatched = False
                meter.settle(identifier, response, time.monotonic() - started)
                return response
            except BaseException as exc:
                failed(meter, identifier, exc, dispatched)

        @functools.wraps(original_async)
        async def async_create(resource, *args, **kwargs):
            identifier = None
            dispatched = False
            try:
                effective, prepared, identifier = meter.prepare(resource, args, kwargs)
                started = time.monotonic()
                dispatched = True
                response = await original_async(effective, **prepared)
                dispatched = False
                meter.settle(identifier, response, time.monotonic() - started)
                return response
            except BaseException as exc:
                failed(meter, identifier, exc, dispatched)

        Completions.create, AsyncCompletions.create = sync_create, async_create
        _active_meter = meter
    try:
        yield meter
        meter.assert_healthy()
    finally:
        with _patch_lock:
            Completions.create, AsyncCompletions.create = original_sync, original_async
            _active_meter = None
