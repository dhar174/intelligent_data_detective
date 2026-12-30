"""Budget accounting and transport for the strict proof kernel."""

from __future__ import annotations

from contextlib import closing
from contextvars import ContextVar
from dataclasses import dataclass
from importlib import import_module
import json
from pathlib import Path
import re
import socket
import sqlite3
import sys
from threading import Lock

import httpx

from idd_proof import ProofError, atomic_json, hashes


ATTEMPT_NANOUSD = 5_000_000_000
CAMPAIGN_NANOUSD = 10_000_000_000
MAX_ATTEMPTS = CAMPAIGN_NANOUSD // ATTEMPT_NANOUSD
POLICY = "openai-standard-2026-12-21"
CONTEXT_TOKENS = 1_050_000
MAX_OUTPUT_TOKENS = 16_384
# Long-context Standard rates plus 10%. OpenAI prices images as input tokens for
# these models. Explicit-only caching without breakpoints prevents cache writes.
CHAT_RATES = {"gpt-6.1-terra": (2200, 8250), "gpt-6-luna": (220, 825)}
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_RATE = 22
RESPONSES = "/v1/responses"
EMBEDDINGS = "/v1/embeddings"
API_URL = "https://api.openai.com"
KERNEL_BOUNDARY = "fixed-tools-and-reserved-transport-v1"

_transport_ledger = ContextVar("idd_reserved_transport", default=None)
_kernel_ledger = None


def kernel_boundary_active():
    return _kernel_ledger is not None


def refuse_dynamic_tool():
    if _kernel_ledger is not None:
        raise _kernel_ledger.fail("BUDGET_DYNAMIC_TOOL_REFUSED")


def install_kernel_boundary(ledger):
    """Gate Python network and process operations in the pinned kernel."""
    global _kernel_ledger
    if _kernel_ledger is not None:
        raise ledger.fail("BUDGET_KERNEL_BOUNDARY_ALREADY_INSTALLED")

    probe = object()
    installed = False

    def guard(event, args):
        nonlocal installed
        if event == "idd.proof.audit_probe" and args == (probe,):
            installed = True
        elif event in {
            "subprocess.Popen", "os.system", "os.startfile", "os.startfile/2",
            "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.forkpty",
        }:
            raise ledger.fail("BUDGET_PROCESS_REFUSED")
        elif event == "socket.getaddrinfo":
            # asyncio may resolve on a worker thread. Only the fixed provider
            # hostname may be resolved. Opening a connection is gated below.
            if args[0] not in ("api.openai.com", b"api.openai.com"):
                raise ledger.fail("BUDGET_NETWORK_REFUSED")
        elif event in {"socket.gethostbyname", "socket.gethostbyname_ex",
                       "socket.gethostbyaddr", "socket.getnameinfo",
                       "socket.sendto", "socket.sendmsg"}:
            raise ledger.fail("BUDGET_NETWORK_REFUSED")
        elif (
            event == "socket.connect"
            or event == "socket.__new__" and args[1] in (socket.AF_INET, socket.AF_INET6)
        ):
            if _transport_ledger.get() is not ledger:
                raise ledger.fail("BUDGET_NETWORK_REFUSED")

    sys.addaudithook(guard)
    sys.audit("idd.proof.audit_probe", probe)
    if not installed:
        raise ledger.fail("BUDGET_KERNEL_BOUNDARY_UNAVAILABLE")
    _kernel_ledger = ledger


class BudgetError(ProofError):
    """Controlled code for refusals and uncertain accounting."""


def token_count(value, maximum):
    if type(value) is not int or not 0 <= value <= maximum:
        raise BudgetError("BUDGET_USAGE_UNAVAILABLE")
    return value


@dataclass(frozen=True)
class Quote:
    model: str
    input_limit: int
    output_limit: int
    input_rate: int
    output_rate: int
    stream: bool = False

    @property
    def maximum(self):
        return self.input_limit * self.input_rate + self.output_limit * self.output_rate


class Ledger:
    def __init__(self, receipt, limit=ATTEMPT_NANOUSD):
        self.receipt = Path(receipt)
        self.limit = limit
        self.lock = Lock()
        self.reserved = {}
        self.settled = 0
        self.requests = 0
        self.failure = None
        self.responses = {}
        self._save()

    def _save(self):
        try:
            atomic_json(
                self.receipt,
                {
                    "policy": POLICY,
                    "limit_nanousd": self.limit,
                    "settled_upper_nanousd": self.settled,
                    "reserved_nanousd": sum(q.maximum for q in self.reserved.values()),
                    "pending_requests": len(self.reserved),
                    "admitted_requests": self.requests,
                    "failure": self.failure,
                },
            )
        except OSError as exc:
            self.failure = self.failure or "BUDGET_RECEIPT_UNAVAILABLE"
            raise BudgetError(self.failure) from exc

    def _fail(self, code):
        self.failure = self.failure or code
        self._save()
        return BudgetError(self.failure)

    def fail(self, code):
        with self.lock:
            return self._fail(code)

    def reserve(self, quote, previous_id=None):
        with self.lock:
            if self.failure:
                raise BudgetError(self.failure)
            if previous_id is not None and self.responses.get(previous_id) != quote.model:
                raise self._fail("BUDGET_UNOWNED_RESPONSE")
            if (
                self.settled + sum(q.maximum for q in self.reserved.values()) + quote.maximum
                > self.limit
            ):
                raise self._fail("BUDGET_LIMIT_REACHED")
            self.requests += 1
            self.reserved[self.requests] = quote
            self._save()
            return self.requests

    def settle(self, reservation, response):
        with self.lock:
            quote = self.reserved[reservation]
            try:
                response_id, cost = accounted_cost(quote, response)
                if response_id is not None:
                    if response_id in self.responses:
                        raise BudgetError("BUDGET_DUPLICATE_RESPONSE")
                    self.responses[response_id] = quote.model
            except BudgetError as exc:
                raise self._fail(str(exc)) from exc
            except (TypeError, KeyError, AttributeError) as exc:
                raise self._fail("BUDGET_USAGE_UNAVAILABLE") from exc
            self.settled += cost
            del self.reserved[reservation]
            self._save()


def accounted_cost(quote, response):
    model = response["model"]
    if not isinstance(model, str) or not re.fullmatch(
        re.escape(quote.model) + r"(?:-\d{4}-\d{2}-\d{2})?", model
    ):
        raise BudgetError("BUDGET_RESPONSE_MODEL")
    usage = response["usage"]
    if quote.model == EMBEDDING_MODEL:
        tokens = token_count(usage["prompt_tokens"], quote.input_limit)
        if (
            response.get("object") != "list"
            or token_count(usage["total_tokens"], tokens) != tokens
        ):
            raise BudgetError("BUDGET_EMBEDDING_USAGE")
        return None, tokens * quote.input_rate

    if (
        response["status"] != "completed"
        or response.get("error") is not None
        or response.get("incomplete_details") is not None
        or response.get("service_tier") not in ("default", "standard")
        or any(
            item.get("type") not in {"reasoning", "message", "function_call"}
            for item in response["output"]
        )
    ):
        raise BudgetError("BUDGET_RESPONSE_INCOMPLETE_OR_UNPRICED")
    if any(
        part.get("type") == "refusal"
        for item in response["output"]
        if item.get("type") == "message"
        for part in item.get("content", ())
    ):
        raise BudgetError("BUDGET_PROVIDER_REFUSAL")
    inputs = token_count(usage["input_tokens"], quote.input_limit)
    outputs = token_count(usage["output_tokens"], quote.output_limit)
    token_count(usage["output_tokens_details"]["reasoning_tokens"], outputs)
    details = usage["input_tokens_details"]
    token_count(details["cached_tokens"], inputs)
    if (
        details.get("cache_write_tokens", 0) != 0
        or any((details.get("cache_write_tokens_details") or {}).values())
        or token_count(usage["total_tokens"], inputs + outputs) != inputs + outputs
    ):
        raise BudgetError("BUDGET_RESPONSE_USAGE")
    response_id = response["id"]
    if not isinstance(response_id, str) or not re.fullmatch(
        r"resp_[A-Za-z0-9_-]{1,160}", response_id
    ):
        raise BudgetError("BUDGET_RESPONSE_ID")
    return response_id, inputs * quote.input_rate + outputs * quote.output_rate


def embedding_tokens(value):
    # The API caps each embedding input at 8192 tokens and each request at
    # 300,000. Pre-tokenized arrays have an exact length. Text uses the cap.
    if isinstance(value, str):
        if value:
            return 8192
    elif isinstance(value, list) and 0 < len(value) <= 8192:
        if all(type(token) is int and token >= 0 for token in value):
            return len(value)
    raise BudgetError("BUDGET_EMBEDDING_INPUT")


def embedding_quote(body):
    if (
        set(body) - {"model", "input", "dimensions", "encoding_format"}
        or body["model"] != EMBEDDING_MODEL
        or body.get("dimensions", 1536) != 1536
        or body.get("encoding_format", "float") not in ("float", "base64")
    ):
        raise BudgetError("BUDGET_EMBEDDING_OPTIONS")
    inputs = body["input"]
    if isinstance(inputs, str) or (
        isinstance(inputs, list) and inputs and type(inputs[0]) is int
    ):
        inputs = [inputs]
    if not isinstance(inputs, list) or not 0 < len(inputs) <= 2048:
        raise BudgetError("BUDGET_EMBEDDING_INPUT")
    tokens = min(300_000, sum(embedding_tokens(item) for item in inputs))
    return Quote(EMBEDDING_MODEL, tokens, 0, EMBEDDING_RATE, 0)


def check_response_input(value):
    if isinstance(value, str):
        return
    if not isinstance(value, list):
        raise BudgetError("BUDGET_RESPONSE_INPUT")
    for item in value:
        kind = item.get("type", "message" if "role" in item else None)
        if kind == "function_call_output":
            check_content(item["output"], tool_output=True)
            continue
        if kind in {"function_call", "reasoning"}:
            continue
        if kind != "message" or item.get("role") not in (
            "user", "assistant", "system", "developer"
        ):
            raise BudgetError("BUDGET_RESPONSE_INPUT")
        check_content(item["content"])


def check_content(content, *, tool_output=False):
    if isinstance(content, str):
        return
    if not isinstance(content, list):
        raise BudgetError("BUDGET_RESPONSE_INPUT")
    for part in content:
        if (
            part["type"] == "input_text"
            and not set(part) - {"type", "text"}
            and isinstance(part.get("text"), str)
        ):
            continue
        if not tool_output and part["type"] in ("output_text", "refusal"):
            continue
        if part["type"] == "input_image" and (
            not set(part) - {"type", "detail", "image_url"}
            and re.fullmatch(
                r"data:image/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/]+={0,2}",
                part.get("image_url", ""),
            )
        ):
            continue
        raise BudgetError("BUDGET_RESPONSE_INPUT")


def response_quote(body):
    if set(body) - {
        "model", "input", "instructions", "reasoning", "text", "tools", "tool_choice",
        "stream", "stream_options", "parallel_tool_calls", "previous_response_id",
        "include", "store", "max_output_tokens", "truncation", "service_tier",
        "prompt_cache_key",
    }:
        raise BudgetError("BUDGET_RESPONSE_OPTIONS")
    if (
        body.get("truncation", "disabled") != "disabled"
        or body.get("service_tier", "default") != "default"
        or type(body.get("stream", False)) is not bool
        or set(body.get("include", ())) - {"reasoning.encrypted_content"}
        or set(body.get("reasoning", {})) - {"effort", "summary"}
        or set(body.get("text", {})) - {"format", "verbosity"}
        or any(
            t.get("type") != "function"
            or set(t) - {"type", "name", "description", "parameters", "strict"}
            for t in body.get("tools", ())
        )
    ):
        raise BudgetError("BUDGET_RESPONSE_OPTIONS")
    choice = body.get("tool_choice", "auto")
    if isinstance(choice, dict):
        if set(choice) != {"type", "name"} or choice["type"] != "function":
            raise BudgetError("BUDGET_RESPONSE_OPTIONS")
    elif choice not in ("auto", "none", "required"):
        raise BudgetError("BUDGET_RESPONSE_OPTIONS")
    check_response_input(body["input"])
    # Reject explicit markers or override options at any depth, including in
    # nested structured inputs. Model-generated strings are just data here.
    def check_cache_options(value):
        if isinstance(value, dict):
            if {"prompt_cache_breakpoint", "prompt_cache_options"} & value.keys():
                raise BudgetError("BUDGET_CACHE_BREAKPOINT")
            for child in value.values():
                check_cache_options(child)
        elif isinstance(value, list):
            for child in value:
                check_cache_options(child)

    check_cache_options(body)
    output = body.get("max_output_tokens", MAX_OUTPUT_TOKENS)
    if type(output) is not int or output <= 0:
        raise BudgetError("BUDGET_OUTPUT_LIMIT")
    output = min(output, MAX_OUTPUT_TOKENS)
    model = body["model"]
    rates = CHAT_RATES[model]
    body.update(
        max_output_tokens=output,
        truncation="disabled",
        service_tier="default",
        prompt_cache_options={"mode": "explicit", "ttl": "30m"},
    )
    return Quote(model, CONTEXT_TOKENS, output, *rates, stream=body.get("stream", False))


def admitted_request(ledger, request):
    try:
        url = request.url
        if (
            request.method != "POST"
            or url.scheme != "https"
            or url.host != "api.openai.com"
            or url.port not in (None, 443)
            or url.userinfo or url.query or url.fragment
            or request.headers.get("x-stainless-retry-count", "0") != "0"
            or url.path not in (RESPONSES, EMBEDDINGS)
        ):
            raise BudgetError("BUDGET_ENDPOINT_OR_RETRY_REFUSED")
        body = json.loads(request.content)
        quote = response_quote(body) if url.path == RESPONSES else embedding_quote(body)
        prior = body.get("previous_response_id")
        if prior is not None and not isinstance(prior, str):
            raise BudgetError("BUDGET_UNOWNED_RESPONSE")
        headers = request.headers.copy()
        headers.pop("content-length", None)
        headers["accept-encoding"] = "identity"
        bounded = httpx.Request(
            "POST", url, headers=headers, json=body, extensions=request.extensions
        )
    except BudgetError as exc:
        raise ledger.fail(str(exc)) from exc
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError) as exc:
        raise ledger.fail("BUDGET_REQUEST_UNRECOGNIZED") from exc
    return bounded, ledger.reserve(quote, prior), quote.stream


def check_headers(ledger, response, streamed):
    expected = "text/event-stream" if streamed else "application/json"
    if (
        response.status_code != 200
        or response.headers.get("content-type", "").split(";", 1)[0] != expected
        or response.headers.get("content-encoding", "identity") != "identity"
    ):
        raise ledger.fail("BUDGET_PROVIDER_HTTP_FAILURE")


class EventReceipt:
    """Read accounting fields from SSE while forwarding original bytes."""

    def __init__(self, ledger, reservation):
        self.ledger = ledger
        self.reservation = reservation
        self.buffer = b""
        self.lines = []
        self.count = 0
        self.completed = None
        self.finished = False

    def feed(self, chunk):
        parts = (self.buffer + chunk).split(b"\n")
        self.buffer = parts.pop()
        for raw in parts:
            line = raw.rstrip(b"\r")
            if line.startswith(b"data:"):
                self.lines.append(line[5:].lstrip(b" "))
                self.count += len(line)
            elif not line and self.lines:
                payload = b"\n".join(self.lines)
                self.lines.clear()
                self.count = 0
                if payload != b"[DONE]":
                    record = json.loads(payload)
                    kind = record.get("type")
                    if kind in {"response.failed", "response.incomplete", "error"}:
                        raise self.ledger.fail("BUDGET_PROVIDER_STREAM_FAILURE")
                    if kind == "response.completed":
                        if self.completed is not None:
                            raise self.ledger.fail("BUDGET_DUPLICATE_RESPONSE")
                        self.completed = record["response"]
            if self.count > 16 * 1024 * 1024:
                raise self.ledger.fail("BUDGET_RESPONSE_TOO_LARGE")
        if len(self.buffer) + self.count > 16 * 1024 * 1024:
            raise self.ledger.fail("BUDGET_RESPONSE_TOO_LARGE")

    def finish(self):
        if not self.finished:
            self.finished = True
            if self.completed is None or self.buffer or self.lines:
                raise self.ledger.fail("BUDGET_STREAM_USAGE_UNAVAILABLE")
            self.ledger.settle(self.reservation, self.completed)

    def failure(self):
        self.finished = True
        return self.ledger.fail("BUDGET_TRANSPORT_UNCERTAIN")


class SyncEvents(httpx.SyncByteStream):
    def __init__(self, inner, receipt):
        self.inner, self.receipt = inner, receipt

    def __iter__(self):
        try:
            for chunk in self.inner:
                self.receipt.feed(chunk)
                yield chunk
            self.receipt.finish()
        except GeneratorExit:
            raise
        except BaseException as exc:
            raise self.receipt.failure() from exc

    def close(self):
        try:
            self.receipt.finish()
        finally:
            self.inner.close()


class AsyncEvents(httpx.AsyncByteStream):
    def __init__(self, inner, receipt):
        self.inner, self.receipt = inner, receipt

    async def __aiter__(self):
        try:
            async for chunk in self.inner:
                self.receipt.feed(chunk)
                yield chunk
            self.receipt.finish()
        except GeneratorExit:
            raise
        except BaseException as exc:
            raise self.receipt.failure() from exc

    async def aclose(self):
        try:
            self.receipt.finish()
        finally:
            await self.inner.aclose()


class BudgetTransport(httpx.BaseTransport):
    def __init__(self, ledger, inner):
        self.ledger, self.inner = ledger, inner

    def handle_request(self, request):
        bounded, reservation, streamed = admitted_request(self.ledger, request)
        response = None
        try:
            token = _transport_ledger.set(self.ledger)
            try:
                response = self.inner.handle_request(bounded)
            finally:
                _transport_ledger.reset(token)
            check_headers(self.ledger, response, streamed)
            if streamed:
                response.stream = SyncEvents(
                    response.stream, EventReceipt(self.ledger, reservation)
                )
            else:
                self.ledger.settle(reservation, json.loads(response.read()))
            return response
        except BaseException as exc:
            try:
                raise self.ledger.fail("BUDGET_TRANSPORT_UNCERTAIN") from exc
            finally:
                if response is not None:
                    response.close()

    def close(self):
        self.inner.close()


class AsyncBudgetTransport(httpx.AsyncBaseTransport):
    def __init__(self, ledger, inner):
        self.ledger, self.inner = ledger, inner

    async def handle_async_request(self, request):
        bounded, reservation, streamed = admitted_request(self.ledger, request)
        response = None
        try:
            token = _transport_ledger.set(self.ledger)
            try:
                response = await self.inner.handle_async_request(bounded)
            finally:
                _transport_ledger.reset(token)
            check_headers(self.ledger, response, streamed)
            if streamed:
                response.stream = AsyncEvents(
                    response.stream, EventReceipt(self.ledger, reservation)
                )
            else:
                self.ledger.settle(reservation, json.loads(await response.aread()))
            return response
        except BaseException as exc:
            try:
                raise self.ledger.fail("BUDGET_TRANSPORT_UNCERTAIN") from exc
            finally:
                if response is not None:
                    await response.aclose()

    async def aclose(self):
        await self.inner.aclose()


def install_sdk_guard(ledger, sync_inner=None, async_inner=None):
    """Wire all OpenAI SDK constructors before the pinned notebook runs."""
    import openai
    from openai._base_client import AsyncAPIClient, SyncAPIClient
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from tavily import TavilyClient

    configurations = (
        (
            SyncAPIClient, openai.OpenAI, httpx.Client, BudgetTransport,
            sync_inner if sync_inner is not None else httpx.HTTPTransport(retries=0),
        ),
        (
            AsyncAPIClient, openai.AsyncOpenAI, httpx.AsyncClient, AsyncBudgetTransport,
            async_inner if async_inner is not None else httpx.AsyncHTTPTransport(retries=0),
        ),
    )
    for cls, sdk, client, transport, inner in configurations:
        if not issubclass(sdk, cls):
            raise ledger.fail("BUDGET_SDK_UNRECOGNIZED")
        guarded = client(
            transport=transport(ledger, inner), trust_env=False, follow_redirects=False
        )
        original = cls.__init__

        def guarded_init(self, *, _original=original, _guarded=guarded, **kwargs):
            if str(kwargs.get("base_url", "")).rstrip("/") != API_URL + "/v1":
                raise ledger.fail("BUDGET_ENDPOINT_OR_RETRY_REFUSED")
            kwargs["http_client"] = _guarded
            kwargs["max_retries"] = 0
            _original(self, **kwargs)
            if self._client is not _guarded or self.max_retries != 0:
                raise ledger.fail("BUDGET_SDK_UNRECOGNIZED")

        cls.__init__ = guarded_init
        # A construction-only canary verifies the actual SDK/HTTP client
        # contract without accessing the process credential or sending traffic.
        probe = sdk(api_key="proof-transport-canary", base_url=API_URL + "/v1")
        if probe._client is not guarded or probe.max_retries != 0:
            raise ledger.fail("BUDGET_SDK_UNRECOGNIZED")

    # Avoid implicit tokenizer downloads. The embeddings endpoint enforces its
    # per-input token limit and the transport reserves against that limit.
    original_embedding = OpenAIEmbeddings.__init__

    def guarded_embeddings(self, **kwargs):
        kwargs["check_embedding_ctx_length"] = False
        original_embedding(self, **kwargs)

    OpenAIEmbeddings.__init__ = guarded_embeddings

    # The guarded HTTP transports own socket setup. Avoid LangChain's local
    # socket option probe while it constructs a chat client under the boundary.
    if "http_socket_options" in ChatOpenAI.model_fields:
        original_chat = ChatOpenAI.__init__

        def guarded_chat(self, **kwargs):
            kwargs["http_socket_options"] = ()
            original_chat(self, **kwargs)

        ChatOpenAI.__init__ = guarded_chat

    def refuse_tavily(self, *args, **kwargs):
        raise ledger.fail("BUDGET_UNPRICED_PROVIDER")

    TavilyClient.__init__ = refuse_tavily


def install_kernel_guard(receipt):
    path = Path(receipt)
    if path.exists():
        raise BudgetError("BUDGET_RECEIPT_ALREADY_EXISTS")
    ledger = Ledger(path)
    install_sdk_guard(ledger)
    # urllib3 checks whether it can bind IPv6 loopback at import time. Resolve
    # this trusted dependency before the boundary, alongside SDK initialization.
    import_module("urllib3.util.connection")
    install_kernel_boundary(ledger)
    module = Path(__file__).resolve()
    return {
        "policy": POLICY,
        "limit_nanousd": ledger.limit,
        "sdk_max_retries": 0,
        "kernel_boundary": KERNEL_BOUNDARY,
        "module_path": str(module),
        "module_sha256": hashes(module.read_bytes())["raw_sha256"],
    }


def read_receipt(path, *, require_idle=False):
    try:
        data = json.loads(Path(path).read_bytes())
        if (
            data["policy"] != POLICY
            or data["limit_nanousd"] != ATTEMPT_NANOUSD
            or token_count(data["settled_upper_nanousd"], ATTEMPT_NANOUSD)
            + token_count(data["reserved_nanousd"], ATTEMPT_NANOUSD) > ATTEMPT_NANOUSD
        ):
            raise BudgetError("BUDGET_RECEIPT_INVALID")
        if data["failure"]:
            raise BudgetError("BUDGET_GUARD_STOPPED")
        if require_idle and (data["pending_requests"] or data["reserved_nanousd"]):
            raise BudgetError("BUDGET_PENDING_AT_COMPLETION")
        return data
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise BudgetError("BUDGET_RECEIPT_INVALID") from exc


def claim_attempt(path, attempt_id, sha, scenario, approved_first, approved_retry=None):
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS attempts "
            "(id TEXT PRIMARY KEY, sha TEXT NOT NULL, scenario TEXT NOT NULL, status TEXT NOT NULL)"
        )
        history = db.execute(
            "SELECT id, sha, scenario, status FROM attempts ORDER BY rowid"
        ).fetchall()
        if len(history) >= MAX_ATTEMPTS:
            raise BudgetError("BUDGET_CAMPAIGN_EXHAUSTED")
        if not history:
            if (
                scenario != "retail_orders"
                or approved_first is not None
                or approved_retry is not None
            ):
                raise BudgetError("BUDGET_FIRST_ATTEMPT_MUST_BE_RETAIL")
        elif approved_retry is not None:
            previous_id, previous_sha, previous_scenario, previous_status = history[0]
            if (
                approved_first is not None
                or previous_id != approved_retry
                or previous_sha == sha
                or previous_scenario != "retail_orders"
                or previous_status != "FAILED"
                or scenario != "retail_orders"
            ):
                raise BudgetError("BUDGET_CAMPAIGN_RETRY_REFUSED")
        elif (
            history != [(approved_first, sha, "retail_orders", "VALIDATED")]
            or scenario != "sample_dirty"
        ):
            raise BudgetError("BUDGET_CAMPAIGN_STOPPED")
        db.execute("INSERT INTO attempts VALUES (?, ?, ?, 'RUNNING')", (attempt_id, sha, scenario))
        db.commit()


def finish_attempt(path, attempt_id, passed):
    with closing(sqlite3.connect(path)) as db, db:
        updated = db.execute(
            "UPDATE attempts SET status = ? WHERE id = ? AND status = 'RUNNING'",
            ("VALIDATED" if passed else "FAILED", attempt_id),
        )
        if updated.rowcount != 1:
            raise BudgetError("BUDGET_CAMPAIGN_UPDATE_FAILED")
