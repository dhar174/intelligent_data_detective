"""No-key regressions for CP5 request admission and campaign accounting."""

import asyncio
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier, Event

import httpx
import pytest

import idd_proof_budget as budget
from idd_proof import MODEL_ROLES, NOTEBOOK


BASE = budget.API_URL + "/v1"
TERRA = "gpt-6.1-terra"


def provider_response(response_id="resp_mock", **changes):
    result = {
        "id": response_id,
        "object": "response",
        "created_at": 0,
        "model": TERRA,
        "status": "completed",
        "output": [],
        "service_tier": "default",
        "usage": {
            "input_tokens": 11,
            "output_tokens": 7,
            "output_tokens_details": {"reasoning_tokens": 4},
            "input_tokens_details": {"cached_tokens": 2},
            "total_tokens": 18,
        },
    }
    return {**result, **changes}


def make_client(ledger, callback):
    transport = budget.BudgetTransport(ledger, httpx.MockTransport(callback))
    return httpx.Client(transport=transport, trust_env=False)


def receipt(ledger):
    return json.loads(ledger.receipt.read_bytes())


def test_request_reserved_before_send_and_settled_from_provider_usage(tmp_path):
    ledger = budget.Ledger(tmp_path / "budget.json")

    def receiver(request):
        sent = json.loads(request.content)
        assert sent["max_output_tokens"] == budget.MAX_OUTPUT_TOKENS
        assert sent["prompt_cache_options"] == {"mode": "explicit", "ttl": "30m"}
        assert sent["truncation"] == "disabled" and sent["service_tier"] == "default"
        assert sent["tools"] == [{"type": "function", "name": "local_df_tool"}]
        before = receipt(ledger)
        assert before["pending_requests"] == 1 and before["reserved_nanousd"] > 2_000_000_000
        return httpx.Response(200, json=provider_response())

    with make_client(ledger, receiver) as client:
        response = client.post(
            BASE + "/responses",
            json={
                "model": TERRA,
                "input": "Synthetic dataframe prompt",
                "max_output_tokens": 80_000,
                "tools": [{"type": "function", "name": "local_df_tool"}],
            },
        )
    assert response.json()["id"] == "resp_mock"
    state = budget.read_receipt(ledger.receipt, require_idle=True)
    assert state["settled_upper_nanousd"] == 11 * 2200 + 7 * 8250
    assert state["reserved_nanousd"] == 0


def test_concurrent_requests_share_one_atomic_budget_and_refusal_latches(tmp_path):
    ledger = budget.Ledger(tmp_path / "budget.json")
    admitted = Barrier(3)
    release = Event()
    requests = []

    def receiver(request):
        requests.append(request)
        admitted.wait(timeout=10)
        assert release.wait(10)
        name = json.loads(request.content)["input"]
        return httpx.Response(200, json=provider_response(f"resp_{name}"))

    with make_client(ledger, receiver) as client, ThreadPoolExecutor(max_workers=2) as executor:
        url = BASE + "/responses"
        first = executor.submit(client.post, url, json={"model": TERRA, "input": "first"})
        second = executor.submit(client.post, url, json={"model": TERRA, "input": "second"})
        try:
            admitted.wait(timeout=10)
            assert receipt(ledger)["pending_requests"] == 2
            assert receipt(ledger)["reserved_nanousd"] == 4_890_336_000
            with pytest.raises(budget.BudgetError, match="BUDGET_LIMIT_REACHED"):
                client.post(url, json={"model": "gpt-6-luna", "input": "third"})
        finally:
            release.set()
        assert first.result(timeout=5).status_code == 200
        assert second.result(timeout=5).status_code == 200
        with pytest.raises(budget.BudgetError, match="BUDGET_LIMIT_REACHED"):
            client.post(url, json={"model": "gpt-6-luna", "input": "Synthetic"})

    assert len(requests) == 2
    assert receipt(ledger)["failure"] == "BUDGET_LIMIT_REACHED"
    assert receipt(ledger)["reserved_nanousd"] == 0


@pytest.mark.parametrize(
    "url, extra, headers",
    [
        (BASE + "/chat/completions", {}, {}),
        ("https://example.invalid/v1/responses", {}, {}),
        (BASE + "/responses", {"tools": [{"type": "web_search"}]}, {}),
        (BASE + "/responses", {"background": True}, {}),
        (BASE + "/responses", {"service_tier": "priority"}, {}),
        (BASE + "/responses", {"prompt_cache_options": {"ttl": "12h"}}, {}),
        (BASE + "/responses", {"previous_response_id": "resp_other"}, {}),
        (BASE + "/responses", {"input": [{"type": "file_search_call"}]}, {}),
        (BASE + "/responses", {"input": [{"type": "function_call_output", "output": [
            {"type": "input_image", "image_url": "https://example.invalid/plot.png"}
        ]}]}, {}),
        (BASE + "/responses", {"input": [{"type": "function_call_output", "output": [
            {"type": "input_image", "image_url": "data:image/png;base64,AA==", "file_id": "file_other"}
        ]}]}, {}),
        (BASE + "/responses", {}, {"x-stainless-retry-count": "1"}),
    ],
)
def test_unpriced_routes_and_retries_refuse_before_transport(tmp_path, url, extra, headers):
    ledger = budget.Ledger(tmp_path / "budget.json")
    with make_client(ledger, lambda _: pytest.fail("Unpriced request reached wire")) as client:
        with pytest.raises(budget.BudgetError):
            client.post(url, json={"model": TERRA, "input": "Synthetic", **extra}, headers=headers)
    assert receipt(ledger)["admitted_requests"] == 0
    assert receipt(ledger)["failure"]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(503, json={"error": "Synthetic"}),
        httpx.Response(200, json=provider_response(usage=None)),
        httpx.Response(200, json=provider_response(status="incomplete")),
        httpx.Response(200, json=provider_response(service_tier="priority")),
        httpx.Response(200, json=provider_response(model="unpriced-model")),
    ],
)
def test_http_errors_and_unconfirmed_usage_retain_full_reservation(tmp_path, response):
    ledger = budget.Ledger(tmp_path / "budget.json")
    with make_client(ledger, lambda _: response) as client:
        with pytest.raises(budget.BudgetError):
            client.post(BASE + "/responses", json={"model": TERRA, "input": "Synthetic"})
    state = receipt(ledger)
    assert state["pending_requests"] == 1
    assert state["settled_upper_nanousd"] == 0
    assert state["reserved_nanousd"] > 2_000_000_000
    assert state["failure"]


def test_over_budget_refuses_even_the_first_request(tmp_path):
    ledger = budget.Ledger(tmp_path / "budget.json", limit=200_000_000)
    with make_client(ledger, lambda _: pytest.fail("Unfunded request reached wire")) as client:
        with pytest.raises(budget.BudgetError, match="BUDGET_LIMIT_REACHED"):
            client.post(BASE + "/responses", json={"model": TERRA, "input": "Synthetic"})
    assert receipt(ledger)["admitted_requests"] == 0


class Chunks(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    def __iter__(self):
        yield from self.chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


def sse_complete():
    data = b"data: " + json.dumps(
        {"type": "response.completed", "response": provider_response()}
    ).encode() + b"\r\n\r\n"
    return data


def test_async_stream_settles_only_after_complete_event(tmp_path):
    ledger = budget.Ledger(tmp_path / "budget.json")
    data = sse_complete()

    def receiver(_):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Chunks([data[:37], data[37:-2], data[-2:]]),
        )

    async def run():
        transport = budget.AsyncBudgetTransport(ledger, httpx.MockTransport(receiver))
        async with httpx.AsyncClient(transport=transport) as client:
            async with client.stream(
                "POST",
                BASE + "/responses",
                json={"model": TERRA, "input": "Synthetic", "stream": True},
            ) as response:
                assert receipt(ledger)["pending_requests"] == 1
                assert await response.aread() == data
        assert budget.read_receipt(ledger.receipt)["pending_requests"] == 0

    asyncio.run(run())


def test_stream_aborted_before_usage_retains_worst_case(tmp_path):
    ledger = budget.Ledger(tmp_path / "budget.json")

    def receiver(_):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Chunks([b'data: {"type":"response.created"}\n\n', sse_complete()]),
        )

    with make_client(ledger, receiver) as client:
        with pytest.raises(budget.BudgetError, match="BUDGET_STREAM_USAGE_UNAVAILABLE"):
            with client.stream(
                "POST",
                BASE + "/responses",
                json={"model": TERRA, "input": "Synthetic", "stream": True},
            ) as response:
                assert b"response.created" in next(response.iter_raw())
    assert receipt(ledger)["pending_requests"] == 1


def test_sdk_and_langchain_clients_use_guard_and_cannot_retry(tmp_path, monkeypatch):
    from langchain.embeddings import init_embeddings
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from openai import OpenAI
    from openai._base_client import AsyncAPIClient, SyncAPIClient
    from tavily import TavilyClient

    for cls in (AsyncAPIClient, SyncAPIClient, ChatOpenAI, OpenAIEmbeddings, TavilyClient):
        monkeypatch.setattr(cls, "__init__", cls.__init__)

    ledger = budget.Ledger(tmp_path / "budget.json")
    requests = []

    def receiver(request):
        requests.append((request.url.path, json.loads(request.content)))
        if request.url.path == budget.EMBEDDINGS:
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": budget.EMBEDDING_MODEL,
                    "data": [{"index": 0, "object": "embedding", "embedding": [0.25]}],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
        if requests[-1][1].get("stream"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=Chunks([sse_complete()]),
            )
        return httpx.Response(503, json={"error": "Synthetic"})

    mock = httpx.MockTransport(receiver)
    budget.install_sdk_guard(ledger, mock, mock)
    embeddings = init_embeddings("openai:text-embedding-3-small", api_key="synthetic-canary")
    assert embeddings.embed_query("Synthetic") == [0.25]
    assert asyncio.run(embeddings.aembed_query("Synthetic")) == [0.25]
    chat = ChatOpenAI(
        model=TERRA, use_responses_api=True, api_key="synthetic-canary", max_retries=5
    )
    assert chat.root_client.max_retries == chat.root_async_client.max_retries == 0
    payload = chat._get_request_payload(
        [
            HumanMessage(content="Inspect the local plot"),
            AIMessage(content="", tool_calls=[{
                "id": "call_preview", "name": "get_visualization", "args": {},
            }]),
            ToolMessage(
                content=[
                    {"type": "text", "text": "Local preview"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                ],
                tool_call_id="call_preview",
            ),
        ],
        stream=True,
    )
    with chat.root_client.responses.create(**payload) as stream:
        assert [event.type for event in stream] == ["response.completed"]
    output = requests[-1][1]["input"][-1]
    assert output["type"] == "function_call_output"
    assert [block["type"] for block in output["output"]] == ["input_text", "input_image"]
    assert budget.read_receipt(ledger.receipt, require_idle=True)["admitted_requests"] == 3
    client = OpenAI(api_key="synthetic-canary", max_retries=5)
    with pytest.raises(budget.BudgetError, match="BUDGET_PROVIDER_HTTP_FAILURE"):
        client.responses.create(model=TERRA, input="Synthetic")
    assert [path for path, _ in requests] == [
        budget.EMBEDDINGS, budget.EMBEDDINGS, budget.RESPONSES, budget.RESPONSES
    ]
    assert all(body["input"] == ["Synthetic"] for _, body in requests[:2])
    assert receipt(ledger)["failure"] == "BUDGET_PROVIDER_HTTP_FAILURE"


def test_pinned_cloud_roles_build_allowlisted_responses_payloads():
    from langchain_core.messages import HumanMessage
    from langchain_openai import ChatOpenAI

    notebook_path = Path(__file__).resolve().parents[2] / NOTEBOOK
    notebook = json.loads(notebook_path.read_bytes())
    cell = ast.parse("".join(notebook["cells"][41]["source"]))
    checked = set()
    for assignment in cell.body:
        if not isinstance(assignment, ast.Assign):
            continue
        target = assignment.targets[0]
        if not isinstance(target, ast.Name) or target.id not in MODEL_ROLES:
            continue
        options = {
            item.arg: ast.literal_eval(item.value)
            for item in assignment.value.body.keywords if item.arg != "api_key"
        }
        adapter = ChatOpenAI(api_key="synthetic-canary", **options)
        message = HumanMessage(content=[
            {"type": "text", "text": "Synthetic"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        ])
        payload = adapter._get_request_payload([message], stream=True)
        quote = budget.response_quote(payload)
        assert quote.maximum <= budget.ATTEMPT_NANOUSD and quote.stream
        checked.add(target.id)
    assert checked == set(MODEL_ROLES)


def test_campaign_allows_two_fresh_scenarios_only_after_validation_and_review(tmp_path):
    assert budget.ATTEMPT_NANOUSD == 5_000_000_000
    assert budget.CAMPAIGN_NANOUSD == 10_000_000_000
    path = tmp_path / "budget.sqlite"
    budget.claim_attempt(path, "first", "sha", "retail_orders", None)
    with pytest.raises(budget.BudgetError, match="BUDGET_CAMPAIGN_STOPPED"):
        budget.claim_attempt(path, "second", "sha", "sample_dirty", "first")
    budget.finish_attempt(path, "first", True)
    with pytest.raises(budget.BudgetError, match="BUDGET_CAMPAIGN_STOPPED"):
        budget.claim_attempt(path, "second", "other", "sample_dirty", "first")
    with pytest.raises(budget.BudgetError, match="BUDGET_CAMPAIGN_STOPPED"):
        budget.claim_attempt(path, "second", "sha", "sample_dirty", None)
    budget.claim_attempt(path, "second", "sha", "sample_dirty", "first")
    budget.finish_attempt(path, "second", True)
    with pytest.raises(budget.BudgetError, match="BUDGET_CAMPAIGN_EXHAUSTED"):
        budget.claim_attempt(path, "third", "sha", "sample_dirty", "first")


def test_campaign_stops_after_failure_even_with_approval_argument(tmp_path):
    path = tmp_path / "budget.sqlite"
    budget.claim_attempt(path, "first", "sha", "retail_orders", None)
    budget.finish_attempt(path, "first", False)
    with pytest.raises(budget.BudgetError, match="BUDGET_CAMPAIGN_STOPPED"):
        budget.claim_attempt(path, "second", "sha", "sample_dirty", "first")


def test_explicit_retail_retry_consumes_the_second_slot_in_the_same_campaign(tmp_path):
    path = tmp_path / "budget.sqlite"
    budget.claim_attempt(path, "first", "old-sha", "retail_orders", None)
    with pytest.raises(budget.BudgetError, match="BUDGET_CAMPAIGN_RETRY_REFUSED"):
        budget.claim_attempt(path, "retry", "fixed-sha", "retail_orders", None, "first")
    budget.finish_attempt(path, "first", False)
    with pytest.raises(budget.BudgetError, match="BUDGET_CAMPAIGN_STOPPED"):
        budget.claim_attempt(path, "retry", "fixed-sha", "retail_orders", None)
    with pytest.raises(budget.BudgetError, match="BUDGET_CAMPAIGN_RETRY_REFUSED"):
        budget.claim_attempt(path, "retry", "old-sha", "retail_orders", None, "first")
    with pytest.raises(budget.BudgetError, match="BUDGET_CAMPAIGN_RETRY_REFUSED"):
        budget.claim_attempt(path, "retry", "fixed-sha", "retail_orders", None, "different")
    budget.claim_attempt(path, "retry", "fixed-sha", "retail_orders", None, "first")
    budget.finish_attempt(path, "retry", True)
    with pytest.raises(budget.BudgetError, match="BUDGET_CAMPAIGN_EXHAUSTED"):
        budget.claim_attempt(path, "third", "fixed-sha", "sample_dirty", "retry")
