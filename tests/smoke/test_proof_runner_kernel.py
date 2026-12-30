"""Exercise strict execution in real Jupyter without live model calls."""

import asyncio
import copy
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import platform
import sys

import nbformat
import pytest

from tests.smoke.test_real_kernel_notebook import _scoped_environ

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("IDD_RUN_KERNEL_SMOKE") != "1",
        reason="provision a real kernel and set IDD_RUN_KERNEL_SMOKE=1 and IDD_KERNEL_NAME",
    ),
]

NO_OUTBOUND_SOURCE = """
import socket as _test_socket, ipaddress as _test_ip
_test_connect = _test_socket.socket.connect
def _test_local_connect(sock, address):
    if isinstance(address, tuple):
        host = address[0]
        try:
            local = _test_ip.ip_address(host).is_loopback
        except ValueError:
            local = host == 'localhost'
        if not local:
            raise AssertionError('OUTBOUND_NETWORK_FORBIDDEN')
    return _test_connect(sock, address)
_test_socket.socket.connect = _test_local_connect
"""


def proof_module():
    import idd_proof

    return idd_proof


def execute(
    tmp_path,
    sources,
    *,
    timeout=30,
    expected_python=None,
    observation_cells=None,
    setup=None,
    budget_guard=False,
    scenario="sample_dirty",
):
    proof = proof_module()
    workspace, evidence_dir = proof.create_attempt(tmp_path / "attempt")
    # The same versioned observer is importable from the isolated kernel cwd.
    import shutil

    shutil.copy2(Path(proof.__file__), workspace / "idd_proof.py")
    if budget_guard:
        shutil.copy2(Path(proof.__file__).with_name("idd_proof_budget.py"), workspace)
    nb = sources if isinstance(sources, nbformat.NotebookNode) else nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell(s, metadata={"tags": ["raises-exception"]})
            for s in sources
        ]
    )
    # Test-only guard: allow Jupyter's local sockets, refuse outbound traffic.
    nb.cells[0].source = NO_OUTBOUND_SOURCE + nb.cells[0].source
    evidence = proof.Evidence(evidence_dir, "synthetic-no-key")
    if setup:
        setup(workspace, evidence)
    env = proof.child_environment(workspace, scenario, "none", os.environ)
    # Match the established harness's no-key environment; block external sockets
    # in the synthetic first cell without blocking Jupyter loopback sockets.
    original = copy.deepcopy([c.source for c in nb.cells])
    with _scoped_environ():
        try:
            asyncio.run(
                proof.execute_strict(
                    nb,
                    workspace=workspace,
                    evidence=evidence,
                    kernel=os.environ["IDD_KERNEL_NAME"],
                    expected_python=Path(expected_python or sys.executable).absolute(),
                    expected_version=platform.python_version(),
                    env=env,
                    timeout=timeout,
                    observation_cells=observation_cells or {},
                    budget_guard=budget_guard,
                )
            )
        except Exception as exc:
            error = exc
        else:
            error = None
    assert original == [c.source for c in nb.cells]
    assert (evidence_dir / "executed.ipynb").is_file()
    return (
        error,
        json.loads((evidence_dir / "evidence.json").read_text()),
        workspace,
        evidence_dir,
    )


@pytest.mark.parametrize(
    "failure",
    [
        "raise RuntimeError('bootstrap-canary')",
        "import time; time.sleep(30)",
        "import os; os._exit(42)",
    ],
)
def test_strict_error_stops_before_sentinel_and_preserves_partial(tmp_path, failure):
    error, record, workspace, evidence_dir = execute(
        tmp_path, [failure, "open('MODEL_SENTINEL', 'w').write('forbidden')"], timeout=1
    )
    assert error is not None
    assert record["execution"]["status"] == "FAILED"
    assert record["first_failure"]["cell_index"] == 0
    assert not (workspace / "MODEL_SENTINEL").exists()
    saved = nbformat.read(evidence_dir / "executed.ipynb", as_version=4)
    assert saved.cells[1].execution_count is None


def test_child_interpreter_mismatch_stops_before_first_cell(tmp_path):
    error, record, workspace, _ = execute(
        tmp_path,
        ["open('MODEL_SENTINEL', 'w').write('forbidden')"],
        expected_python=tmp_path / "not-python",
    )
    assert error is not None
    assert not (workspace / "MODEL_SENTINEL").exists()
    assert record["observations"]["identity"]["status"] == "MISMATCH"


def test_synthetic_success_is_never_cp5_pass(tmp_path):
    error, record, workspace, _ = execute(tmp_path, ["print('synthetic only')"])
    assert not (workspace / "validate_run.py").exists()
    assert error is None
    assert record["execution"]["status"] == "COMPLETED"
    assert record["execution_kind"] == "synthetic-no-key"
    assert record["cp5_pass"] is False
    assert record["artifact_inspection"] == "PENDING_INDEPENDENT_REVIEW"
    assert record["observations"]["identity"]["sys_executable"] == str(
        Path(sys.executable).absolute()
    )


def test_budget_refusal_stops_even_if_notebook_catches_it(tmp_path):
    error, result, workspace, evidence = execute(
        tmp_path,
        [
            "from openai import OpenAI\n"
            "client = OpenAI(api_key='synthetic-canary')\n"
            "try:\n"
            "    client.chat.completions.create(model='gpt-6.1-terra', messages=[])\n"
            "except Exception:\n"
            "    pass\n",
            "from pathlib import Path\nPath('NEXT_CELL').write_text('unexpected')",
        ],
        budget_guard=True,
    )
    assert str(error) == "BUDGET_GUARD_STOPPED"
    assert result["first_failure"]["cell_index"] == 0
    assert result["kernel_cleanup"] == "CONTEXT_CLOSED"
    assert not (workspace / "NEXT_CELL").exists()
    receipt = json.loads((evidence / "budget.json").read_bytes())
    assert receipt["admitted_requests"] == 0
    assert receipt["failure"] == "BUDGET_ENDPOINT_OR_RETRY_REFUSED"


def test_generated_package_metadata_cell_runs_under_strict_boundary(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    notebook = json.loads((repo / "IntelligentDataDetective_beta_v5_patched.ipynb").read_bytes())
    source = "".join(notebook["cells"][13]["source"])
    error, result, workspace, evidence = execute(
        tmp_path,
        [source, "from pathlib import Path\nPath('METADATA_COMPLETE').touch()"],
        budget_guard=True,
    )
    assert error is None, error
    assert result["kernel_cleanup"] == "CONTEXT_CLOSED"
    assert (workspace / "METADATA_COMPLETE").is_file()
    receipt = json.loads((evidence / "budget.json").read_bytes())
    assert receipt["admitted_requests"] == 0
    assert receipt["failure"] is None
    saved = nbformat.read(evidence / "executed.ipynb", as_version=4)
    output = "".join(o.get("text", "") for o in saved.cells[0].outputs)
    from importlib.metadata import version
    assert version("langchain-experimental") in output


def test_generated_retail_startup_completes_under_strict_boundary(tmp_path):
    _check_strict_startup(tmp_path, "retail_orders")


def test_generated_sample_count_bar_under_strict_boundary(tmp_path):
    _check_strict_startup(tmp_path, "sample_dirty")


def _check_strict_startup(tmp_path, scenario):
    import shutil

    proof = proof_module()
    repo = Path(proof.__file__).resolve().parent
    generated = json.loads((repo / proof.NOTEBOOK).read_bytes())
    # Execute the production startup up to, but excluding, the workflow stream.
    assert "stream_graph_output(" in "".join(generated["cells"][75]["source"])
    generated["cells"] = generated["cells"][:75]
    notebook = nbformat.reads(json.dumps(generated), as_version=4)
    assert notebook.cells[0].cell_type == "markdown"
    notebook.cells[0] = nbformat.v4.new_code_cell("""
import os, sys
from pathlib import Path

assert list(Path(os.environ["MPLCONFIGDIR"]).glob("fontlist-v*.json"))
_startup_connection_attempts = []

def _block_test_connections(event, args):
    if event == 'socket.connect':
        _startup_connection_attempts.append(event)
        raise AssertionError('STARTUP_MUST_NOT_CONNECT')

sys.addaudithook(_block_test_connections)
os.environ['OPENAI_API_KEY'] = 'synthetic-startup-test'
""")
    notebook.cells.append(nbformat.v4.new_code_cell("""
from langchain_openai import ChatOpenAI
from idd_proof_budget import AsyncBudgetTransport, BudgetTransport

assert not _startup_connection_attempts
models = [value for value in tuple(globals().values()) if isinstance(value, ChatOpenAI)]
assert models
for model in models:
    assert isinstance(model.root_client._client._transport, BudgetTransport)
    assert isinstance(model.root_async_client._client._transport, AsyncBudgetTransport)
    assert model.root_client.max_retries == model.root_async_client.max_retries == 0
"""))
    if scenario == "sample_dirty":
        notebook.cells[-1].source += """
from pathlib import Path
from PIL import Image

assert sample_choice == "sample_dirty"
assert _cp5_budget_boundary_active()
assert create_count_bar in visualization_tools
assert "python_repl_tool" not in {tool.name for tool in visualization_tools}
assert _cp5_analyst_plot_plan()["bar"]["agg"] == "count"
result = create_count_bar.invoke({
    "type": "tool_call", "id": "sample-count", "name": "create_count_bar",
    "args": {"df_id": df_id, "column": "category", "order": ["A", "B", "C"]},
})
assert result.artifact["counts"] == [16, 12, 25]  # Raw fixture, before cleaning.
saved = Path(result.artifact["image_path"])
assert saved.parent == Path(RUNTIME.artifacts_dir).resolve() / "visualizations"
with Image.open(saved) as png:
    assert png.format == "PNG"
    png.verify()
assert not _startup_connection_attempts
"""
    # The production notebook uses nbformat 4.0, which has no cell IDs.
    if notebook.nbformat_minor < 5:
        notebook.cells[0].pop("id", None)
        notebook.cells[-1].pop("id", None)

    def copy_startup_sources(workspace, _evidence):
        for name in proof.SOURCE_FILES:
            dest = workspace / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / name, dest)

    error, result, _, evidence = execute(
        tmp_path, notebook, timeout=90, setup=copy_startup_sources,
        budget_guard=True, scenario=scenario,
    )
    assert error is None, result.get("first_failure")
    assert result["execution"]["status"] == "COMPLETED"
    assert result["execution"]["last_cell_index"] == 75
    assert result["kernel_cleanup"] == "CONTEXT_CLOSED"
    receipt = json.loads((evidence / "budget.json").read_bytes())
    assert receipt["admitted_requests"] == receipt["pending_requests"] == 0
    assert receipt["failure"] is None


@pytest.mark.parametrize(("probe", "refusal"), [
    ("socket.socket()", "BUDGET_NETWORK_REFUSED"),
    ("sys.audit('subprocess.Popen', 'test-only', (), None, None)", "BUDGET_PROCESS_REFUSED"),
    ("refuse_dynamic_tool()", "BUDGET_DYNAMIC_TOOL_REFUSED"),
])
def test_kernel_boundary_latches_unreserved_activity(tmp_path, probe, refusal):
    error, result, workspace, evidence = execute(
        tmp_path,
        [
            "import socket, sys\n"
            "from idd_proof_budget import kernel_boundary_active, refuse_dynamic_tool\n"
            "assert kernel_boundary_active()\n"
            f"try:\n    {probe}\nexcept RuntimeError:\n    pass\n",
            "from pathlib import Path\nPath('NEXT_CELL').touch()",
        ],
        budget_guard=True,
    )
    assert str(error) == "BUDGET_GUARD_STOPPED"
    assert result["budget_guard"]["kernel_boundary"] == "fixed-tools-and-reserved-transport-v1"
    assert result["kernel_cleanup"] == "CONTEXT_CLOSED"
    assert not (workspace / "NEXT_CELL").exists()
    receipt = json.loads((evidence / "budget.json").read_bytes())
    assert receipt["admitted_requests"] == 0
    assert receipt["failure"] == refusal


def test_kernel_boundary_admits_reserved_sync_and_async_sdk_requests(tmp_path):
    source = """
import json
from pathlib import Path
import socket
import httpx
from openai import AsyncOpenAI, OpenAI

def mock_provider(request):
    receipt = json.loads(Path('../evidence/budget.json').read_bytes())
    assert receipt['pending_requests'] == 1 and receipt['reserved_nanousd'] > 0
    # Exercise the actual socket audit event without connecting to a host.
    with socket.socket():
        pass
    model = json.loads(request.content)['model']
    return httpx.Response(200, json={
        'model': model, 'object': 'list',
        'data': [{'object': 'embedding', 'index': 0, 'embedding': [0.0] * 1536}],
        'usage': {'prompt_tokens': 1, 'total_tokens': 1},
    })

sync_client = OpenAI(api_key='synthetic-canary')
async_client = AsyncOpenAI(api_key='synthetic-canary')
sync_client._client._transport.inner = httpx.MockTransport(mock_provider)
async_client._client._transport.inner = httpx.MockTransport(mock_provider)
sync_client.embeddings.create(model='text-embedding-3-small', input='offline', encoding_format='float')
await async_client.embeddings.create(model='text-embedding-3-small', input='offline', encoding_format='float')
"""
    error, result, _, _ = execute(tmp_path, [source], budget_guard=True)
    assert error is None, error
    assert result["budget_guard"]["admitted_requests"] == 2
    assert result["budget_guard"]["settled_upper_nanousd"] == 44
    assert result["budget_guard"]["pending_requests"] == 0


def test_generated_post_stream_review_runs_without_dumping_payloads(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    notebook = json.loads(
        (repo / "IntelligentDataDetective_beta_v5_patched.ipynb").read_bytes()
    )
    review_cells = ["".join(notebook["cells"][i]["source"]) for i in (77, 78)]
    events = """
import traceback
from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage, ToolMessage

tool = ToolMessage(
    content=[{"type": "image_url", "image_url": {"url": "data:image/png;base64,PREVIEW_CANARY"}}],
    artifact={"private": "ARTIFACT_CANARY"},
    tool_call_id="plot-call",
)
message = AIMessage(content=[{"type": "reasoning", "reasoning": "REASONING_CANARY"}])
received_steps = [
    ((("worker:child",), "messages", (tool, {"langgraph_node": "viz_worker"})), {"langgraph_step": 185}),
    (((), "messages", (AIMessageChunk(content="chunk"), {})), {"langgraph_step": 185}),
    (((), "updates", {
        "analyst": {"messages": [message]},
        "report_section_worker": {"messages": AIMessage(content="section")},
        "__interrupt__": (),
    }), {"langgraph_step": 185}),
    (((), "updates", {"supervisor": {"next": "FINISH"}}), {"langgraph_step": 186}),
    (((), "debug", {"private": "UNKNOWN_CANARY"}), {"langgraph_step": 186}),
    ((), {"langgraph_step": 186}),
]
"""
    sentinel = """
from pathlib import Path
assert dict(review_event_counts) == {"messages": 2, "updates": 2, "unrecognized": 2}
assert dict(review_message_counts) == {"ToolMessage": 1, "AIMessageChunk": 1, "AIMessage": 2}
Path("REVIEW_COMPLETED").write_text("ok", encoding="utf-8")
"""
    error, record, workspace, evidence = execute(
        tmp_path, [events, *review_cells, sentinel]
    )
    assert error is None, record.get("first_failure")
    assert record["execution"]["status"] == "COMPLETED"
    assert record["cp5_pass"] is False
    assert (workspace / "REVIEW_COMPLETED").read_text(encoding="utf-8") == "ok"
    console = (evidence / "console.log").read_text(encoding="utf-8")
    assert "Stream review event counts" in console
    assert "Stream review message occurrences" in console
    assert "Traceback (most recent call last)" not in console
    for canary in ("PREVIEW", "ARTIFACT", "REASONING", "UNKNOWN"):
        assert f"{canary}_CANARY" not in console


def test_successful_execution_timing_covers_the_last_notebook_cell(tmp_path):
    error, record, _, directory = execute(
        tmp_path,
        [
            "print('synthetic stream completed')",
            "from datetime import datetime, timezone; "
            "print('FINAL_AT=' + datetime.now(timezone.utc).isoformat())",
        ],
    )
    assert error is None
    identity = record["observations"]["identity"]
    console = (directory / "console.log").read_text()
    final = datetime.fromisoformat(console.split("FINAL_AT=")[1].splitlines()[0])
    stamps = [
        record["execution"]["started_utc"],
        identity["requested_utc"],
        identity["utc"],
        identity["received_utc"],
    ]
    times = [datetime.fromisoformat(s) for s in stamps]
    times.extend([final, datetime.fromisoformat(record["execution"]["ended_utc"])])
    assert times == sorted(times)
    assert record["execution"]["status"] == "COMPLETED"
    assert record["execution"]["last_cell_index"] == 1


@pytest.mark.parametrize("damage", ["missing", "naive", "ahead", "behind"])
def test_uncorrelated_child_clock_stops_before_first_cell(
    tmp_path, monkeypatch, damage
):
    proof = proof_module()
    original_observe = proof.observe

    async def altered_clock(*args, **kwargs):
        value = await original_observe(*args, **kwargs)
        if damage == "missing":
            value.pop("utc")
        elif damage == "naive":
            value["utc"] = (
                datetime.fromisoformat(value["utc"]).replace(tzinfo=None).isoformat()
            )
        else:
            shift = timedelta(hours=1 if damage == "ahead" else -1)
            value["utc"] = (datetime.fromisoformat(value["utc"]) + shift).isoformat()
        return value

    monkeypatch.setattr(proof, "observe", altered_clock)
    error, record, workspace, _ = execute(
        tmp_path, ["open('MODEL_SENTINEL', 'w').write('forbidden')"]
    )
    assert isinstance(error, proof.ProofError)
    assert str(error) == "OBSERVATION_CLOCK_MISMATCH"
    assert record["observations"]["identity"]["status"] == "MISMATCH"
    assert record["first_failure"]["stage"] == "identity"
    assert not (workspace / "MODEL_SENTINEL").exists()


def test_secret_output_is_restricted_not_published_provenance(tmp_path):
    error, record, _, evidence_dir = execute(
        tmp_path,
        [
            "print('sk-SYNTHETIC-secret-canary'); raise ValueError('sk-SYNTHETIC-secret-canary')"
        ],
    )
    assert error is not None
    assert "secret-canary" not in json.dumps(record)
    assert "secret-canary" in (evidence_dir / "console.log").read_text()


def test_missing_graph_attestation_prevents_later_cell(tmp_path):
    error, record, workspace, _ = execute(
        tmp_path,
        ["pass", "open('MODEL_SENTINEL', 'w').write('forbidden')"],
        observation_cells={0: "graph"},
    )
    assert error is not None
    assert record["observations"]["graph"]["status"] != "VERIFIED"
    assert not (workspace / "MODEL_SENTINEL").exists()


def test_graph_replacement_is_detected_by_read_only_observer(tmp_path):
    root = Path(__file__).resolve().parents[2]
    setup = f"""
import sys, sqlite3
from pathlib import Path
sys.path.insert(0, {str(root)!r})
from idd_graph import build_graph, Router
from langgraph.checkpoint.sqlite import SqliteSaver
_cp_conn = sqlite3.connect('checkpoints.sqlite', check_same_thread=False)
_cp_conn.execute('CREATE TABLE sentinel (value INTEGER)')
_cp_conn.execute('INSERT INTO sentinel VALUES (42)')
_cp_conn.commit()
data_detective_graph = build_graph(structural_only=True, checkpointer=SqliteSaver(_cp_conn))
run_config = {{'configurable': {{'thread_id': 'synthetic-observer-state'}}}}
data_detective_graph.update_state(run_config, {{'user_prompt': 'synthetic only'}}, as_node='initial_analysis')
before_state = data_detective_graph.get_state(run_config)
before_config = __import__('copy').deepcopy(run_config)
before_changes = _cp_conn.total_changes
before_nodes = tuple(data_detective_graph.builder.nodes)
"""
    verify = """
assert before_changes == _cp_conn.total_changes
assert before_nodes == tuple(data_detective_graph.builder.nodes)
assert before_config == run_config
assert before_state == data_detective_graph.get_state(run_config)
assert _cp_conn.execute('SELECT value FROM sentinel').fetchall() == [(42,)]
data_detective_graph = object()
"""
    error, record, workspace, _ = execute(
        tmp_path,
        [setup, verify, "open('MODEL_SENTINEL', 'w').write('forbidden')"],
        observation_cells={0: "graph", 1: "late"},
    )
    assert error is not None
    assert record["observations"]["graph"]["status"] == "VERIFIED"
    assert record["observations"]["late"]["status"] == "MISMATCH"
    assert not (workspace / "MODEL_SENTINEL").exists()


def test_fresh_log_failure_never_starts_kernel_or_sentinel(tmp_path):
    def setup(workspace, evidence):
        (workspace / "notebook_run_log.txt").mkdir()

    error, record, workspace, _ = execute(
        tmp_path, ["open('MODEL_SENTINEL', 'w').write('forbidden')"], setup=setup
    )
    assert error is not None
    assert record["observations"]["identity"]["status"] == "NOT_REACHED"
    assert not (workspace / "MODEL_SENTINEL").exists()


def test_runner_observer_exception_retains_original_failure(tmp_path, monkeypatch):
    proof = proof_module()

    async def broken(*args, **kwargs):
        raise RuntimeError("synthetic secret-canary")

    monkeypatch.setattr(proof, "observe", broken)
    error, record, workspace, _ = execute(
        tmp_path, ["open('MODEL_SENTINEL', 'w').write('forbidden')"]
    )
    assert isinstance(error, RuntimeError)
    assert record["first_failure"]["type"] == "RuntimeError"
    assert "secret-canary" not in json.dumps(record)
    assert not (workspace / "MODEL_SENTINEL").exists()


def test_snapshot_mutation_after_cell_is_not_verified(tmp_path):
    def setup(workspace, evidence):
        evidence.data["sources"] = {
            "idd_proof.py": proof_module().hashes(
                (workspace / "idd_proof.py").read_bytes()
            )
        }

    error, record, _, _ = execute(
        tmp_path,
        ["from pathlib import Path; Path('idd_proof.py').write_text('changed')"],
        setup=setup,
    )
    assert error is not None
    assert record["provenance"] != "VERIFIED"


def test_real_bootstrap_failure_stops_sentinel_with_original_cell_sources(tmp_path):
    from tests.unit.test_core_parity_guard import load_patched_notebook

    notebook = load_patched_notebook()
    original = ["".join(notebook["cells"][index]["source"]) for index in (1, 4)]
    error, record, workspace, directory = execute(
        tmp_path, ["pass", *original, "open('MODEL_SENTINEL', 'w').write('forbidden')"]
    )
    assert (
        error is not None
    )  # the fresh synthetic workspace deliberately has no manifest
    assert not (workspace / "MODEL_SENTINEL").exists()
    saved = nbformat.read(directory / "executed.ipynb", as_version=4)
    assert [cell.source for cell in saved.cells[1:3]] == original
    assert record["first_failure"]["cell_index"] == 2


def test_secondary_save_failure_does_not_replace_cell_error(tmp_path, monkeypatch):
    proof = proof_module()
    save = proof.Evidence.save

    def failed_save(self):
        if self.data["first_failure"]:
            raise OSError("synthetic evidence failure")
        return save(self)

    monkeypatch.setattr(proof.Evidence, "save", failed_save)
    error, _, workspace, directory = execute(
        tmp_path,
        [
            "raise ValueError('original cell failure')",
            "open('MODEL_SENTINEL', 'w').write('forbidden')",
        ],
    )
    from nbclient.exceptions import CellExecutionError

    assert isinstance(error, CellExecutionError)
    assert "original cell failure" in str(error)
    assert (directory / "executed.ipynb").is_file()
    assert not (workspace / "MODEL_SENTINEL").exists()


def test_preparation_cli_verifies_source_and_kernel_without_loading_credentials(
    tmp_path,
):
    import shutil
    import subprocess

    proof = proof_module()
    source = tmp_path / "source"
    source.mkdir()
    original = Path(__file__).resolve().parents[2]
    for name in proof.SOURCE_FILES:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original / name, target)

    def git(*args):
        return (
            subprocess.check_output(
                ["git", "-C", str(source), *args], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )

    git("init")
    git("add", ".")
    git(
        "-c",
        "user.name=Synthetic test",
        "-c",
        "user.email=synthetic@example.invalid",
        "commit",
        "-m",
        "synthetic source snapshot",
    )
    sha = git("rev-parse", "HEAD")
    # These must neither be read nor copied into the runtime snapshot.
    (source / ".env").write_text(
        "OPENAI_API_KEY=sk-SYNTHETIC-secret-canary\nLANGSMITH_TRACING=true\n"
    )
    env = proof.child_environment(tmp_path, "sample_dirty", "none", os.environ)
    # The CLI's parent must still discover this explicitly selected test kernel.
    # Windows installs it in user data, which the isolated environment replaces.
    from jupyter_client.kernelspec import KernelSpecManager

    spec = KernelSpecManager().get_kernel_spec(os.environ["IDD_KERNEL_NAME"])
    env["JUPYTER_PATH"] = str(Path(spec.resource_dir).parent.parent)
    env.pop("PYTHONDONTWRITEBYTECODE", None)  # parent CLI must protect the source too
    process = subprocess.run(
        [
            sys.executable,
            str(source / "run_notebook_live.py"),
            "--proof",
            "--prepare-only",
            "--attempt-dir",
            str(tmp_path / "cli-attempt"),
            "--source-sha",
            sha,
            "--kernel-name",
            os.environ["IDD_KERNEL_NAME"],
            "--expected-python",
            str(Path(sys.executable).absolute()),
            "--expected-python-version",
            platform.python_version(),
            "--scenario",
            "sample_dirty",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stderr
    record = json.loads(
        (tmp_path / "cli-attempt" / "evidence" / "evidence.json").read_text()
    )
    assert record["execution"]["status"] == "NOT_EXECUTED_PREPARATION_ONLY"
    assert record["source_sha"] == sha
    assert len(record["sources"]) == len(proof.SOURCE_FILES)
    assert "secret-canary" not in json.dumps(record)
    assert not (tmp_path / "cli-attempt" / "workspace" / ".env").exists()
    assert record["observations"]["graph"]["status"] == "NOT_REACHED"
    assert not (source / "__pycache__").exists()


def test_console_close_failure_does_not_hide_cell_error(tmp_path, monkeypatch):
    original_open = Path.open

    class BadClose:
        def __init__(self, stream):
            self.stream = stream

        def write(self, text):
            return self.stream.write(text)

        def flush(self):
            return self.stream.flush()

        def close(self):
            self.stream.close()
            raise OSError("synthetic close failure")

    def open_path(path, mode="r", *args, **kwargs):
        stream = original_open(path, mode, *args, **kwargs)
        return (
            BadClose(stream) if path.name == "console.log" and mode == "x" else stream
        )

    monkeypatch.setattr(Path, "open", open_path)
    error, record, _, _ = execute(
        tmp_path, ["raise ValueError('original cell failure')"]
    )
    from nbclient.exceptions import CellExecutionError

    assert isinstance(error, CellExecutionError)
    assert record["first_failure"]["type"] == "CellExecutionError"
    assert record["execution"]["status"] == "FAILED"


def test_final_notebook_save_failure_cannot_leave_completed_status(
    tmp_path, monkeypatch
):
    write = nbformat.write
    calls = []

    def failed_final_save(*args, **kwargs):
        calls.append(True)
        if len(calls) > 1:
            raise OSError("synthetic final save failure")
        return write(*args, **kwargs)

    monkeypatch.setattr(nbformat, "write", failed_final_save)
    error, record, _, _ = execute(tmp_path, ["print('synthetic only')"])
    assert isinstance(error, OSError)
    assert record["execution"]["status"] == "FAILED"
    assert record["evidence_completeness"] == "SAVE_FAILED"


def test_required_stage_not_reached_cannot_be_verified(tmp_path):
    error, record, _, _ = execute(
        tmp_path, ["print('synthetic only')"], observation_cells={99: "late"}
    )
    assert error is not None
    assert record["provenance"] != "VERIFIED"
    assert record["observations"]["late"]["status"] == "NOT_REACHED"


def test_canonical_observer_matches_actual_module_import_order(tmp_path):
    from tests.smoke.test_real_kernel_notebook import execute_cells_in_real_kernel

    root = Path(__file__).resolve().parents[2]
    probe = f"""
import idd_proof
from types import SimpleNamespace
from pathlib import Path
value = idd_proof.observe_namespace(globals(), 'canonical')
evidence = SimpleNamespace(data={{'sources': {{}}}})
idd_proof.verify_observation('canonical', value, Path({str(root)!r}), evidence, None, None)
assert set(value['modules']) == set(idd_proof.CANONICAL)
assert all(info['path'] and info['hashes'] for info in value['modules'].values())
print('__IDD_KERNEL_PROBE_JSON__:' + __import__('json').dumps({{'status': 'verified'}}))
"""
    _, probes, _ = execute_cells_in_real_kernel(
        [
            ("deny_outbound", NO_OUTBOUND_SOURCE),
            1,
            4,
            7,
            10,
            16,
            19,
            22,
            28,
            31,
            32,
            ("observer_import_order", probe),
        ],
        work_dir=tmp_path / "work",
    )
    assert probes["observer_import_order"]["status"] == "verified"


def test_cp5_visualization_fanin_and_reporting_in_real_kernel(tmp_path):
    """Generated Cell 57, canonical graph/SQLite and W14J; synthetic proof only."""
    import hashlib

    repo = Path(__file__).resolve().parents[2]
    notebook = repo / "IntelligentDataDetective_beta_v5_patched.ipynb"
    digest = hashlib.sha256(notebook.read_bytes()).hexdigest()
    # Keep all existing cases in one attested kernel, but do not put a growing
    # whole module plus integration tests into a single 120-second cell.
    # The complementary selectors retain every native case exactly once.
    phases = [
        (
            "native-viz",
            [str(repo / "tests/unit/test_native_completion.py"), "-k", "viz"],
        ),
        (
            "native-cleaner",
            [
                str(repo / "tests/unit/test_native_completion.py"),
                "-k",
                "not viz and cleaner",
            ],
        ),
        (
            "native-rest",
            [
                str(repo / "tests/unit/test_native_completion.py"),
                "-k",
                "not viz and not cleaner",
            ],
        ),
        (
            "join-report",
            [
                str(repo / "tests/unit/test_viz_join.py"),
                str(repo / "tests/integration/test_viz_join_reporting.py"),
            ],
        ),
    ]
    sources = [f"""
import sys, hashlib
from pathlib import Path
sys.path.insert(0, {str(repo)!r})
assert hashlib.sha256(Path({str(notebook)!r}).read_bytes()).hexdigest() == {digest!r}
import pytest
result = pytest.main({args!r} + ['-q', '--basetemp', str(Path.cwd() / {('offline-fixtures-' + name)!r})])
assert result == 0, f'Offline visualization regression failure: {{result}}'
print({('CP5_VIZ_FANIN_OFFLINE_OK:' + name)!r})
""" for name, args in phases]
    error, record, _, evidence_dir = execute(tmp_path, sources, timeout=120)
    assert error is None
    assert record["execution"]["status"] == "COMPLETED"
    assert record["execution_kind"] == "synthetic-no-key"
    assert record["cp5_pass"] is False
    executed = nbformat.read(evidence_dir / "executed.ipynb", as_version=4)
    assert len(executed.cells) == len(phases)
    for cell, (name, _) in zip(executed.cells, phases):
        output = "".join(o.get("text", "") for o in cell.outputs)
        assert f"CP5_VIZ_FANIN_OFFLINE_OK:{name}" in output
        assert cell.execution_count is not None


def test_cp5_structured_stream_messages_in_real_kernel(tmp_path):
    """Exercise generated Cell 75 message handling in an attested no-key kernel."""
    import hashlib

    repo = Path(__file__).resolve().parents[2]
    notebook = repo / "IntelligentDataDetective_beta_v5_patched.ipynb"
    digest = hashlib.sha256(notebook.read_bytes()).hexdigest()
    source = f"""
import sys, hashlib
from pathlib import Path
sys.path.insert(0, {str(repo)!r})
assert hashlib.sha256(Path({str(notebook)!r}).read_bytes()).hexdigest() == {digest!r}
import pytest
result = pytest.main([
    {str(repo / 'tests/unit/test_stream_message_content.py')!r},
    '-q', '--basetemp', str(Path.cwd() / 'stream-fixtures'),
])
assert result == 0, f'Offline stream regression failure: {{result}}'
print('CP5_STREAM_CONTENT_OFFLINE_OK')
"""
    error, record, _, evidence_dir = execute(tmp_path, [source], timeout=90)
    assert error is None
    assert record["execution"]["status"] == "COMPLETED"
    assert record["execution_kind"] == "synthetic-no-key"
    assert record["cp5_pass"] is False
    executed = nbformat.read(evidence_dir / "executed.ipynb", as_version=4)
    output = "".join(o.get("text", "") for o in executed.cells[0].outputs)
    assert "CP5_STREAM_CONTENT_OFFLINE_OK" in output


@pytest.mark.parametrize(
    "role,llm",
    [
        ("data_cleaner", "data_cleaner_llm"),
        ("visualization", "visualization_orchestrator_llm"),
        ("viz_evaluator", "viz_evaluator_llm"),
    ],
)
def test_strict_native_error_stops_kernel_before_recovery_and_sentinel(
    tmp_path, role, llm
):
    repo = Path(__file__).resolve().parents[2]
    invocation = (
        "ns['viz_evaluator_agent'] = SimpleNamespace(invoke=exhausted)\n"
        "ns['viz_evaluator_node'](evaluator_state(Path.cwd()))"
        if role == "viz_evaluator"
        else f"ns[{('_safe_' + role + '_invoke')!r}](SimpleNamespace(invoke=exhausted), {{'messages': []}})"
    )
    source = f"""
import os, sys
from pathlib import Path
sys.path.insert(0, {str(repo)!r})
from tests.unit.test_native_completion import load_native, evaluator_state
from langgraph.errors import GraphRecursionError
from types import SimpleNamespace
os.environ['IDD_ALLOW_RECOVERY'] = '0'
ns = load_native(Path.cwd())
def exhausted(*args, **kwargs):
    raise GraphRecursionError('Controlled native exhaustion')
def forbidden_recovery(*args, **kwargs):
    Path('recovery-boundary-called').write_text('unexpected recovery')
    raise AssertionError('Recovery must be unreachable')
ns[{llm!r}] = SimpleNamespace(with_structured_output=forbidden_recovery)
{invocation}
"""
    error, record, work, evidence_dir = execute(
        tmp_path,
        [
            source,
            "from pathlib import Path; Path('strict-sentinel').write_text('unexpected continuation')",
        ],
    )
    assert error is not None
    assert "GraphRecursionError" in str(error)
    assert record["execution"]["status"] == "FAILED"
    assert record["cp5_pass"] is False
    assert not (work / "strict-sentinel").exists()
    assert not (work / "recovery-boundary-called").exists()
    assert (evidence_dir / "executed.ipynb").exists()
