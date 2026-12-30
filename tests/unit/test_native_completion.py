"""Offline #177 regressions against generated functions and real inner agents.

Only chat/summary models and embedding-backed memory are controlled boundaries.
No notebook model configuration, credential loader or live runner is executed.
"""

import ast
import base64
import builtins
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
import glob
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import time
import textwrap
from threading import Event
from types import SimpleNamespace
import typing
import uuid

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentState,
    ModelRequest,
    ModelResponse,
    before_model,
    wrap_model_call,
)
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ChatMessage,
    FunctionMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from PIL import Image, ImageDraw
from pydantic import Field, PrivateAttr, ValidationError
import pytest

import idd_core
import idd_state
from idd_registry import DataFrameRegistry, get_global_df_registry
from idd_registry import override_global_registry
from tests.unit.test_viz_join import FLAGS, figures, notebook, production_runtime

WRAPPERS = [
    ("initial_analysis", "InitialDescription", "initial_analyst_llm", "IA"),
    ("data_cleaner", "CleaningMetadata", "data_cleaner_llm", "DC"),
    ("analyst", "AnalysisInsights", "analyst_llm", "AN"),
    ("visualization", "VisualizationResults", "visualization_orchestrator_llm", "VZ"),
    ("viz_evaluator", "VizFeedback", "viz_evaluator_llm", "VE"),
    ("report_orchestrator", "ReportOutline", "report_orchestrator_llm", "RO"),
    ("report_packager", "ReportResults", "report_packager_llm", "RP"),
]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("External access forbidden in native completion tests")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setenv("IDD_ALLOW_RECOVERY", "0")
    for name in (
        "OPENAI_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "TAVILY_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def execute_definitions(ns, cell, names=None):
    source = "".join(notebook()["cells"][cell]["source"])
    nodes = ast.parse(source).body
    if names is not None:
        nodes = [
            n
            for n in nodes
            if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names)
            or (
                isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)
            )
        ]
    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]), f"<generated Cell {cell}>", "exec"
        ),
        ns,
    )


def load_native(base, *, middleware=False):
    ns = {**vars(typing), **vars(idd_core), **vars(idd_state)}
    # Explicit imports required by the unchanged generated function bodies.
    ns.update(
        datetime=datetime,
        glob=glob,
        json=json,
        os=os,
        re=re,
        shutil=shutil,
        uuid=uuid,
        ast=ast,
        io=io,
        textwrap=textwrap,
        builtins=builtins,
    )
    ns.update(base64=base64, hashlib=hashlib)
    ns["_cp5_budget_policy"] = None
    execute_definitions(ns, 32, {"_encode_preview", "_cp5_budget_boundary_active"})
    for value in (
        create_agent,
        AgentState,
        ModelRequest,
        ModelResponse,
        before_model,
        wrap_model_call,
        ToolStrategy,
        AIMessage,
        BaseMessage,
        ChatMessage,
        FunctionMessage,
        HumanMessage,
        SystemMessage,
        ToolMessage,
        ChatPromptTemplate,
        MessagesPlaceholder,
        InMemorySaver,
        Runtime,
        Command,
        get_global_df_registry,
    ):
        ns[value.__name__] = value
    ns.update(
        WORKING_DIRECTORY=base,
        RUNTIME=production_runtime(base),
        PathlibPath=Path,
        in_memory_store=InMemoryStore(),
        get_store=lambda: None,
        enhanced_retrieve_mem=lambda state: "No stored memories",
        update_memory_with_kind=lambda *a, **k: None,
        _pl_logger=logging.getLogger(__name__),
        ALIASES={},
        sample_prompt_text="Offline retail fixture",
        use_local_llm=False,
        USE_STRICT_JSON_SCHEMA_FINAL_HOP=False,
        data_cleaning_tools=[],
        visualization_tools=[],
        _cp5_wrap_model_call=wrap_model_call,
    )
    execute_definitions(
        ns,
        25,
        {
            "DEFAULT_TOOLING_GUIDELINES",
            "analyst_prompt_template_main",
            "data_cleaner_prompt_template",
            "visualization_prompt_template",
            "viz_evaluator_prompt_template",
        },
    )
    if middleware:
        from langchain.tools import tool, ToolRuntime
        from langchain_experimental.tools import PythonAstREPLTool
        from langgraph.prebuilt import InjectedState, InjectedStore
        from langmem import create_manage_memory_tool, create_search_memory_tool
        from matplotlib.figure import Figure
        import numpy as np
        import pandas as pd

        ns.update(
            tool=tool,
            ToolRuntime=ToolRuntime,
            PythonAstREPLTool=PythonAstREPLTool,
            InjectedState=InjectedState,
            InjectedStore=InjectedStore,
            create_manage_memory_tool=create_manage_memory_tool,
            create_search_memory_tool=create_search_memory_tool,
            Figure=Figure,
            pd=pd,
            np=np,
            InMemoryStore=InMemoryStore,
            contextmanager=contextmanager,
        )
        # Real capper, decorated business tools, catalogs and memory-tool wiring.
        # The in-memory store has no embedding index; no business tools are stubbed.
        execute_definitions(ns, 31)
        execute_definitions(ns, 32)
        execute_definitions(ns, 42)
        # Actual pre-model summarization middleware; its model is also offline.
        ns.update(CONTEXT_HEADROOM=512, MAX_CONTEXT=32000)
        execute_definitions(ns, 43)
        summary = GenericFakeChatModel(
            messages=iter([AIMessage(content="Fixture context")] * 200)
        )
        ns.update(
            summary_llm=summary,
            quick_summary_llm=summary,
            complex_summary_llm=summary,
            critical_complex_summary_llm=summary,
        )
        execute_definitions(
            ns,
            44,
            {
                "prehook",
                "prehook_quick",
                "prehook_complex",
                "prehook_critical_complex",
            },
        )
    execute_definitions(
        ns,
        44,
        {
            "_make_unknown_tool_guard",
            "create_analyst_agent",
            "create_data_cleaner_agent",
            "create_visualization_agent",
            "create_viz_evaluator_agent",
        },
    )
    execute_definitions(
        ns,
        54,
        {
            "save_viz_for_state",
            "_resolve_artifacts_root",
            "_safe_copy",
            "_ensure_list_str",
        },
    )
    execute_definitions(
        ns,
        57,
        {
            *(f"_safe_{r}_invoke" for r, *_ in WRAPPERS),
            "data_cleaner_node",
            "viz_worker",
            "viz_join",
            "_cp5_current_run_root",
            "_cp5_validated_figure_path",
            "_cp5_cleaner_messages",
            "_cp5_validate_cleaner_completion",
            "_cp5_visualization_messages",
            "viz_evaluator_node",
        },
    )
    return ns


def load_analyst(base):
    """Load the real generated analyst factory, middleware, and node offline."""
    ns = load_native(base, middleware=True)
    ns["default_an_config"] = idd_state.default_an_config
    registry = DataFrameRegistry(data_dir=base / "analyst-registry")
    df_id = "retail-fixture"
    dataframe = ns["pd"].DataFrame(
        {
            "region": ["North", "South", "East", "West"],
            "revenue": [120.0, 95.0, 110.0, 102.0],
            "order_value": [50.0, 42.0, 47.0, 45.0],
        }
    )
    assert registry.register_dataframe(df=dataframe, df_id=df_id) == df_id
    assert df_id in registry.registry
    ns.update(
        analyst_registry=registry,
        analyst_df_id=df_id,
        get_global_df_registry=lambda: registry,
        global_df_registry=registry,
    )
    for cell, base_names in (
        (44, {"create_analyst_agent", "prehook_critical_complex"}),
        (57, {"_safe_analyst_invoke", "analyst_node"}),
    ):
        source = "".join(notebook()["cells"][cell]["source"])
        names = set(base_names)
        for node in ast.parse(source).body:
            targets = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name.startswith("_cp5_analyst"):
                    names.add(node.name)
            elif isinstance(node, ast.Assign):
                targets = [
                    target for target in node.targets if isinstance(target, ast.Name)
                ]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                targets = [node.target]
            names.update(
                target.id for target in targets if target.id.startswith("_cp5_analyst")
            )
        execute_definitions(ns, cell, names)
    return ns


class ControlledChatModel(BaseChatModel):
    """Real create_agent/ToolStrategy execution, scripted model boundary only."""

    response_name: str
    payload: dict
    follow_instructions: bool = False
    task_payloads: dict[str, dict] = Field(default_factory=dict)
    required_context: list[str] = Field(default_factory=list)
    scripted_responses: list[dict] = Field(default_factory=list)
    prose_on_calls: list[int] = Field(default_factory=list)
    prose_response: str = "The requested analysis is complete."
    _requests: list = PrivateAttr(default_factory=list)
    _bindings: list = PrivateAttr(default_factory=list)
    _binding_kwargs: list = PrivateAttr(default_factory=list)
    _script_index: int = PrivateAttr(default=0)
    _emitted: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self):
        return "offline-native-completion"

    def bind_tools(self, tools, **kwargs):
        self._bindings.append(tools)
        self._binding_kwargs.append(dict(kwargs))
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._requests.append(messages)
        name = self.response_name
        payload = self.payload
        if self.required_context:
            contexts = [m for m in messages if m.name == "runtime_context"]
            assert (
                contexts
            ), "Native analyst must receive a named runtime_context message"
            context = str(contexts[-1].content)
            for expected in self.required_context:
                encoded = json.dumps(expected, ensure_ascii=False)[1:-1]
                assert (
                    expected in context or encoded in context
                ), f"Missing assigned runtime context: {expected}"
        if self.task_payloads:
            # Inner-agent history may include earlier sibling tasks. Follow the
            # newest explicit runtime task, as the production instructions require.
            contexts = [m for m in messages if m.name == "runtime_context"]
            assert contexts, "Native worker must retain its rendered runtime context"
            context = str(contexts[-1].content)
            matches = [v for k, v in self.task_payloads.items() if k in context]
            assert (
                len(matches) == 1
            ), "Native worker must receive its exact assigned task"
            payload = matches[0]
            assert all(
                v["visualization_id"] in context for v in payload["visualizations"]
            ), "The native model must receive the assigned figure IDs"
        if len(self._requests) in self.prose_on_calls:
            self._emitted.append(None)
            return ChatResult(
                generations=[
                    ChatGeneration(message=AIMessage(content=self.prose_response))
                ]
            )
        if self.scripted_responses and self._script_index < len(
            self.scripted_responses
        ):
            scripted = self.scripted_responses[self._script_index]
            self._script_index += 1
            if "content" in scripted:
                self._emitted.append(None)
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(content=str(scripted["content"]))
                        )
                    ]
                )
            name = scripted["name"]
            payload = scripted.get("args", {})
        if self.follow_instructions and any(
            "call the `respond` tool" in str(m.content) for m in messages
        ):
            name = "respond"
        self._emitted.append(name)
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": name,
                                "args": payload,
                                "id": f"controlled-call-{len(self._requests)}",
                            }
                        ],
                    )
                )
            ]
        )


def cleaner_result():
    return idd_state.CleaningMetadata(
        **FLAGS,
        steps_taken=["Checked missing values and duplicate rows"],
        data_description_after_cleaning="Clean controlled retail fixture",
    )


def initial_description():
    return idd_state.InitialDescription(
        **FLAGS,
        dataset_description="Controlled retail fixture",
        data_sample="region,revenue\nNorth,120",
        notes="No issues",
    )


def _generated_request_state(base, *, scenario=None, existing=...):
    """Run only actual request/message/state assignments, never notebook clients."""
    ns = dict(
        df_name=scenario or "retail_orders",
        df_id=scenario or "retail_orders",
        HumanMessage=HumanMessage,
        RUNTIME=production_runtime(base),
        run_config={"configurable": {"thread_id": "scenario-request-offline"}},
    )

    def selected(node, names):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in names
            for target in node.targets
        ):
            return node
        if isinstance(node, ast.If):
            body = [x for child in node.body if (x := selected(child, names))]
            other = [x for child in node.orelse if (x := selected(child, names))]
            if body or other:
                return ast.copy_location(
                    ast.If(test=node.test, body=body or [ast.Pass()], orelse=other),
                    node,
                )
        return None

    def run(cell, names):
        source = "".join(notebook()["cells"][cell]["source"])
        nodes = [x for node in ast.parse(source).body if (x := selected(node, names))]
        assert nodes, f"No generated request assignments in Cell {cell}"
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                f"<generated request Cell {cell}>",
                "exec",
            ),
            ns,
        )

    if scenario is not None:
        # Retain the real df_name branch condition, not an unused prompt template.
        run(48, {"sample_prompt_text"})
    elif existing is not ...:
        ns["sample_prompt_text"] = existing
    before = ns.get("sample_prompt_text")
    run(51, {"sample_prompt_text", "sample_prompt_final_human", "sample_prompt_tuple"})
    run(72, {"initial_state"})
    return before, ns


@pytest.mark.parametrize("scenario", ["retail_orders", "sample_dirty"])
def test_generated_scenario_request_reaches_initial_native_model(tmp_path, scenario):
    expected, request = _generated_request_state(tmp_path, scenario=scenario)
    ns = load_native(tmp_path, middleware=True)
    execute_definitions(ns, 25, {"analyst_prompt_template_initial"})
    execute_definitions(ns, 44, {"create_initial_analysis_agent"})
    description = initial_description()
    model = ControlledChatModel(
        response_name="InitialDescription", payload=description.model_dump()
    )
    ns.update(initial_description=description, initial_analyst_llm=model)
    agent = ns["create_initial_analysis_agent"](
        user_prompt=request["sample_prompt_text"], df_ids=[scenario]
    )
    state = request["initial_state"]
    result = agent.invoke(state, config=state["_config"])
    assert result["structured_response"] == description
    assert len(model._requests) == 1 and model._emitted == ["InitialDescription"]
    users = [m for m in model._requests[0] if isinstance(m, HumanMessage)]
    assert (
        users[-1].content == expected
    ), "Scenario request was overwritten before the model"
    assert users[-1].name == "user"
    assert state["user_prompt"] == expected
    assert state["messages"][0].content == expected
    assert request["sample_prompt_final_human"].content == expected
    assert request["sample_prompt_tuple"] == ("user", expected)
    assert "DATA CLEANING" in expected and "REPORTING" in expected
    if scenario == "retail_orders":
        assert "regional/channel differences" in expected
        assert "at least three meaningful PNG charts" in expected
    else:
        assert "bar chart of 'category' counts" in expected
        assert "scatter of 'score' vs 'value'" in expected


@pytest.mark.parametrize("existing", [..., None, "", " \n\t", 42])
def test_generated_request_retains_generic_fallback(tmp_path, existing):
    _, request = _generated_request_state(tmp_path, existing=existing)
    prompt = request["sample_prompt_text"]
    assert prompt.startswith("Please analyze the dataset named retail_orders.")
    assert "df_id parameter: `retail_orders`" in prompt
    assert request["initial_state"]["user_prompt"] == prompt
    assert request["initial_state"]["messages"][0].content == prompt
    assert request["sample_prompt_tuple"] == ("user", prompt)


def test_generated_request_preserves_custom_user_text_exactly(tmp_path):
    custom = "  Answer my actual question: revenue by region.\nKeep this wording.  "
    _, request = _generated_request_state(tmp_path, existing=custom)
    assert request["sample_prompt_text"] == custom
    assert request["initial_state"]["user_prompt"] == custom
    assert request["initial_state"]["messages"][0].content == custom


def analysis_insights():
    return idd_state.AnalysisInsights(
        **FLAGS,
        summary="North region revenue leads the controlled retail fixture.",
        correlation_insights="Revenue increases with order value in the sample.",
        anomaly_insights="No outlier is supported by this small controlled sample.",
        recommended_visualizations=[
            idd_state.VizSpec(
                **FLAGS,
                title="Revenue by region",
                viz_type="bar",
                df_id="retail-fixture",
                viz_instructions="Plot total revenue by region.",
                viz_id="retail-region-revenue",
                columns=["region", "revenue"],
                x="region",
                y="revenue",
                hue=None,
                bins=None,
                agg="sum",
                query=None,
                description="Total revenue for each region.",
                limit=None,
                style="whitegrid",
            ),
            idd_state.VizSpec(
                **FLAGS,
                title="Revenue versus order value",
                viz_type="scatter",
                df_id="retail-fixture",
                viz_instructions=(
                    "Plot order value against revenue with a fitted trend line."
                ),
                viz_id="retail-revenue-order-scatter",
                columns=["order_value", "revenue"],
                x="order_value",
                y="revenue",
                hue=None,
                bins=None,
                agg=None,
                query=None,
                description="Relationship between order value and revenue.",
                limit=None,
                style="whitegrid",
            ),
        ],
        recommended_next_steps=["Check regional revenue after the revised chart."],
    )


def analyst_state(
    base,
    *,
    supervisor_instruction=None,
    viz_feedback=None,
    viz_eval_result=None,
    figures=None,
    prior_insights=None,
    history=None,
):
    state = worker_state(base)
    instruction = supervisor_instruction or (
        "Analyze the cleaned retail fixture and report evidence-backed findings."
    )
    state.update(
        user_prompt="Analyze revenue by region and order value.",
        messages=history
        or [
            HumanMessage(content="Analyze revenue by region and order value."),
            AIMessage(content=instruction, name="supervisor"),
        ],
        final_turn_msgs_list=[AIMessage(content=instruction, name="supervisor")],
        next_agent_prompt=instruction,
        analysis_config=idd_state.default_an_config,
        viz_feedback=(
            viz_feedback.feedback
            if isinstance(viz_feedback, idd_state.VizFeedback)
            else viz_feedback
        ),
        viz_grade=(
            viz_eval_result.grade
            if viz_eval_result is not None
            else getattr(viz_feedback, "grade", None)
        ),
        viz_eval_result=viz_eval_result
        or (viz_feedback if isinstance(viz_feedback, idd_state.VizFeedback) else None),
        visualization_results=(
            idd_state.VisualizationResults(**FLAGS, visualizations=figures)
            if figures is not None
            else None
        ),
        viz_results=[item.model_dump() for item in figures or []],
        viz_paths=[item.path for item in figures or []],
        _count_=0,
    )
    if prior_insights is not None:
        state["analysis_insights"] = prior_insights
        state["viz_specs"] = prior_insights.recommended_visualizations
        state["analyst_complete"] = prior_insights.finished_this_task
    return state


def analyst_figures(base):
    """Create exactly two valid PNGs with canonical figure metadata."""
    directory = base / "analyst-visualizations"
    directory.mkdir(parents=True, exist_ok=True)
    items = []
    for index, (title, viz_type) in enumerate(
        [
            ("Regional revenue by region", "bar"),
            ("Revenue versus order value", "scatter"),
        ]
    ):
        path = directory / f"analyst_fixture_{index}.png"
        image = Image.new("RGB", (240, 160), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 25 + index * 10, 180, 135), fill=(40, 90, 160))
        image.save(path, format="PNG")
        items.append(
            idd_state.DataVisualization(
                **FLAGS,
                path=str(path),
                visualization_id=f"analyst-figure-{index}",
                visualization_type=viz_type,
                visualization_description=f"Controlled valid {viz_type} PNG fixture.",
                visualization_style="whitegrid",
                visualization_title=title,
            )
        )
    return items


def _file_writer_namespace(base):
    ns = load_native(base, middleware=True)
    ns["file_writer_tools"] = []
    execute_definitions(ns, 25, {"file_writer_prompt_template"})
    execute_definitions(ns, 57, {"_normalize_meta", "file_writer_node"})
    return ns


@pytest.mark.parametrize(
    "content", ["", "Literal {content} and {file_content}", "Line 1\nLine 2"]
)
def test_file_writer_real_prompt_preserves_supplied_content(tmp_path, content):
    ns = _file_writer_namespace(tmp_path)
    requests = []

    def stop_at_boundary(inputs, config=None):
        requests.append(inputs)
        raise RuntimeError("offline-writer-boundary-reached")

    ns["file_writer_agent"] = SimpleNamespace(invoke=stop_at_boundary)
    state = worker_state(tmp_path)
    state.update(
        next_agent_metadata={
            "file_content": content,
            "file_name": "notes.txt",
            "file_type": "txt",
        },
        report_generator_complete=False,
    )
    with pytest.raises(RuntimeError, match="offline-writer-boundary-reached"):
        ns["file_writer_node"](state)
    assert len(requests) == 1
    assert requests[0]["file_content"] == content
    assert (
        f"Write the following content to the specified file:\n{content}\n"
        in requests[0]["messages"][0].content
    )
    assert not state.get("file_writer_complete")


@pytest.mark.parametrize(
    "mode", ["complete", "unfinished", "expect-reply", "invalid-tool", "native-error"]
)
def test_file_writer_real_prompt_reaches_native_final_manifest(tmp_path, mode):
    from reportlab.pdfgen.canvas import Canvas

    ns = _file_writer_namespace(tmp_path)
    reports, visualizations = tmp_path / "reports", tmp_path / "visualizations"
    reports.mkdir()
    visualizations.mkdir()
    charts = []
    for i in range(3):
        path = visualizations / f"figure-{i}.png"
        Image.new("RGB", (120, 80), (30 + 30 * i, 80, 150)).save(path)
        charts.append(path)
    md, html, pdf = (
        reports / f"final_report.{extension}" for extension in ("md", "html", "pdf")
    )
    md.write_text(
        "# Offline report\n\n"
        + "\n".join(
            f"![Figure {i}](../visualizations/{p.name})" for i, p in enumerate(charts)
        ),
        encoding="utf-8",
    )
    html.write_text(
        "<h1>Offline report</h1>"
        + "".join(f'<img src="../visualizations/{p.name}">' for p in charts),
        encoding="utf-8",
    )
    canvas = Canvas(str(pdf))
    canvas.drawString(30, 800, "Offline manifest fixture")
    canvas.save()
    paths = [md, html, pdf, *charts]
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    files = [
        idd_state.FileResult(
            **FLAGS,
            write_success=True,
            file_path=str(path),
            file_type=path.suffix[1:],
            file_name=path.name,
            file_description="Existing offline fixture",
            is_final_report=path == html,
            category_tag="report" if path in (md, html, pdf) else "visualization",
        )
        for path in paths
    ]

    class ManifestModel(ControlledChatModel):
        def _generate(self, messages, **kwargs):
            if mode == "native-error":
                raise RuntimeError("offline-native-manifest-error")
            return super()._generate(messages, **kwargs)

    payload = idd_state.ListOfFiles(
        **{
            **FLAGS,
            "finished_this_task": mode != "unfinished",
            "expect_reply": mode == "expect-reply",
        },
        files=files,
    ).model_dump()
    model = ManifestModel(
        response_name=(
            "unregistered_writer_tool" if mode == "invalid-tool" else "ListOfFiles"
        ),
        payload={} if mode == "invalid-tool" else payload,
    )
    ns["file_writer_llm"] = model

    def reject_ordinary_writer(*args, **kwargs):
        raise AssertionError("Final manifest must not invoke ordinary file writer")

    ns["file_writer_agent"] = SimpleNamespace(invoke=reject_ordinary_writer)
    state = worker_state(tmp_path)
    state["_config"]["configurable"]["runtime"] = ns["RUNTIME"]
    state.update(
        report_generator_complete=True,
        report_results=idd_state.ReportResults(
            **FLAGS,
            markdown_report_path=str(md),
            html_report_path=str(html),
            pdf_report_path=str(pdf),
        ),
        visualization_results=idd_state.VisualizationResults(
            **FLAGS,
            visualizations=[
                idd_state.DataVisualization(
                    **FLAGS,
                    path=str(path),
                    visualization_id=f"figure-{i}",
                    visualization_type="bar",
                    visualization_title=f"Figure {i}",
                    visualization_description="Offline fixture",
                    visualization_style="matplotlib",
                )
                for i, path in enumerate(charts)
            ],
        ),
    )
    if mode == "invalid-tool":
        with pytest.raises(GraphRecursionError):
            ns["file_writer_node"](state)
        assert not state.get("file_writer_complete")
    elif mode == "native-error":
        with pytest.raises(RuntimeError, match="offline-native-manifest-error"):
            ns["file_writer_node"](state)
        assert not state.get("file_writer_complete")
    else:
        result = ns["file_writer_node"](state)
        assert result["file_writer_complete"] is (mode == "complete")
        assert result["last_agent_finished_this_task"] is (mode == "complete")
        assert len(result["file_results"]) == 6
        assert model._emitted == ["ListOfFiles"]
        assert all(
            path.as_posix()
            in str(model._requests[0][-1].content)
            .replace("\\\\", "/")
            .replace("\\", "/")
            for path in paths
        )
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths} == before


def worker_state(base):
    return dict(
        _config={"configurable": {"thread_id": "native-worker-fixture"}},
        user_prompt="Plot the controlled retail fixture",
        messages=[HumanMessage(content="Plot the controlled retail fixture")],
        available_df_ids=["retail-fixture"],
        individual_viz_task="Plot the controlled retail fixture",
        cleaning_metadata=cleaner_result(),
        initial_description=initial_description(),
        viz_specs=[],
        viz_results=[],
        viz_paths=[],
        viz_tasks=[],
        artifacts_path=str(base / "artifacts"),
        run_id="native-fixture",
        final_turn_msgs_list=[],
    )


def test_dispatched_viz_workers_isolate_sibling_and_revision_checkpoint_history(
    tmp_path,
):
    from idd_graph import assign_viz_workers

    ns = load_native(tmp_path, middleware=True)
    items = figures(tmp_path)[:2]
    specs = [
        analysis_insights()
        .recommended_visualizations[0]
        .model_copy(
            update={
                "viz_id": item.visualization_id,
                "viz_instructions": f"Render only assignment {index}.",
            }
        )
        for index, item in enumerate(items)
    ]
    state = worker_state(tmp_path)
    outer = state["_config"]
    outer["tags"] = ["parent"]
    outer["configurable"]["runtime"] = ns["RUNTIME"]
    outer_id = outer["configurable"]["thread_id"]
    state.update(viz_specs=specs, viz_tasks=[spec.viz_instructions for spec in specs])
    model = ControlledChatModel(
        response_name="VisualizationResults",
        payload={},
        scripted_responses=[
            {
                "name": "VisualizationResults",
                "args": idd_state.VisualizationResults(
                    **FLAGS, visualizations=[item]
                ).model_dump(),
            }
            for item in items * 2
        ],
    )
    ns["visualization_orchestrator_llm"] = model
    agent = ns["create_visualization_agent"](["retail-fixture"])
    ns["visualization_agent"] = agent
    configs = []

    for revision in (0, 1):
        sends = assign_viz_workers({**state, "viz_revise_count": revision})
        assert len(sends) == 2
        for index, (send, item) in enumerate(zip(sends, items)):
            assert send.node == "viz_worker"
            assert send.arg["viz_spec"] is specs[index]
            # Run the real generated worker after its sibling, so any shared
            # checkpoint would deliver the earlier sibling's assignment.
            result = ns["viz_worker"](send.arg)
            assert result["viz_results"][0]["visualization_id"] == item.visualization_id
            assert list(map(Path, result["viz_paths"])) == [Path(item.path)]
            configs.append(send.arg["_config"])

    assert len(model._requests) == 4
    for request, item in zip(model._requests, items * 2):
        assignments = [
            json.loads(m.content)["assigned_spec"]["viz_id"]
            for m in request
            if m.name == "runtime_context"
        ]
        assert assignments == [
            item.visualization_id
        ], "A prior worker assignment reached the model"
        assert not any(
            isinstance(m, ToolMessage) and m.name == "VisualizationResults"
            for m in request
        ), "A prior worker completion reached the model"

    assert [c["configurable"]["thread_id"] for c in configs] == [
        f"{outer_id}:viz:{revision}:{index}" for revision in (0, 1) for index in (0, 1)
    ]
    assert outer["configurable"]["thread_id"] == outer_id
    for config, item in zip(configs, items * 2):
        assert (
            config is not outer and config["configurable"] is not outer["configurable"]
        )
        assert config["tags"] == ["parent"]
        assert config["configurable"]["runtime"] is ns["RUNTIME"]
        saved = agent.get_state(config).values["structured_response"]
        assert saved.visualizations[0].visualization_id == item.visualization_id


@pytest.mark.parametrize("upstream_finished", [False, True])
def test_viz_worker_delivers_complete_spec_and_explicit_python_binding(
    tmp_path, monkeypatch, upstream_finished
):
    from tests.unit.test_figure_provenance import plot_namespace, apply_join

    ns = plot_namespace(tmp_path, monkeypatch)
    spec = idd_state.VizSpec(
        **{**FLAGS, "finished_this_task": upstream_finished},
        viz_id="net-distribution",
        title="Net distribution",
        viz_type="histogram",
        df_id="retail-fixture",
        columns=["net"],
        x="net",
        bins=3,
        y=None,
        hue=None,
        agg=None,
        query=None,
        description="Net distribution",
        limit=None,
        style="matplotlib",
        viz_instructions="Plot the distribution with the specified bins.",
    )
    path = ns["RUNTIME"].artifacts_dir / "native-distribution.png"
    code = (
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\nax.hist(df['net'], bins=3)\n"
        "ax.set(xlabel='Net revenue', ylabel='Orders', title='Net distribution')\n"
        f"fig.savefig({str(path)!r})\nplt.close(fig)\nprint({str(path)!r})"
    )
    item = idd_state.DataVisualization(
        **FLAGS,
        path=str(path),
        visualization_id=spec.viz_id,
        visualization_title=spec.title,
        visualization_type="histogram",
        visualization_style="matplotlib",
        visualization_description="Three bins of registered net revenue.",
    )
    model = ControlledChatModel(
        response_name="VisualizationResults",
        payload=idd_state.VisualizationResults(
            **FLAGS, visualizations=[item]
        ).model_dump(),
        required_context=[
            "Every Python call starts with a fresh namespace",
            "Pass df_id explicitly on each data call",
        ],
        scripted_responses=[
            {"name": "python_repl_tool", "args": {"code": code, "df_id": spec.df_id}}
        ],
    )
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"]([spec.df_id])
    state = worker_state(tmp_path)
    state.update(
        viz_spec=spec, viz_specs=[spec], individual_viz_task=spec.viz_instructions
    )
    original_spec = spec.model_dump(mode="json")
    update = ns["viz_worker"](state)
    joined = apply_join({**state, **update}, ns["viz_join"]({**state, **update}))
    assert joined["visualization_complete"] is True
    assert (
        joined["visualization_results"].visualizations[0].visualization_id
        == spec.viz_id
    )
    with Image.open(path) as image:
        image.verify()
    assert state["viz_spec"].model_dump(mode="json") == original_spec
    assert state["viz_specs"][0].model_dump(mode="json") == original_spec
    rendering_spec = {
        k: v for k, v in original_spec.items() if k != "finished_this_task"
    }
    rendered_specs = []
    for request in model._requests:
        context = json.loads(
            next(m.content for m in request if m.name == "runtime_context")
        )
        rendered_specs.append(context["assigned_spec"])
        assignment = next(
            m.content for m in request if m.name == "visualization_assignment"
        )
        for task in (context["visualization_task"], assignment):
            parsed, _ = json.JSONDecoder().raw_decode(
                task.split("Complete assigned VizSpec: ", 1)[1]
            )
            rendered_specs.append(parsed)
    assert len(rendered_specs) == 6
    assert all(v == rendering_spec for v in rendered_specs), [
        v.get("finished_this_task") for v in rendered_specs
    ]
    assert model._emitted == ["python_repl_tool", "VisualizationResults"]
    tool = next(
        t for t in model._bindings[0] if getattr(t, "name", None) == "python_repl_tool"
    )
    assert "fresh namespace" in tool.description
    assert (
        "df_id" in tool.description
        and "not Python variable aliases" in tool.description
    )


def test_viz_repeated_python_errors_stop_before_recursion(tmp_path):
    ns, _ = _repl_scope_fixture(tmp_path)
    model = ControlledChatModel(
        response_name="VisualizationResults",
        payload={},
        scripted_responses=[{"name": "python_repl_tool", "args": {"code": "print(df)"}}]
        * 90,
    )
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"](["scope_a"])
    with pytest.raises(
        ValueError, match="Visualization repeated unchanged Python errors"
    ):
        ns["viz_worker"](worker_state(tmp_path))
    assert len(model._requests) == 4
    assert "VisualizationResults" not in model._emitted


def test_viz_python_error_correction_and_new_assignment_share_native_thread(tmp_path):
    ns, _ = _repl_scope_fixture(tmp_path)
    result = idd_state.VisualizationResults(
        **FLAGS, visualizations=figures(tmp_path)
    ).model_dump()
    bad = {"name": "python_repl_tool", "args": {"code": "print(df)"}}
    good = {
        "name": "python_repl_tool",
        "args": {"code": "print(df['value'].sum())", "df_id": "scope_a"},
    }
    complete = {"name": "VisualizationResults", "args": result}
    model = ControlledChatModel(
        response_name="VisualizationResults",
        payload=result,
        scripted_responses=[bad, bad, bad, good, complete] * 2,
    )
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"](["scope_a"])
    state = worker_state(tmp_path)
    original = list(state["messages"])
    for assignment in ("First assignment", "Second assignment"):
        state["individual_viz_task"] = assignment
        assert ns["viz_worker"](state)["viz_results"]
    assert state["messages"] == original
    assert model._emitted == ["python_repl_tool"] * 4 + ["VisualizationResults"] + [
        "python_repl_tool"
    ] * 4 + ["VisualizationResults"]
    assert len(model._requests) == 10


def test_viz_successful_calculation_resets_error_streak(tmp_path):
    ns, _ = _repl_scope_fixture(tmp_path)
    result = idd_state.VisualizationResults(
        **FLAGS, visualizations=figures(tmp_path)
    ).model_dump()
    bad = {"name": "python_repl_tool", "args": {"code": "print(df)"}}
    good = {
        "name": "python_repl_tool",
        "args": {"code": "print(df['value'].sum())", "df_id": "scope_a"},
    }
    model = ControlledChatModel(
        response_name="VisualizationResults",
        payload=result,
        scripted_responses=[bad, bad, bad, good, bad, bad, bad, good],
    )
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"](["scope_a"])
    assert ns["viz_worker"](worker_state(tmp_path))["viz_results"]
    assert len(model._requests) == 9


@pytest.mark.parametrize("repeat", [False, True])
def test_viz_distinguishes_new_and_alternating_python_errors(tmp_path, repeat):
    ns, _ = _repl_scope_fixture(tmp_path)
    result = idd_state.VisualizationResults(
        **FLAGS, visualizations=figures(tmp_path)
    ).model_dump()
    codes = (
        ["print(missing_a)", "print(missing_b)"] * 4
        if repeat
        else [f"print(missing_{i})" for i in range(5)]
    )
    model = ControlledChatModel(
        response_name="VisualizationResults",
        payload=result,
        scripted_responses=[
            {"name": "python_repl_tool", "args": {"code": code}} for code in codes
        ],
    )
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"](["scope_a"])
    if repeat:
        with pytest.raises(
            ValueError, match="Visualization repeated unchanged Python errors"
        ):
            ns["viz_worker"](worker_state(tmp_path))
        assert len(model._requests) == 5
        assert "VisualizationResults" not in model._emitted
    else:
        assert ns["viz_worker"](worker_state(tmp_path))["viz_results"]
        assert len(model._requests) == 6


def _viz_retrieval_fixture(base, calls, model_type=ControlledChatModel):
    ns = load_native(base, middleware=True)
    items = figures(base)
    model = model_type(
        response_name="VisualizationResults",
        payload=idd_state.VisualizationResults(
            **FLAGS, visualizations=items[:1]
        ).model_dump(),
        scripted_responses=calls,
    )
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"](["retail-fixture"])
    state = worker_state(base)
    state.update(
        user_prompt="Analyze the whole dataset, produce all figures and a final report.",
        next_agent_prompt="Please generate all requested visualizations for the cleaned dataset. Create histograms, bar charts, and scatter plots as PNG files.",
        individual_viz_task="Create only the assigned controlled bar chart.",
        artifacts_path=str(base),
    )
    return ns, model, state, items


@pytest.mark.parametrize("renderer", ["custom", "builtin"])
def test_assigned_worker_inspects_its_real_png_without_sibling_inventory(
    tmp_path, monkeypatch, renderer
):
    import base64

    from langchain_openai.chat_models.base import _construct_responses_api_input
    from tests.unit.test_figure_provenance import apply_join, plot_namespace

    ns = plot_namespace(tmp_path, monkeypatch)
    root = ns["RUNTIME"].artifacts_dir
    directory = root / "visualizations"
    directory.mkdir(parents=True)
    sibling = directory / "sibling-owned.png"
    Image.new("RGB", (16, 16), "red").save(sibling)
    spec = idd_state.VizSpec(
        **FLAGS,
        viz_id="assigned-scatter",
        title="Gross vs net",
        viz_type="scatter",
        df_id="retail-fixture",
        x="gross",
        y="net",
        columns=["gross", "net"],
        hue=None,
        bins=None,
        agg=None,
        query=None,
        description="Gross and net values",
        limit=None,
        style="default",
        viz_instructions="Plot gross against net.",
    )

    class InspectionModel(ControlledChatModel):
        def _generate(self, messages, **kwargs):
            context = json.loads(
                next(
                    m.content for m in reversed(messages) if m.name == "runtime_context"
                )
            )
            stage = len(self._requests)
            if stage == 0:
                if renderer == "custom":
                    path = context["custom_plot_output_path"]
                    self._owned_png = path
                    call = {
                        "name": "python_repl_tool",
                        "args": {
                            "df_id": spec.df_id,
                            "code": (
                                "import matplotlib.pyplot as plt\n"
                                "fig, ax = plt.subplots()\n"
                                "ax.scatter(df['gross'], df['net'])\n"
                                f"fig.savefig({path!r})\nplt.close(fig)\nprint({path!r})"
                            ),
                        },
                    }
                else:
                    call = {
                        "name": "create_scatter_plot",
                        "args": {"df_id": spec.df_id, "x": "gross", "y": "net"},
                    }
            elif stage == 1:
                if renderer == "builtin":
                    self._owned_png = json.loads(messages[-1].content)["image_path"]
                assert Path(self._owned_png).is_file()
                call = {
                    "name": "list_visualizations",
                    "args": {"artifacts_dir": root.as_posix()},
                }
            elif stage == 2:
                listing = messages[-1]
                assert isinstance(listing, ToolMessage)
                assert listing.tool_call_id == "controlled-call-2"
                visible = str(listing.content).partition("\n")[2]
                assert visible.lstrip().startswith("["), listing.content
                paths = {Path(x["path"]) for x in json.loads(visible)}
                assert paths == {
                    Path(self._owned_png)
                }, "Assigned worker inventory disclosed sibling or non-assignment PNGs"
                assert sibling.name not in listing.content
                call = {
                    "name": "get_visualization",
                    "args": {"path": sibling.as_posix(), "include_preview": True},
                }
            elif stage == 3:
                refused = messages[-1]
                assert isinstance(refused, ToolMessage)
                assert refused.tool_call_id == "controlled-call-3"
                assert refused.status == "error" and "assigned" in refused.content
                assert not refused.artifact
                call = {
                    "name": "get_visualization",
                    "args": {"visualization_id": spec.viz_id, "include_preview": True},
                }
            else:
                assert stage == 4
                preview = messages[-1]
                assert isinstance(preview, ToolMessage)
                assert preview.tool_call_id == "controlled-call-4"
                wire = _construct_responses_api_input([preview])[0]
                image = next(
                    block for block in wire["output"] if block["type"] == "input_image"
                )
                actual = Path(self._owned_png).read_bytes()
                assert base64.b64decode(image["image_url"].split(",", 1)[1]) == actual
                item = idd_state.DataVisualization(
                    **FLAGS,
                    path=self._owned_png,
                    visualization_id=spec.viz_id,
                    visualization_type="scatter",
                    visualization_title=spec.title,
                    visualization_description="Actual gross and net values",
                    visualization_style="default",
                )
                call = {
                    "name": "VisualizationResults",
                    "args": idd_state.VisualizationResults(
                        **FLAGS, visualizations=[item]
                    ).model_dump(),
                }
            self.scripted_responses.append(call)
            return super()._generate(messages, **kwargs)

    model = InspectionModel(response_name="VisualizationResults", payload={})
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"]([spec.df_id])
    state = worker_state(tmp_path)
    state.update(viz_spec=spec, viz_specs=[spec], artifacts_path=str(root))
    state["_config"]["configurable"]["runtime"] = ns["RUNTIME"]
    out = ns["viz_worker"](state)
    joined = apply_join({**state, **out}, ns["viz_join"]({**state, **out}))
    result = joined["visualization_results"].visualizations[0]
    assert result.visualization_id == spec.viz_id
    assert Path(result.path) != sibling
    assert model._emitted[-1] == "VisualizationResults"
    assert len(model._requests) == 5


@pytest.mark.parametrize(
    "case",
    [
        "empty",
        "prose",
        "blocker",
        "normal",
        "no-preview",
        "missing",
        "changed-before",
        "changed-during",
        "wrong-id",
        "sibling",
        "unfinished",
        "malformed",
        "second-empty",
        "invalid-call",
        "refusal",
        "refusal-block",
        "incomplete",
        "length",
        "content_filter",
        "normal-incomplete",
        "final-incomplete-call",
        "final-incomplete",
        "final-failed",
        "final-cancelled",
        "final-refusal",
        "final-refusal-block",
        "final-length",
        "final-content_filter",
        "native-error",
    ],
)
def test_viz_missing_completion_after_owned_preview(tmp_path, monkeypatch, case):
    from tests.unit.test_figure_provenance import apply_join, plot_namespace

    ns = plot_namespace(tmp_path, monkeypatch)
    runtime = ns["RUNTIME"]
    runtime.viz_dir.mkdir(parents=True, exist_ok=True)
    spec = (
        analysis_insights()
        .recommended_visualizations[1]
        .model_copy(
            update=dict(
                x="gross",
                y="net",
                columns=["gross", "net"],
                title="Gross vs net",
                viz_instructions=(
                    "Plot gross against net with a trendline."
                    if case == "blocker"
                    else "Plot gross against net."
                ),
                description="Gross vs net",
            )
        )
    )
    writes = []
    ns["update_memory_with_kind"] = lambda *a, **kw: writes.append(kw)

    class ScatterModel(ControlledChatModel):
        def _generate(self, messages, **kwargs):
            context = json.loads(
                next(
                    m.content for m in reversed(messages) if m.name == "runtime_context"
                )
            )
            path = Path(context["custom_plot_output_path"])
            stage = len(self._requests)
            if stage == 0:
                code = (
                    "import matplotlib.pyplot as plt\n"
                    "fig, ax = plt.subplots()\nax.scatter(df['gross'], df['net'])\n"
                    f"fig.savefig({path.as_posix()!r})\nplt.close(fig)\nprint({path.as_posix()!r})"
                )
                call = {
                    "name": "python_repl_tool",
                    "args": {"df_id": spec.df_id, "code": code},
                }
            elif stage == 1:
                assert path.is_file()
                call = {
                    "name": "get_visualization",
                    "args": {
                        "visualization_id": spec.viz_id,
                        "include_preview": case != "no-preview",
                    },
                }
            elif stage == 2 and case not in ("normal", "normal-incomplete"):
                preview = messages[-1]
                assert isinstance(preview, ToolMessage) and preview.status == "success"
                if case != "no-preview":
                    assert (
                        preview.artifact["idd_owned_preview_png_sha256"]
                        == hashlib.sha256(path.read_bytes()).hexdigest()
                    )
                if case == "missing":
                    path.unlink()
                if case == "changed-before":
                    Image.new("RGB", (16, 16), "blue").save(path)
                call = {
                    "content": {
                        "prose": "Saved the chart.",
                        "blocker": "The required trendline is missing.",
                    }.get(case, "")
                }
            else:
                assert stage == (2 if case in ("normal", "normal-incomplete") else 3)
                if stage == 3:
                    assert {t.name for t in self._bindings[-1]} == {
                        "VisualizationResults"
                    }
                    assert self._binding_kwargs[-1]["tool_choice"] == "any"
                    assert path.as_posix() in str(messages[-1].content)
                    assert spec.viz_id in str(messages[-1].content)
                    assert "unfinished" in str(messages[-1].content)
                    if case == "native-error":
                        raise RuntimeError("controlled native failure")
                if case == "changed-during":
                    Image.new("RGB", (16, 16), "red").save(path)
                if case == "sibling":
                    other = path.with_name("sibling.png")
                    other.write_bytes(path.read_bytes())
                    path = other
                item = idd_state.DataVisualization(
                    **FLAGS,
                    path=path.as_posix(),
                    visualization_type="scatter",
                    visualization_id="other" if case == "wrong-id" else spec.viz_id,
                    visualization_title=spec.title,
                    visualization_style="default",
                    visualization_description=spec.description,
                )
                payload = idd_state.VisualizationResults(
                    **FLAGS, visualizations=[item]
                ).model_dump()
                if case == "unfinished" or (
                    case == "blocker"
                    and isinstance(messages[-2], AIMessage)
                    and "trendline is missing" in messages[-2].content
                ):
                    payload.update(finished_this_task=False, visualizations=[])
                call = {
                    "name": "VisualizationResults",
                    "args": {} if case == "malformed" else payload,
                }
                if case == "second-empty":
                    call = {"content": ""}
            self.scripted_responses.append(call)
            result = super()._generate(messages, **kwargs)
            if stage == (3 if case.startswith("final-") else 2):
                # Even a well-formed native call cannot override provider failure.
                reply = result.generations[0].message
                marker = case.removeprefix("final-").removeprefix("normal-")
                if marker == "invalid-call":
                    reply.invalid_tool_calls = [
                        dict(
                            name="VisualizationResults", args="{", id="bad", error="invalid"
                        )
                    ]
                elif marker == "incomplete-call":
                    reply.content = [{"type": "function_call", "status": "incomplete"}]
                elif marker == "refusal-block":
                    reply.content = [{"type": "refusal", "refusal": "Refused"}]
                elif marker == "refusal":
                    reply.additional_kwargs["refusal"] = "Refused"
                elif marker in ("incomplete", "failed", "cancelled"):
                    reply.response_metadata["status"] = marker
                elif marker in ("length", "content_filter"):
                    reply.response_metadata["finish_reason"] = marker
            return result

    model = ScatterModel(response_name="VisualizationResults", payload={})
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"]([spec.df_id])
    state = worker_state(tmp_path)
    state.update(
        viz_spec=spec, viz_specs=[spec], artifacts_path=str(runtime.artifacts_dir)
    )
    state["_config"]["configurable"]["runtime"] = runtime
    if case in ("empty", "prose", "normal"):
        out = ns["viz_worker"](state)
        assert len(writes) == 1
        joined = apply_join({**state, **out}, ns["viz_join"]({**state, **out}))
        (figure,) = joined["visualization_results"].visualizations
        assert figure.visualization_id == spec.viz_id and Path(figure.path).is_file()
        assert joined["visualization_complete"]
        assert model._emitted[-1] == "VisualizationResults"
        assert len(model._requests) == (3 if case == "normal" else 4)
        saved = ns["visualization_agent"].get_state(state["_config"]).values
        assert (
            saved["structured_response"].visualizations[0].visualization_id
            == spec.viz_id
        )
        if case != "normal":
            previous, decision, final, receipt = saved["messages"][-4:]
            assert isinstance(decision, HumanMessage)
            assert decision.name == "visualization_completion"
            assert model._requests[-1][-2:] == [previous, decision]
            assert isinstance(previous, AIMessage) and not previous.tool_calls
            assert previous.content == ("Saved the chart." if case == "prose" else "")
            assert final.tool_calls[0]["id"] == receipt.tool_call_id
            assert receipt.name == "VisualizationResults"
    else:
        no_retry = case in (
            "no-preview",
            "missing",
            "changed-before",
            "normal-incomplete",
            "invalid-call",
            "refusal",
            "refusal-block",
            "incomplete",
            "length",
            "content_filter",
        )
        error = RuntimeError if case == "native-error" else ValueError
        expected = {
            "native-error": "controlled native failure",
            "unfinished": "did not complete its required figures",
            "blocker": "did not complete its required figures",
            "second-empty": "one native VisualizationResults",
            "malformed": "one native VisualizationResults",
        }.get(
            case,
            (
                "no canonical structured response"
                if no_retry
                else "must identify the verified assigned PNG"
            ),
        )
        if case == "normal-incomplete" or case.startswith("final-"):
            expected = "refused or incomplete"
        with pytest.raises(error, match=expected):
            ns["viz_worker"](state)
        assert len(model._bindings) == (3 if no_retry else 4)
        assert not writes and not state["viz_results"] and not state["viz_paths"]


def test_viz_parallel_completion_cannot_claim_sibling_preview(tmp_path, monkeypatch):
    from threading import Barrier
    from idd_graph import assign_viz_workers
    from tests.unit.test_figure_provenance import plot_namespace

    ns = plot_namespace(tmp_path, monkeypatch)
    runtime = ns["RUNTIME"]
    runtime.viz_dir.mkdir(parents=True, exist_ok=True)
    specs = analysis_insights().recommended_visualizations
    paths = {}
    inspected = Barrier(2, timeout=20)

    class ParallelModel(ControlledChatModel):
        def _generate(self, messages, **kwargs):
            ctx = json.loads(
                next(m.content for m in messages if m.name == "runtime_context")
            )
            vid = ctx["assigned_spec"]["viz_id"]
            path = Path(ctx["custom_plot_output_path"])
            if vid not in paths:
                # Identical image bytes must not make the two reserved paths interchangeable.
                Image.new("RGB", (16, 16), "blue").save(path)
                paths[vid] = path
                call = dict(
                    name="get_visualization",
                    id=vid,
                    args=dict(visualization_id=vid, include_preview=True),
                )
            elif isinstance(messages[-1], ToolMessage):
                assert messages[-1].artifact["idd_owned_preview_png_sha256"]
                inspected.wait()
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage(content=""))]
                )
            else:
                assert path.as_posix() in messages[-1].content
                other = next(p for k, p in paths.items() if k != vid)
                assert other.as_posix() not in messages[-1].content
                item = idd_state.DataVisualization(
                    **FLAGS,
                    path=other.as_posix(),
                    visualization_id=vid,
                    visualization_title="Sibling",
                    visualization_description="Wrong path",
                    visualization_type="scatter",
                    visualization_style="default",
                )
                call = dict(
                    name="VisualizationResults",
                    id="final-" + vid,
                    args=idd_state.VisualizationResults(
                        **FLAGS, visualizations=[item]
                    ).model_dump(),
                )
            return ChatResult(
                generations=[
                    ChatGeneration(message=AIMessage(content="", tool_calls=[call]))
                ]
            )

    model = ParallelModel(response_name="VisualizationResults", payload={})
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"](["retail-fixture"])
    state = worker_state(tmp_path)
    state["_config"]["configurable"]["runtime"] = runtime
    state.update(viz_specs=specs, viz_tasks=[s.viz_instructions for s in specs])
    sends = assign_viz_workers(state)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(ns["viz_worker"], send.arg) for send in sends]
        for future in futures:
            with pytest.raises(
                ValueError, match="must identify the verified assigned PNG"
            ):
                future.result(timeout=30)
    assert len(set(paths.values())) == 2 and len(model._bindings) == 6


def test_viz_worker_scope_is_current_assignment_not_pipeline_or_perfection(tmp_path):
    class ScopeModel(ControlledChatModel):
        def _generate(self, messages, **kwargs):
            assert not any(
                m.name == "supervisor"
                and "generate all requested visualizations" in str(m.content)
                for m in messages
            ), "Pipeline-wide instruction is still delivered as this worker's supervisor assignment"
            runtime = json.loads(
                next(
                    m.content for m in reversed(messages) if m.name == "runtime_context"
                )
            )
            assignment = next(
                m for m in reversed(messages) if m.name == "visualization_assignment"
            )
            assert isinstance(assignment, HumanMessage)
            assert "only this worker's assigned visualization" in assignment.content
            assert "VisualizationResults" in assignment.content
            assert (
                runtime["original_user_request"]
                == "Analyze the whole dataset, produce all figures and a final report."
            )
            assert runtime["pipeline_assignment"].startswith(
                "Please generate all requested visualizations"
            )
            assert (
                "Create only the assigned controlled bar chart"
                in runtime["visualization_task"]
            )
            assert not any(m.name == "supervisor" for m in messages)
            assert "top marks" not in str(
                runtime
            ) and "Never stop or hand back" not in str(runtime)
            return super()._generate(messages, **kwargs)

    ns, model, state, _ = _viz_retrieval_fixture(tmp_path, [], ScopeModel)
    assert ns["viz_worker"](state)["viz_results"]
    assert model._emitted == ["VisualizationResults"]


@pytest.mark.parametrize("tool_name", ["get_visualization", "list_visualizations"])
def test_viz_unchanged_nonempty_retrieval_stops_without_completion(tmp_path, tool_name):
    path = str(tmp_path / "visualizations" / "owned_chart_0.png")
    args = (
        {"path": path}
        if tool_name == "get_visualization"
        else {"artifacts_dir": str(tmp_path)}
    )
    ns, model, state, _ = _viz_retrieval_fixture(
        tmp_path, [{"name": tool_name, "args": args}] * 90
    )
    with pytest.raises(
        ValueError, match="Visualization repeated unchanged retrieval results"
    ):
        ns["viz_worker"](state)
    assert len(model._requests) == 4
    assert "VisualizationResults" not in model._emitted
    results = [
        m
        for m in model._requests[-1]
        if isinstance(m, ToolMessage) and m.name == tool_name
    ]
    assert results and all("not found" not in str(m.content).lower() for m in results)


@pytest.mark.parametrize("repair", [True, False])
def test_viz_unchanged_preview_gets_one_actionable_request_before_stop(
    tmp_path, repair
):
    import base64

    from langchain_openai.chat_models.base import _construct_responses_api_input

    path = tmp_path / "visualizations" / "owned_chart_0.png"
    repeated = {
        "name": "get_visualization",
        "args": {"path": str(path), "include_preview": True},
    }
    feedback = "This visualization lookup returned no new evidence."

    class ProgressModel(ControlledChatModel):
        def _generate(self, messages, **kwargs):
            text_messages = [m for m in messages if feedback in str(m.content)]
            names = {getattr(tool, "name", None) for tool in self._bindings[-1]}
            reads = {
                "get_visualization",
                "list_visualizations",
                "get_dataframe_schema",
                "get_column_names",
                "list_available_files",
                "read_file",
            }
            if len(self._requests) == 3:
                assert names.isdisjoint(
                    reads
                ), "The corrective request still offers stale reads"
                assert "python_repl_tool" in names
                assert {"search_memory", "manage_memory"}.isdisjoint(names)
                assert (
                    len(text_messages) == 1
                ), "No in-band correction before the guard stops"
                result = text_messages[0]
                assert isinstance(result, ToolMessage)
                assert result.tool_call_id == "controlled-call-3"
                wire = _construct_responses_api_input([result])[0]
                assert wire["call_id"] == result.tool_call_id
                image = next(x for x in wire["output"] if x["type"] == "input_image")
                assert base64.b64decode(image["image_url"].split(",", 1)[1]) == initial
            else:
                assert not text_messages, "Correction should be confined to one request"
                assert reads.issubset(names)
            return super()._generate(messages, **kwargs)

    ns, model, state, _ = _viz_retrieval_fixture(
        tmp_path, [repeated] * 3, ProgressModel
    )
    initial = path.read_bytes()
    if repair:
        model.scripted_responses.append(
            {
                "name": "python_repl_tool",
                "args": {
                    "code": (
                        "import matplotlib.pyplot as plt\n"
                        "fig, ax = plt.subplots()\n"
                        "ax.bar(['A', 'B'], [10, 20])\n"
                        "ax.set_title('Corrected render')\n"
                        f"fig.savefig({path.as_posix()!r})\nplt.close(fig)\nprint({path.as_posix()!r})"
                    )
                },
            }
        )
        update = ns["viz_worker"](state)
        assert update["viz_results"] and path.read_bytes() != initial
        with Image.open(path) as png:
            png.verify()
        assert model._emitted[-2:] == ["python_repl_tool", "VisualizationResults"]
        assert len(model._requests) == 5
    else:
        model.scripted_responses.append(repeated)
        with pytest.raises(
            ValueError, match="Visualization repeated unchanged retrieval"
        ):
            ns["viz_worker"](state)
        assert model._emitted == ["get_visualization"] * 4
        assert path.read_bytes() == initial


def test_viz_alternating_stale_retrievals_stop(tmp_path):
    lookup = {
        "name": "get_visualization",
        "args": {"path": str(tmp_path / "visualizations/owned_chart_0.png")},
    }
    inventory = {
        "name": "list_visualizations",
        "args": {"artifacts_dir": str(tmp_path)},
    }
    ns, model, state, _ = _viz_retrieval_fixture(tmp_path, [lookup, inventory] * 45)
    with pytest.raises(
        ValueError, match="Visualization repeated unchanged retrieval results"
    ):
        ns["viz_worker"](state)
    assert len(model._requests) == 5
    assert "VisualizationResults" not in model._emitted


def test_viz_new_preview_paging_and_figure_are_retrieval_progress(tmp_path):
    path = str(tmp_path / "visualizations/owned_chart_0.png")
    calls = [
        {"name": "get_visualization", "args": {"path": path}},
        {"name": "get_visualization", "args": {"path": path, "include_preview": True}},
        {
            "name": "list_visualizations",
            "args": {"artifacts_dir": str(tmp_path), "start": 0, "limit": 1},
        },
        {
            "name": "list_visualizations",
            "args": {"artifacts_dir": str(tmp_path), "start": 1, "limit": 1},
        },
    ]
    ns, model, state, _ = _viz_retrieval_fixture(
        tmp_path, [c for call in calls for c in [call] * 3]
    )
    assert ns["viz_worker"](state)["viz_results"]
    assert len(model._requests) == 13
    assert any(
        isinstance(m, ToolMessage) and isinstance(m.content, list)
        for m in model._requests[-1]
    )


def test_viz_retrieval_bound_resets_for_new_assignment_same_thread(tmp_path):
    call = {
        "name": "get_visualization",
        "args": {"path": str(tmp_path / "visualizations/owned_chart_0.png")},
    }
    ns, model, state, _ = _viz_retrieval_fixture(tmp_path, [])
    complete = {"name": "VisualizationResults", "args": model.payload}
    model.scripted_responses = [call, call, call, complete] * 2
    original = list(state["messages"])
    for name in ("First assigned chart", "Second assigned chart"):
        state["individual_viz_task"] = name
        assert ns["viz_worker"](state)["viz_results"]
    assert state["messages"] == original
    assert len(model._requests) == 8


def test_viz_successful_python_work_resets_retrieval_streak(tmp_path):
    call = {
        "name": "get_visualization",
        "args": {"path": str(tmp_path / "visualizations/owned_chart_0.png")},
    }
    work = {"name": "python_repl_tool", "args": {"code": "print(2 + 3)"}}
    ns, model, state, _ = _viz_retrieval_fixture(
        tmp_path, [call] * 3 + [work] + [call] * 3
    )
    assert ns["viz_worker"](state)["viz_results"]
    assert len(model._requests) == 8


@pytest.mark.parametrize(
    "decision",
    [
        "complete",
        "repeat",
        "redraw",
        "new_analysis",
        "terminal",
        "terminal_preview",
        "terminal_empty",
        "terminal_unfinished",
        "terminal_wrong_path",
    ],
)
def test_viz_repeated_python_checks_of_unchanged_owned_png_are_bounded(
    tmp_path, monkeypatch, decision
):
    from tests.unit.test_figure_provenance import plot_namespace

    ns = plot_namespace(tmp_path, monkeypatch)
    runtime = ns["RUNTIME"]
    spec = idd_state.VizSpec(
        **FLAGS,
        viz_id="unchanged-scatter",
        title="Gross and net",
        viz_type="scatter",
        df_id="retail-fixture",
        x="gross",
        y="net",
        columns=["gross", "net"],
        hue=None,
        bins=None,
        agg=None,
        query=None,
        limit=None,
        description="Gross versus net values.",
        viz_instructions="Plot gross versus net with readable labels.",
        style="default",
    )
    correction = "The repeated Python check returned the same result and left the assigned PNG unchanged."

    class RenderProgressModel(ControlledChatModel):
        def _generate(self, messages, **kwargs):
            context = json.loads(
                next(
                    m.content for m in reversed(messages) if m.name == "runtime_context"
                )
            )
            path = Path(context["custom_plot_output_path"])
            stage = len(self._requests)

            def python(code):
                return {
                    "name": "python_repl_tool",
                    "args": {"df_id": spec.df_id, "code": code},
                }

            def render(title):
                return python(
                    "import matplotlib.pyplot as plt\n"
                    "fig, ax = plt.subplots()\n"
                    "ax.scatter(df['gross'], df['net'])\n"
                    f"ax.set_title({title!r})\n"
                    f"fig.savefig({path.as_posix()!r})\nplt.close(fig)\n"
                    f"print({path.as_posix()!r})"
                )

            check = python(f"print({path.as_posix()!r})")
            if stage == 0:
                path.parent.mkdir(parents=True, exist_ok=True)
                call = render(spec.title)
            elif stage in (1, 3):
                if stage == 1:
                    self._initial_png = path.read_bytes()
                call = {
                    "name": "get_visualization",
                    "args": {"visualization_id": spec.viz_id, "include_preview": True},
                }
            elif stage in (2, 4):
                call = (
                    python("print(df['gross'].mean())")
                    if stage == 4 and decision == "new_analysis"
                    else check
                )
            else:
                terminal = decision == "repeat" or decision.startswith("terminal")
                feedback = [m for m in messages if correction in str(m.content)]
                if stage == 5 and decision != "new_analysis":
                    assert (
                        len(feedback) == 1
                    ), "Unchanged Python checks must not reset retrieval progress"
                    assert feedback[0].name == "python_repl_tool"
                    assert feedback[0].tool_call_id == "controlled-call-5"
                    names = {getattr(t, "name", None) for t in self._bindings[-1]}
                    assert (
                        "get_visualization" not in names and "python_repl_tool" in names
                    )
                else:
                    assert not feedback
                if stage == 5 and terminal:
                    call = (
                        {
                            "name": "get_visualization",
                            "args": {
                                "visualization_id": spec.viz_id,
                                "include_preview": True,
                            },
                        }
                        if decision == "terminal_preview"
                        else check
                    )
                elif stage == 5 and decision == "redraw":
                    call = render("Revised figure with labels")
                else:
                    assert stage == (6 if terminal or decision == "redraw" else 5)
                    if terminal:
                        names = {getattr(t, "name", None) for t in self._bindings[-1]}
                        assert names == {"VisualizationResults"}
                        assert self._binding_kwargs[-1]["tool_choice"] == "any"
                        assert any(
                            "Report the actual result or return unfinished"
                            in str(m.content)
                            and path.as_posix() in str(m.content)
                            and spec.viz_id in str(m.content)
                            for m in messages
                            if isinstance(m, ToolMessage)
                        )
                    assert (path.read_bytes() != self._initial_png) == (
                        decision == "redraw"
                    )
                    item = idd_state.DataVisualization(
                        **FLAGS,
                        path=path.as_posix(),
                        visualization_id=spec.viz_id,
                        visualization_type="scatter",
                        visualization_title=spec.title,
                        visualization_description=spec.description,
                        visualization_style=spec.style,
                    )
                    call = {
                        "name": "VisualizationResults",
                        "args": idd_state.VisualizationResults(
                            **FLAGS, visualizations=[item]
                        ).model_dump(),
                    }
                    if decision == "terminal_unfinished":
                        call["args"].update(finished_this_task=False, visualizations=[])
                    elif decision == "terminal_wrong_path":
                        sibling = path.with_name("unowned-by-assignment.png")
                        sibling.write_bytes(self._initial_png)
                        call["args"]["visualizations"][0]["path"] = sibling.as_posix()
                    elif decision == "repeat":
                        call = check
                    elif decision == "terminal_empty":
                        call = {"content": ""}
            self.scripted_responses.append(call)
            return super()._generate(messages, **kwargs)

    model = RenderProgressModel(response_name="VisualizationResults", payload={})
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"]([spec.df_id])
    state = worker_state(tmp_path)
    state.update(
        viz_spec=spec, viz_specs=[spec], artifacts_path=str(runtime.artifacts_dir)
    )
    state["_config"]["configurable"]["runtime"] = runtime
    if decision in ("repeat", "terminal_empty"):
        with pytest.raises(
            ValueError, match="Visualization repeated unchanged retrieval"
        ):
            ns["viz_worker"](state)
        assert "VisualizationResults" not in model._emitted
        assert len(model._requests) == 7
    elif decision == "terminal_unfinished":
        with pytest.raises(ValueError, match="did not complete its required figures"):
            ns["viz_worker"](state)
        assert model._emitted[-1] == "VisualizationResults"
        assert len(model._requests) == 7
    elif decision == "terminal_wrong_path":
        with pytest.raises(ValueError, match="must identify the verified assigned PNG"):
            ns["viz_worker"](state)
        assert model._emitted[-1] == "VisualizationResults"
        assert len(model._requests) == 7
    else:
        output = ns["viz_worker"](state)
        assert output["viz_results"][0]["visualization_id"] == spec.viz_id
        assert model._emitted[-1] == "VisualizationResults"
        if decision in ("terminal", "terminal_preview"):
            assert len(model._requests) == 7
            assert (
                Path(output["viz_results"][0]["path"]).read_bytes()
                == model._initial_png
            )


@pytest.mark.parametrize("correct", [True, False])
def test_viz_worker_rejects_conflicting_planner_png_destination(
    tmp_path, monkeypatch, correct
):
    from tests.unit.test_figure_provenance import apply_join, plot_namespace

    ns = plot_namespace(tmp_path, monkeypatch)
    runtime = ns["RUNTIME"]
    runtime.viz_dir.mkdir(parents=True, exist_ok=True)
    planner_path = runtime.viz_dir / "planner_chosen_box.png"
    recipe = (
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.boxplot([df.loc[df['group'] == key, 'net'] for key in ['A', 'B']])\n"
        "ax.set_ylabel('Net Revenue')\n"
        f"output_path = {planner_path.as_posix()!r}\n"
        "fig.savefig(output_path)\nplt.close(fig)\nprint(output_path)"
    )
    spec = idd_state.VizSpec(
        **FLAGS,
        title="Net Revenue by Group",
        viz_type="box",
        df_id="retail-fixture",
        viz_id="assigned-box",
        viz_instructions=f"Render the revised box plot using this recipe:\n{recipe}",
        columns=["group", "net"],
        x="group",
        y="net",
        hue=None,
        bins=None,
        agg=None,
        query=None,
        description="Revenue by group",
        limit=None,
        style="default",
    )

    class DestinationModel(ControlledChatModel):
        def _generate(self, messages, **kwargs):
            context = json.loads(
                next(
                    m.content for m in reversed(messages) if m.name == "runtime_context"
                )
            )
            owned = Path(context["custom_plot_output_path"])
            stage = len(self._requests)
            if stage in (0, 1):
                if stage == 1:
                    refusal = messages[-1]
                    assert isinstance(refusal, ToolMessage)
                    assert refusal.tool_call_id == "controlled-call-1"
                    assert refusal.status == "error"
                    assert owned.as_posix() in refusal.content
                    assert not planner_path.exists() and not owned.exists()
                code = (
                    recipe.replace(planner_path.as_posix(), owned.as_posix())
                    if stage == 1 and correct
                    else recipe
                )
                call = {
                    "name": "python_repl_tool",
                    "args": {"df_id": spec.df_id, "code": code},
                }
            elif stage == 2:
                assert correct and owned.is_file() and not planner_path.exists()
                call = {
                    "name": "get_visualization",
                    "args": {"path": owned.as_posix(), "include_preview": True},
                }
            else:
                assert stage == 3 and correct
                preview = messages[-1]
                assert isinstance(preview, ToolMessage) and preview.status == "success"
                assert preview.tool_call_id == "controlled-call-3"
                item = idd_state.DataVisualization(
                    **FLAGS,
                    path=owned.as_posix(),
                    visualization_id=spec.viz_id,
                    visualization_type=spec.viz_type,
                    visualization_title=spec.title,
                    visualization_description="Revenue distributions",
                    visualization_style="default",
                )
                call = {
                    "name": "VisualizationResults",
                    "args": idd_state.VisualizationResults(
                        **FLAGS, visualizations=[item]
                    ).model_dump(),
                }
            self.scripted_responses.append(call)
            return super()._generate(messages, **kwargs)

    model = DestinationModel(response_name="VisualizationResults", payload={})
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"]([spec.df_id])
    state = worker_state(tmp_path)
    state.update(
        viz_spec=spec, viz_specs=[spec], individual_viz_task=spec.viz_instructions
    )
    state["_config"]["configurable"]["runtime"] = runtime
    if correct:
        result = ns["viz_worker"](state)
        joined = apply_join({**state, **result}, ns["viz_join"]({**state, **result}))
        (figure,) = joined["visualization_results"].visualizations
        assert figure.visualization_id == spec.viz_id
        assert Path(figure.path).parent == runtime.viz_dir
        assert model._emitted[-1] == "VisualizationResults"
    else:
        with pytest.raises(ValueError, match="repeated.*planner.*PNG destination"):
            ns["viz_worker"](state)
        assert len(model._requests) == 2
        assert "VisualizationResults" not in model._emitted
    assert not planner_path.exists()


@pytest.mark.parametrize("change_render", [True, False])
def test_viz_identical_builtin_renders_do_not_reset_progress(
    tmp_path, monkeypatch, change_render
):
    from tests.unit.test_figure_provenance import plot_namespace

    ns = plot_namespace(tmp_path, monkeypatch)
    runtime = ns["RUNTIME"]
    spec = idd_state.VizSpec(
        **FLAGS,
        viz_id="duplicate-box",
        title="Net Revenue by Group",
        viz_type="box",
        df_id="retail-fixture",
        viz_instructions="Create one box plot of net revenue by group.",
        columns=["group", "net"],
        x="group",
        y="net",
        hue=None,
        bins=None,
        agg=None,
        query=None,
        description="Revenue by group",
        limit=None,
        style="default",
    )

    class RepeatedRenderModel(ControlledChatModel):
        _rendered: list = PrivateAttr(default_factory=list)

        def _generate(self, messages, **kwargs):
            stage = len(self._requests)
            if stage:
                result = messages[-1]
                assert isinstance(result, ToolMessage)
                content = json.loads(str(result.content).partition("\n\n")[0])
                path = Path(content["image_path"])
                assert path.is_file() and path not in self._rendered
                self._rendered.append(path)
            if stage == 3:
                assert len({p.read_bytes() for p in self._rendered}) == 1
                assert "same PNG bytes" in str(messages[-1].content)
            if stage < 4:
                call = {
                    "name": "create_box_plot",
                    "args": {
                        "df_id": spec.df_id,
                        "values": "net",
                        "group": "group",
                        "order": ["B", "A"] if stage == 3 and change_render else None,
                    },
                }
            else:
                assert stage == 4 and change_render
                assert path.read_bytes() != self._rendered[0].read_bytes()
                assert "same PNG bytes" not in str(messages[-1].content)
                item = idd_state.DataVisualization(
                    **FLAGS,
                    path=path.as_posix(),
                    visualization_id=spec.viz_id,
                    visualization_type=spec.viz_type,
                    visualization_title=spec.title,
                    visualization_description="Revenue by group",
                    visualization_style="default",
                )
                call = {
                    "name": "VisualizationResults",
                    "args": idd_state.VisualizationResults(
                        **FLAGS, visualizations=[item]
                    ).model_dump(),
                }
            self.scripted_responses.append(call)
            return super()._generate(messages, **kwargs)

    model = RepeatedRenderModel(response_name="VisualizationResults", payload={})
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"]([spec.df_id])
    state = worker_state(tmp_path)
    state.update(
        viz_spec=spec, viz_specs=[spec], individual_viz_task=spec.viz_instructions
    )
    state["_config"]["configurable"]["runtime"] = runtime
    if change_render:
        result = ns["viz_worker"](state)
        assert result["viz_results"][0]["visualization_id"] == spec.viz_id
        assert model._emitted[-1] == "VisualizationResults"
        assert len(model._requests) == 5
    else:
        with pytest.raises(ValueError, match="Visualization repeated unchanged"):
            ns["viz_worker"](state)
        assert len(model._requests) == 4
        assert "VisualizationResults" not in model._emitted
    assert len(list(runtime.viz_dir.glob("*.png"))) == 4


def test_viz_new_retrieval_information_resets_python_error_streak(tmp_path):
    bad = {"name": "python_repl_tool", "args": {"code": "print(df)"}}
    lookup = {
        "name": "get_visualization",
        "args": {"path": str(tmp_path / "visualizations/owned_chart_0.png")},
    }
    ns, model, state, _ = _viz_retrieval_fixture(
        tmp_path, [bad] * 3 + [lookup] + [bad] * 3
    )
    assert ns["viz_worker"](state)["viz_results"]
    assert len(model._requests) == 8


@pytest.mark.parametrize("upstream_finished", [False, True])
def test_viz_required_custom_features_and_child_status_complete_natively(
    tmp_path, monkeypatch, upstream_finished
):
    from tests.unit.test_figure_provenance import plot_namespace, apply_join
    from matplotlib.figure import Figure

    ns = plot_namespace(tmp_path, monkeypatch)
    spec = idd_state.VizSpec(
        **{**FLAGS, "finished_this_task": upstream_finished},
        viz_id="grouped-regression",
        title="Gross and net by group",
        viz_type="scatter",
        df_id="retail-fixture",
        columns=["gross", "net", "group"],
        x="gross",
        y="net",
        hue="group",
        bins=None,
        agg=None,
        query=None,
        description="Grouped scatter with linear fit",
        limit=None,
        style="matplotlib",
        viz_instructions="Scatter gross against net, color by group, include a legend and an overall linear regression line.",
    )
    path = ns["RUNTIME"].artifacts_dir / "grouped-regression.png"
    observed = []
    save = Figure.savefig

    def inspect_save(figure, *args, **kwargs):
        axis = figure.axes[0]
        legend = axis.get_legend()
        observed.append(
            {
                "lines": [line.get_label() for line in axis.lines],
                "legend": (
                    [text.get_text() for text in legend.get_texts()] if legend else []
                ),
            }
        )
        return save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", inspect_save)
    code = (
        "import numpy as np\nimport matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "for label, group in df.groupby('group'):\n    ax.scatter(group['gross'], group['net'], label=label)\n"
        "fit = np.polyfit(df['gross'], df['net'], 1)\n"
        "x = np.array([df['gross'].min(), df['gross'].max()])\n"
        "ax.plot(x, np.polyval(fit, x), color='black', label='Overall linear fit')\n"
        "ax.set(xlabel='Gross revenue', ylabel='Net revenue', title='Gross and net by group')\n"
        f"ax.legend()\nfig.savefig({str(path)!r})\nplt.close(fig)\nprint({str(path)!r})"
    )

    class FeatureModel(ControlledChatModel):
        def _generate(self, messages, **kwargs):
            context = json.loads(
                next(
                    m.content for m in reversed(messages) if m.name == "runtime_context"
                )
            )
            outputs = [
                m
                for m in messages
                if isinstance(m, ToolMessage)
                and m.name in ("python_repl_tool", "create_scatter_plot")
            ]
            if not outputs:
                custom = (
                    "Use Python for required features unsupported by a built-in plot tool"
                    in context["completion_contract"]
                )
                self.scripted_responses = (
                    [
                        {
                            "name": "python_repl_tool",
                            "args": {"code": code, "df_id": spec.df_id},
                        }
                    ]
                    if custom
                    else [
                        {
                            "name": "create_scatter_plot",
                            "args": {
                                "df_id": spec.df_id,
                                "x": "gross",
                                "y": "net",
                                "hue": "group",
                            },
                        }
                    ]
                )
            else:
                complete = bool(
                    observed
                    and "Overall linear fit" in observed[-1]["lines"]
                    and {"A", "B", "Overall linear fit"}.issubset(
                        observed[-1]["legend"]
                    )
                )
                saved = (
                    str(path)
                    if outputs[-1].name == "python_repl_tool"
                    else json.loads(str(outputs[-1].content))["image_path"]
                )
                assert Path(saved).is_file()
                item = idd_state.DataVisualization(
                    **{**FLAGS, "finished_this_task": complete},
                    path=saved,
                    visualization_id=spec.viz_id,
                    visualization_title=spec.title,
                    visualization_type="scatter",
                    visualization_style="matplotlib",
                    visualization_description="Observed registered gross/net values by group with an overall fit.",
                )
                self.payload = idd_state.VisualizationResults(
                    **FLAGS, visualizations=[item]
                ).model_dump()
            return super()._generate(messages, **kwargs)

    model = FeatureModel(response_name="VisualizationResults", payload={})
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"]([spec.df_id])
    state = worker_state(tmp_path)
    state.update(
        viz_spec=spec, viz_specs=[spec], individual_viz_task=spec.viz_instructions
    )
    original_frame = (
        ns["get_global_df_registry"]().get_dataframe(spec.df_id).copy(deep=True)
    )
    out = ns["viz_worker"](state)
    joined = apply_join({**state, **out}, ns["viz_join"]({**state, **out}))
    item = joined["visualization_results"].visualizations[0]
    assert item.finished_this_task is True and item.visualization_id == spec.viz_id
    assert spec.finished_this_task is upstream_finished
    ns["pd"].testing.assert_frame_equal(
        original_frame, ns["get_global_df_registry"]().get_dataframe(spec.df_id)
    )
    assert model._emitted == ["python_repl_tool", "VisualizationResults"]
    with Image.open(item.path) as image:
        image.verify()


@pytest.mark.parametrize("inconsistency", ["empty", "unfinished-child"])
def test_viz_inconsistent_native_completion_has_one_paired_correction_per_assignment(
    tmp_path, monkeypatch, inconsistency
):
    from tests.unit.test_figure_provenance import apply_join, plot_namespace

    ns = plot_namespace(tmp_path, monkeypatch)
    paths = []

    class CorrectionModel(ControlledChatModel):
        def _generate(self, messages, **kwargs):
            round_index = len(self._requests) % 3
            if round_index == 0:
                self.scripted_responses.append(
                    {
                        "name": "create_scatter_plot",
                        "args": {
                            "df_id": "retail-fixture",
                            "x": "gross",
                            "y": "net",
                            "hue": "group",
                        },
                    }
                )
            else:
                context = json.loads(
                    next(
                        m.content
                        for m in reversed(messages)
                        if m.name == "runtime_context"
                    )
                )
                plot_result = next(
                    m
                    for m in reversed(messages)
                    if isinstance(m, ToolMessage) and m.name == "create_scatter_plot"
                )
                path = json.loads(plot_result.content)["image_path"]
                assert Path(path).is_file()
                record = idd_state.DataVisualization(
                    **{**FLAGS, "finished_this_task": round_index == 2},
                    path=path,
                    visualization_id=context["assigned_spec"]["viz_id"],
                    visualization_type="scatter",
                    visualization_style="whitegrid",
                    visualization_title="Gross versus net",
                    visualization_description="Actual gross and net values by group.",
                )
                if round_index == 2:
                    error = messages[-1]
                    response = messages[-2]
                    assert isinstance(error, ToolMessage) and error.status == "error"
                    assert error.name == "VisualizationResults"
                    assert "VisualizationResults rejected" in error.content
                    assert isinstance(response, AIMessage)
                    assert error.tool_call_id == response.tool_calls[0]["id"]
                    rejected = response.tool_calls[0]["args"]
                    assert rejected["finished_this_task"] is True
                    if inconsistency == "empty":
                        assert rejected["visualizations"] == []
                    else:
                        assert (
                            rejected["visualizations"][0]["finished_this_task"] is False
                        )
                    paths.append(path)
                self.payload = idd_state.VisualizationResults(
                    **FLAGS,
                    visualizations=(
                        []
                        if round_index == 1 and inconsistency == "empty"
                        else [record]
                    ),
                ).model_dump()
            return super()._generate(messages, **kwargs)

    model = CorrectionModel(response_name="VisualizationResults", payload={})
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"](["retail-fixture"])
    state = worker_state(tmp_path)
    state["artifacts_path"] = str(ns["RUNTIME"].artifacts_dir)
    for viz_id in ("gross-net-first", "gross-net-second"):
        spec = (
            analysis_insights()
            .recommended_visualizations[1]
            .model_copy(
                update={
                    "viz_id": viz_id,
                    "title": "Gross versus net",
                    "viz_instructions": "Plot gross against net and color by group.",
                    "columns": ["gross", "net", "group"],
                    "x": "gross",
                    "y": "net",
                    "hue": "group",
                }
            )
        )
        state.update(
            viz_spec=spec, viz_specs=[spec], individual_viz_task=spec.viz_instructions
        )
        update = ns["viz_worker"](state)
        joined = apply_join({**state, **update}, ns["viz_join"]({**state, **update}))
        item = joined["visualization_results"].visualizations[0]
        assert item.visualization_id == viz_id and item.finished_this_task is True
        assert Path(item.path).read_bytes() == Path(paths[-1]).read_bytes()
        with Image.open(item.path) as image:
            image.verify()
        assert state["viz_results"] == []
    assert len(set(paths)) == 2
    assert (
        model._emitted
        == [
            "create_scatter_plot",
            "VisualizationResults",
            "VisualizationResults",
        ]
        * 2
    )


@pytest.mark.parametrize(
    ("parent_finished", "has_child"), [(False, True), (True, True), (True, False)]
)
def test_viz_child_unfinished_is_never_upgraded_even_with_real_png(
    tmp_path, parent_finished, has_child
):
    ns = load_native(tmp_path, middleware=True)
    items = figures(tmp_path)
    items[0].finished_this_task = False
    model = ControlledChatModel(
        response_name="VisualizationResults",
        payload=idd_state.VisualizationResults(
            **{**FLAGS, "finished_this_task": parent_finished},
            visualizations=items[:1] if has_child else [],
        ).model_dump(),
    )
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"](["retail-fixture"])
    state = worker_state(tmp_path)
    with pytest.raises(ValueError, match="did not complete its required figures"):
        ns["viz_worker"](state)
    assert items[0].finished_this_task is False
    assert not state.get("visualization_complete") and state["viz_results"] == []
    assert model._emitted == ["VisualizationResults"] * (2 if parent_finished else 1)
    if has_child:
        assert model.payload["visualizations"][0]["finished_this_task"] is False
    else:
        assert model.payload["visualizations"] == []


def test_viz_statistical_context_preserves_findings_without_other_task_statuses(
    tmp_path,
):
    ns, model, state, _ = _viz_retrieval_fixture(tmp_path, [])
    insights = analysis_insights()
    state["analysis_insights"] = insights
    assert ns["viz_worker"](state)["viz_results"]
    context = json.loads(
        next(m.content for m in model._requests[0] if m.name == "runtime_context")
    )
    expected = insights.model_dump(
        include={
            "summary",
            "correlation_insights",
            "anomaly_insights",
            "recommended_next_steps",
        }
    )
    assert context["analysis_insights"] == expected
    assert (
        "Completion flags belong to the current rendering task"
        in context["completion_contract"]
    )
    assert "Every completed DataVisualization child" in context["completion_contract"]
    assert state["analysis_insights"] is insights


def test_strict_retail_planning_rejects_unrenderable_work_before_dispatch(tmp_path):
    ns = load_analyst(tmp_path)
    ns.update(sample_choice="retail_orders", _cp5_budget_boundary_active=lambda: True)
    registry = ns["analyst_registry"]
    registry.register_dataframe(
        df=ns["pd"].DataFrame(dict(net_revenue=[20], discount_rate=[0.1],
                                   support_tickets=[1], satisfaction_score=[8])),
        df_id="retail_orders",
    )
    state = analyst_state(tmp_path)
    state.update(available_df_ids=["retail_orders"], user_prompt="Analyze retail_orders.")
    context = json.loads(ns["_cp5_analyst_context"](state, "Analyze orders"))
    plan = context["required_visualizations"]
    assert set(plan) == {"histogram", "scatter", "box"}
    assert "aggregate bars" in context["plotting_limits"]
    expected = analysis_insights()
    defaults = dict(x=None, y=None, bins=None, hue=None, agg=None, query=None,
                    limit=None, style=None, description=None)
    expected.recommended_visualizations = [
        idd_state.VizSpec(**FLAGS, df_id="retail_orders", viz_type=kind,
                          viz_id=kind, **{**defaults, **fields})
        for kind, fields in plan.items()
    ]
    model = ControlledChatModel(response_name="AnalysisInsights", payload=expected.model_dump())
    ns["analyst_llm"] = model
    ns["analyst_agent"] = ns["create_analyst_agent"](initial_description(), ["retail_orders"])
    result = ns["analyst_node"](state)
    assert result["viz_specs"] == expected.recommended_visualizations
    actual = next(m for m in model._requests[0] if m.name == "runtime_context")
    assert json.loads(actual.content)["required_visualizations"] == plan
    ns["_cp5_analyst_check_plot_plan"](result["viz_specs"], True)
    for change in (dict(style="seaborn-v0_8-whitegrid"), dict(title="Satisfaction by support tickets")):
        invalid = expected.model_copy(deep=True).recommended_visualizations
        invalid[2] = invalid[2].model_copy(update=change)
        for revision in (False, True):
            with pytest.raises(ValueError, match="unsupported strict retail"):
                ns["_cp5_analyst_check_plot_plan"](invalid, revision)
    bad = expected.model_copy(deep=True)
    bad.recommended_visualizations[0].viz_type = "bar"
    bad.recommended_visualizations[0].agg = "sum"
    bad.recommended_visualizations[0].viz_instructions = "Label totals and order counts."
    ns["_safe_analyst_invoke"] = lambda *a, **kw: {
        "structured_response": bad, "messages": state["messages"]
    }
    with pytest.raises(ValueError, match="strict retail plan"):
        ns["analyst_node"](state)
    for change in (dict(agg="mean"), dict(viz_instructions="Annotate Pearson r.")):
        invalid = expected.model_copy(deep=True).recommended_visualizations
        invalid[1] = invalid[1].model_copy(update=change)
        with pytest.raises(ValueError, match="unsupported strict retail"):
            ns["_cp5_analyst_check_plot_plan"](invalid, False)
    ns["sample_choice"] = "other"
    assert not ns["_cp5_analyst_plot_plan"]()
    ns.update(sample_choice="retail_orders", _cp5_budget_boundary_active=lambda: False)
    assert "plotting_limits" not in json.loads(ns["_cp5_analyst_context"](state, "Analyze"))
    ns["_cp5_analyst_check_plot_plan"](bad.recommended_visualizations, False)


def test_strict_sample_dirty_plan_and_worker(tmp_path, monkeypatch):
    from idd_registry import override_global_registry
    from tests.unit.test_figure_provenance import plot_namespace

    ns = plot_namespace(tmp_path, monkeypatch)
    ns.update(sample_choice="sample_dirty", _cp5_budget_boundary_active=lambda: True)
    execute_definitions(ns, 57, {"_cp5_analyst_plot_plan", "_cp5_analyst_check_plot_plan"})
    plan = ns["_cp5_analyst_plot_plan"]()
    assert set(plan) == {"histogram", "bar", "scatter"}
    defaults = dict(x=None, y=None, bins=None, hue=None, agg=None, query=None,
                    limit=None, description=None)
    specs = [
        idd_state.VizSpec(**FLAGS, df_id="sample_dirty", viz_type=kind,
                          viz_id=kind, **{**defaults, **fields})
        for kind, fields in plan.items()
    ]
    bar = next(s for s in specs if s.viz_type == "bar")
    assert bar.agg == "count" and bar.x == "category"
    for revision in (False, True):
        ns["_cp5_analyst_check_plot_plan"](specs, revision)
        for change in (dict(agg="sum"), dict(df_id="retail_orders"),
                       dict(viz_instructions="Use a histogram for category.")):
            invalid = [s.model_copy(update=change) if s is bar else s for s in specs]
            with pytest.raises(ValueError, match="unsupported strict sample_dirty"):
                ns["_cp5_analyst_check_plot_plan"](invalid, revision)

    registry = ns["get_global_df_registry"]()
    registry.register_dataframe(ns["pd"].DataFrame({"category": ["C", "A", "B", "A"]}),
                                "sample_dirty")

    class CountModel(ControlledChatModel):
        def _generate(self, messages, **kwargs):
            results = [m for m in messages if isinstance(m, ToolMessage)]
            if results and results[-1].name == "create_histogram":
                assert results[-1].status == "error"
                assert "create_count_bar" in results[-1].content
            if results and results[-1].name == "create_count_bar":
                result = results[-1]
                data = json.loads(result.content)
                assert data["counts"] == [2, 1, 1]
                path = Path(data["image_path"])
                assert path.parent == ns["RUNTIME"].viz_dir
                assert result.artifact["idd_owned_builtin_render_sha256"] == hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                figure = idd_state.DataVisualization(
                    **FLAGS, path=str(path), visualization_id=bar.viz_id,
                    visualization_type="bar", visualization_title=bar.title,
                    visualization_description="Category frequencies", visualization_style="default",
                )
                self.payload = idd_state.VisualizationResults(
                    **FLAGS, visualizations=[figure]
                ).model_dump()
            return super()._generate(messages, **kwargs)

    model = CountModel(response_name="VisualizationResults", payload={}, scripted_responses=[
        {"name": "create_histogram", "args": {"df_id": "sample_dirty", "columns": ["category"]}},
        {"name": "create_count_bar", "args": {"df_id": "sample_dirty", "column": "category"}},
    ])
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"](["sample_dirty"])
    state = worker_state(tmp_path)
    state.update(available_df_ids=["sample_dirty"], viz_spec=bar, viz_specs=specs,
                 individual_viz_task=bar.viz_instructions, artifacts_path=str(ns["RUNTIME"].artifacts_dir))
    with override_global_registry(registry):
        update = ns["viz_worker"](state)
    assert model._emitted == ["create_histogram", "create_count_bar", "VisualizationResults"]
    assert len(update["viz_results"]) == 1
    assert idd_state.DataVisualization.model_validate(update["viz_results"][0]).visualization_id == "bar"


def test_count_bar_validation_and_render(tmp_path, monkeypatch):
    from idd_registry import override_global_registry
    from matplotlib.figure import Figure
    from tests.unit.test_figure_provenance import plot_namespace

    ns = plot_namespace(tmp_path, monkeypatch)
    tool = ns["create_count_bar"]
    assert set(tool.args) == {"df_id", "column", "order", "show_counts", "title", "x_label", "y_label"}
    registry = ns["get_global_df_registry"]()
    df = ns["pd"].DataFrame({"group": ["B", "A", "B"], "amount": [7, 2, 1]})
    registry.register_dataframe(df, "items")
    registry.register_dataframe(ns["pd"].DataFrame({"group": ["B", None]}), "missing")
    registry.register_dataframe(ns["pd"].DataFrame({"group": list("abcdefghijklmnopqrstu")}), "many")
    renders = []
    save = Figure.savefig

    def observe(fig, *args, **kwargs):
        ax = fig.axes[0]
        renders.append(([p.get_height() for p in ax.patches],
                        [t.get_text() for t in ax.get_xticklabels()],
                        [t.get_text() for t in ax.texts],
                        ax.get_title(), ax.get_xlabel(), ax.get_ylabel()))
        return save(fig, *args, **kwargs)

    def invoke(**options):
        return tool.invoke({"type": "tool_call", "id": "bar", "name": tool.name,
                            "args": {"df_id": "items", "column": "group", **options}})

    monkeypatch.setattr(Figure, "savefig", observe)
    with override_global_registry(registry):
        for bad in (dict(order=["B"]), dict(order=["B", "B"]), dict(order=["B", "X"]),
                    dict(column="amount"), dict(column="absent"), dict(df_id="unknown"),
                    dict(df_id="missing"), dict(df_id="many"), dict(title="Bad\nlabel")):
            failed = invoke(**bad)
            assert "error" in failed.artifact and "image_path" not in failed.artifact
        assert not renders
        result = invoke(order=["B", "A"], title="Orders", x_label="Type", y_label="Rows")
        assert renders[-1] == ([2, 1], ["B", "A"], ["2", "1"], "Orders", "Type", "Rows")
        other = invoke(show_counts=False)
        assert renders[-1] == ([1, 2], ["A", "B"], [], "Counts by group", "group", "Count")
    assert result.artifact["image_path"] != other.artifact["image_path"]
    for plotted in (result, other):
        path = Path(json.loads(plotted.content)["image_path"])
        assert path.parent == ns["RUNTIME"].viz_dir
        with Image.open(path) as image:
            assert image.format == "PNG"
            image.verify()


def test_strict_retail_plots_match_spec_at_save(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from tests.unit.test_figure_provenance import plot_namespace

    ns = plot_namespace(tmp_path, monkeypatch)
    execute_definitions(ns, 57, {"_cp5_analyst_plot_plan"})
    ns.update(sample_choice="retail_orders", _cp5_budget_boundary_active=lambda: True)
    ns["get_global_df_registry"]().register_dataframe(
        ns["pd"].DataFrame({
            "net_revenue": list(range(180)),
            "discount_rate": [0.01 * (n % 9) for n in range(180)],
            "support_tickets": [n % 4 for n in range(180)],
            "satisfaction_score": [n % 10 for n in range(180)],
        }), "retail_orders",
    )
    plan = ns["_cp5_analyst_plot_plan"]()
    renders = []
    save = Figure.savefig

    def observe(figure, *args, **kwargs):
        axes = figure.axes[0]
        renders.append((axes.get_title(), len(axes.patches)))
        return save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", observe)
    assert ns["_normalize_bins"](16) == 16
    assert ns["_normalize_bins"]("16") == 16
    assert ns["_normalize_bins"]("auto") == "auto"
    with pytest.raises(ValueError, match="positive"):
        ns["_normalize_bins"](0)
    for kind, tool, args in [
        ("histogram", "create_histogram", dict(columns=["net_revenue"], bins=16)),
        ("scatter", "create_scatter_plot", dict(x="discount_rate", y="net_revenue", alpha=0.68)),
        ("box", "create_box_plot", dict(group="support_tickets", values="satisfaction_score", rotate_xticks=0)),
    ]:
        result = ns[tool].invoke({
            "type": "tool_call", "id": kind, "name": tool,
            "args": {"df_id": "retail_orders", **args},
        })
        assert Path(json.loads(result.content)["image_path"]).is_file()
        assert renders[-1][0] == plan[kind]["title"]
        assert plan[kind]["style"] == "default"
        if kind == "histogram":
            assert renders[-1][1] == len(result.artifact["bins"]) == 16
            assert sum(result.artifact["bins"]) == 180


def test_strict_worker_does_not_direct_model_to_use_custom_python(tmp_path):
    ns, model, state, _ = _viz_retrieval_fixture(tmp_path, [])
    ns["_cp5_budget_boundary_active"] = lambda: True
    assert ns["viz_worker"](state)["viz_results"]
    context = json.loads(next(m.content for m in model._requests[0] if m.name == "runtime_context"))
    assert "Strict proof only provides" in context["visualization_task"]
    assert "Never substitute" in context["completion_contract"]
    for field in ("visualization_task", "completion_contract"):
        assert "Python" not in context[field]
        assert "custom_plot_output_path" not in context[field]


def test_viz_custom_destination_is_safe_to_copy_into_windows_python(tmp_path):
    from pathlib import PureWindowsPath

    ns = load_native(tmp_path, middleware=True)
    root = PureWindowsPath(r"C:\Users\tester\temp\trial run\artifacts\run-owned")
    ns["_cp5_current_run_root"] = lambda: root
    variables = {
        "visualization_task": "Create the assigned scatter.",
        "analysis_insights": None,
    }
    state = worker_state(tmp_path)
    context = json.loads(ns["_cp5_visualization_messages"](state, variables)[0].content)
    destination = context["custom_plot_output_path"]
    assert "\\" not in destination
    assert PureWindowsPath(destination).is_relative_to(root / "visualizations")
    assert PureWindowsPath(destination).suffix == ".png"
    # Copying a Windows backslash path into an ordinary Python literal can
    # introduce tabs/newlines or a unicodeescape SyntaxError. The supplied
    # portable spelling must round-trip without changing a single character.
    assert ast.literal_eval("'" + destination + "'") == destination
    assert context["current_run_directory"] == root.as_posix()
    assert "custom_plot_output_path" in context["completion_contract"]
    assert "absolute" in context["completion_contract"]


@pytest.mark.parametrize("mode", ["owned", "working-directory", "unfinished"])
def test_viz_native_custom_save_uses_supplied_owned_destination(
    tmp_path, monkeypatch, mode
):
    from tests.unit.test_figure_provenance import plot_namespace, apply_join

    base = tmp_path / "temp" / "trial run"
    base.mkdir(parents=True)
    ns = plot_namespace(base, monkeypatch)

    class DestinationModel(ControlledChatModel):
        destination: str = ""

        def _generate(self, messages, **kwargs):
            context = json.loads(
                next(
                    m.content for m in reversed(messages) if m.name == "runtime_context"
                )
            )
            outputs = [
                m
                for m in messages
                if isinstance(m, ToolMessage) and m.name == "python_repl_tool"
            ]
            if not outputs:
                self.destination = (
                    "scatter_units_net.png"
                    if mode == "working-directory"
                    else context.get("custom_plot_output_path", "scatter_units_net.png")
                )
                code = (
                    "import matplotlib.pyplot as plt\nfrom pathlib import Path\n"
                    f"destination = {self.destination!r}\n"
                    "Path(destination).parent.mkdir(parents=True, exist_ok=True)\n"
                    "fig, ax = plt.subplots()\nax.scatter(df['gross'], df['net'])\n"
                    "ax.set(xlabel='Gross', ylabel='Net', title='Actual registered data')\n"
                    "fig.savefig(destination)\nplt.close(fig)\nprint(destination)"
                )
                self.scripted_responses = [
                    {
                        "name": "python_repl_tool",
                        "args": {"df_id": "retail-fixture", "code": code},
                    }
                ]
            else:
                actual = Path(self.destination)
                if not actual.is_absolute():
                    actual = base / actual
                assert actual.is_file(), str(outputs[-1].content)
                with Image.open(actual) as image:
                    image.verify()
                item = idd_state.DataVisualization(
                    **{**FLAGS, "finished_this_task": mode != "unfinished"},
                    path=self.destination,
                    visualization_id="scatter_units_net",
                    visualization_title="Actual registered data",
                    visualization_type="scatter",
                    visualization_style="matplotlib",
                    visualization_description="Gross versus net",
                )
                self.payload = idd_state.VisualizationResults(
                    **{**FLAGS, "finished_this_task": mode != "unfinished"},
                    visualizations=[item],
                ).model_dump()
            return super()._generate(messages, **kwargs)

    model = DestinationModel(response_name="VisualizationResults", payload={})
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"](["retail-fixture"])
    state = worker_state(base)
    state["individual_viz_task"] = "Render only this scatter and save the actual PNG."
    state["artifacts_path"] = str(ns["RUNTIME"].artifacts_dir)
    if mode != "owned":
        message = (
            "asset is missing or invalid"
            if mode == "working-directory"
            else "did not complete"
        )
        with pytest.raises(ValueError, match=message):
            ns["viz_worker"](state)
        assert state["viz_results"] == [] and not state.get("visualization_complete")
    else:
        out = ns["viz_worker"](state)
        joined = apply_join({**state, **out}, ns["viz_join"]({**state, **out}))
        item = joined["visualization_results"].visualizations[0]
        assert joined["visualization_complete"] is True
        assert item.visualization_id == "scatter_units_net"
        assert Path(item.path).is_relative_to(ns["RUNTIME"].artifacts_dir)
        assert Path(model.destination).is_file()
    assert model._emitted == ["python_repl_tool", "VisualizationResults"]


def evaluator_state(base):
    state = worker_state(base)
    items = figures(base)
    state.update(
        visualization_results=idd_state.VisualizationResults(
            **FLAGS, visualizations=items
        ),
        viz_results=[v.model_dump() for v in items],
        viz_tasks=[v.visualization_title for v in items],
    )
    return state


@pytest.mark.parametrize("flag", [None, "0"])
def test_evaluator_node_cannot_force_approve_a_strict_native_error(
    tmp_path, monkeypatch, flag
):
    ns = load_native(tmp_path)
    if flag is None:
        monkeypatch.delenv("IDD_ALLOW_RECOVERY", raising=False)
    error = GraphRecursionError("controlled evaluator exhaustion")

    def native(*a, **k):
        raise error

    ns["viz_evaluator_agent"] = SimpleNamespace(invoke=native)
    with pytest.raises(GraphRecursionError) as caught:
        ns["viz_evaluator_node"](evaluator_state(tmp_path))
    assert caught.value is error


@pytest.mark.parametrize("role,schema,llm,tag", WRAPPERS)
@pytest.mark.parametrize("flag", [None, "0", "false"])
@pytest.mark.parametrize("kind", ["recursion", "ordinary", "transient"])
def test_strict_native_error_preserves_exception_without_recovery(
    tmp_path,
    monkeypatch,
    role,
    schema,
    llm,
    tag,
    flag,
    kind,
):
    ns = load_native(tmp_path)
    if flag is None:
        monkeypatch.delenv("IDD_ALLOW_RECOVERY", raising=False)
    else:
        monkeypatch.setenv("IDD_ALLOW_RECOVERY", flag)
    error = (
        GraphRecursionError("native exhaustion")
        if kind == "recursion"
        else RuntimeError(
            "503 overloaded" if kind == "transient" else "native task error"
        )
    )
    attempts, forbidden = [], []

    def native(inputs, config):
        attempts.append(config)
        raise error

    def recovery(*a, **k):
        forbidden.append("final-hop")
        # Return a controlled object so baseline recovery cannot hide the defect.
        return SimpleNamespace(invoke=lambda *a, **k: object())

    def sleep(*a):
        forbidden.append("retry sleep")

    ns[llm] = SimpleNamespace(with_structured_output=recovery)
    monkeypatch.setattr(time, "sleep", sleep)
    monkeypatch.setattr(Path, "rglob", lambda *a, **k: forbidden.append("scan"))
    with pytest.raises(type(error)) as caught:
        ns[f"_safe_{role}_invoke"](
            SimpleNamespace(invoke=native),
            {"messages": [HumanMessage(content="Task")]},
            config={"configurable": {"thread_id": "strict-error-fixture"}},
        )
    assert caught.value is error
    assert len(attempts) == 1
    assert attempts[0]["configurable"]["thread_id"] == "strict-error-fixture"
    assert attempts[0]["recursion_limit"] == 160
    assert forbidden == []


@pytest.mark.parametrize("role,schema,llm,tag", WRAPPERS)
def test_explicit_recovery_retains_finalhop_and_prohibited_marker(
    tmp_path,
    monkeypatch,
    capsys,
    role,
    schema,
    llm,
    tag,
):
    ns = load_native(tmp_path)
    monkeypatch.setenv("IDD_ALLOW_RECOVERY", "1")
    value, called = object(), []

    def native(*a, **k):
        raise GraphRecursionError("controlled legacy failure")

    def recover(model):
        called.append(model)
        return SimpleNamespace(invoke=lambda *a: value)

    ns[llm] = SimpleNamespace(with_structured_output=recover)
    result = ns[f"_safe_{role}_invoke"](
        SimpleNamespace(invoke=native), {"messages": []}
    )
    assert result["structured_response"] is value
    assert called == [getattr(idd_state, schema)]
    output = capsys.readouterr().out
    assert f"W2-BA-finalhop[{tag}] succeeded" in output
    from validate_run import RECOVERY_RE

    assert RECOVERY_RE.search(output)


@pytest.mark.parametrize("role,schema,llm,tag", WRAPPERS)
@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_interrupts_never_recover(tmp_path, role, schema, llm, tag, interrupt):
    ns = load_native(tmp_path)
    error = interrupt("controlled interruption")

    def native(*a, **k):
        raise error

    with pytest.raises(interrupt) as caught:
        ns[f"_safe_{role}_invoke"](SimpleNamespace(invoke=native), {"messages": []})
    assert caught.value is error


@pytest.mark.parametrize("role,schema,llm,tag", WRAPPERS)
def test_native_success_returns_original_result(tmp_path, role, schema, llm, tag):
    ns = load_native(tmp_path)
    value = {"messages": [], "structured_response": object()}
    assert (
        ns[f"_safe_{role}_invoke"](
            SimpleNamespace(invoke=lambda *a, **k: value),
            {"messages": []},
        )
        is value
    )


@pytest.mark.parametrize("role", ["data_cleaner", "visualization"])
def test_runtime_context_survives_wrapper_without_an_extra_system_message(
    tmp_path, role
):
    ns = load_native(tmp_path)
    observed = []

    def native(payload, config):
        observed.extend(payload["messages"])
        return {"messages": []}

    context = "Owned runtime context: df=retail-fixture; task=regional revenue; schema=canonical"
    ns[f"_safe_{role}_invoke"](
        SimpleNamespace(invoke=native),
        {
            "messages": [
                SystemMessage(content=context),
                HumanMessage(content="Finish"),
            ],
        },
    )
    assert any(context in str(m.content) for m in observed)
    assert isinstance(observed[0], HumanMessage)
    assert not any(isinstance(m, SystemMessage) for m in observed)


@pytest.mark.parametrize("role", ["data_cleaner", "visualization"])
def test_real_agent_factory_terminates_with_declared_response_tool(tmp_path, role):
    ns = load_native(tmp_path, middleware=True)
    payload = (
        cleaner_result()
        if role == "data_cleaner"
        else idd_state.VisualizationResults(
            **FLAGS,
            visualizations=figures(tmp_path),
        )
    )
    model = ControlledChatModel(
        response_name=type(payload).__name__, payload=payload.model_dump()
    )
    ns[
        (
            "data_cleaner_llm"
            if role == "data_cleaner"
            else "visualization_orchestrator_llm"
        )
    ] = model
    agent = (
        ns["create_data_cleaner_agent"](initial_description(), ["retail-fixture"])
        if role == "data_cleaner"
        else ns["create_visualization_agent"](["retail-fixture"])
    )
    result = ns[f"_safe_{role}_invoke"](
        agent,
        {
            "messages": [
                SystemMessage(content="Runtime fixture context"),
                HumanMessage(content="Finish"),
            ],
        },
        config={"configurable": {"thread_id": f"native-success-{role}"}},
    )
    assert result["structured_response"] == payload
    assert len(model._requests) == 1
    content = "\n".join(str(m.content) for m in model._requests[0])
    assert "Runtime fixture context" in content
    assert "{visualization_task}" not in content
    assert "{output_format}" not in content


def test_cleaner_node_uses_the_actual_native_response_tool(tmp_path):
    ns = load_native(tmp_path, middleware=True)
    model = ControlledChatModel(
        response_name="CleaningMetadata",
        payload=cleaner_result().model_dump(),
        follow_instructions=True,
    )
    ns["data_cleaner_llm"] = model
    ns["data_cleaner_agent"] = ns["create_data_cleaner_agent"](
        initial_description(), ["retail-fixture"]
    )
    # Observe the real node's native request without executing embedding storage.
    state = worker_state(tmp_path)
    state["cleaning_metadata"] = None
    result = ns["data_cleaner_node"](state)
    assert result["cleaning_metadata"] == cleaner_result()
    assert len(model._requests) == 1
    content = "\n".join(str(m.content) for m in model._requests[0])
    assert "CleaningMetadata" in content
    assert "call the `respond` tool" not in content


_CLEANING_MEMORY = ("memories", "cleaning")
_CLEANING_MEMORY_ID = "00000000-0000-0000-0000-000000000001"


def _cleaner_memory_fixture(tmp_path, *calls):
    ns = load_native(tmp_path, middleware=True)
    model = ControlledChatModel(
        response_name="CleaningMetadata",
        payload=cleaner_result().model_dump(),
        scripted_responses=list(calls),
    )
    ns["data_cleaner_llm"] = model
    ns["data_cleaner_agent"] = ns["create_data_cleaner_agent"](
        initial_description(), ["retail-fixture"]
    )
    state = worker_state(tmp_path)
    state["cleaning_metadata"] = None
    return ns, model, state


def _memory_call(**args):
    return {"name": "manage_memory", "args": args}


def _memory_errors(request):
    return [
        m
        for m in request
        if isinstance(m, ToolMessage)
        and m.name == "manage_memory"
        and m.status == "error"
    ]


@pytest.mark.parametrize(
    ("args", "guidance"),
    [
        ({"action": "update", "content": "Revised"}, "search_memory"),
        ({"action": "delete", "id": None}, "search_memory"),
        ({"action": "create", "id": _CLEANING_MEMORY_ID}, "Omit id for create"),
    ],
)
def test_cleaner_memory_id_rejection_is_paired_and_leaves_store_untouched(
    tmp_path, args, guidance
):
    ns, model, state = _cleaner_memory_fixture(tmp_path, _memory_call(**args))
    store = ns["in_memory_store"]
    store.put(_CLEANING_MEMORY, _CLEANING_MEMORY_ID, {"content": "Original"})

    result = ns["data_cleaner_node"](state)

    assert result["cleaning_metadata"] == cleaner_result()
    assert model._emitted == ["manage_memory", "CleaningMetadata"]
    (error,) = _memory_errors(model._requests[1])
    assert error.tool_call_id == "controlled-call-1"
    assert guidance in error.content
    assert [(m.key, m.value) for m in store.search(_CLEANING_MEMORY)] == [
        (_CLEANING_MEMORY_ID, {"content": "Original"})
    ]
    bound_tool = next(
        tool
        for tool in model._bindings[0]
        if getattr(tool, "name", None) == "manage_memory"
    )
    original = next(
        tool for tool in ns["data_cleaning_tools"] if tool.name == bound_tool.name
    )
    assert "search_memory" in bound_tool.description
    assert "Omit id for create" in bound_tool.description
    assert bound_tool.args_schema is original.args_schema
    assert bound_tool.description != original.description


def test_cleaner_memory_can_correct_id_and_complete(tmp_path):
    ns, model, state = _cleaner_memory_fixture(
        tmp_path,
        _memory_call(action="update", content="Revised"),
        _memory_call(action="update", content="Revised", id=_CLEANING_MEMORY_ID),
    )
    store = ns["in_memory_store"]
    store.put(_CLEANING_MEMORY, _CLEANING_MEMORY_ID, {"content": "Original"})

    result = ns["data_cleaner_node"](state)

    assert result["cleaning_metadata"] == cleaner_result()
    assert model._emitted == ["manage_memory", "manage_memory", "CleaningMetadata"]
    assert len(_memory_errors(model._requests[1])) == 1
    assert store.get(_CLEANING_MEMORY, _CLEANING_MEMORY_ID).value == {
        "content": "Revised"
    }


def test_cleaner_memory_parallel_rejections_count_as_one_round(tmp_path, monkeypatch):
    generate = ControlledChatModel._generate

    def generate_parallel(model, *args, **kwargs):
        result = generate(model, *args, **kwargs)
        if len(model._requests) == 1:
            result.generations[0].message.tool_calls.append(
                {
                    "name": "manage_memory",
                    "args": {"action": "update"},
                    "id": "parallel-call",
                    "type": "tool_call",
                }
            )
        return result

    monkeypatch.setattr(ControlledChatModel, "_generate", generate_parallel)
    ns, model, state = _cleaner_memory_fixture(tmp_path, _memory_call(action="delete"))

    result = ns["data_cleaner_node"](state)

    assert result["cleaning_metadata"] == cleaner_result()
    assert {m.tool_call_id for m in _memory_errors(model._requests[1])} == {
        "controlled-call-1",
        "parallel-call",
    }
    assert not ns["in_memory_store"].search(_CLEANING_MEMORY)


def test_cleaner_memory_repeated_contract_error_stops_assignment(tmp_path):
    ns, model, state = _cleaner_memory_fixture(
        tmp_path, _memory_call(action="delete"), _memory_call(action="update")
    )

    with pytest.raises(ValueError, match="manage_memory.*after.*correction"):
        ns["data_cleaner_node"](state)

    assert model._emitted == ["manage_memory", "manage_memory"]
    assert len(_memory_errors(model._requests[1])) == 1
    assert state["cleaning_metadata"] is None
    assert not ns["in_memory_store"].search(_CLEANING_MEMORY)


def test_cleaner_memory_correction_resets_for_next_assignment_on_same_thread(tmp_path):
    completion = {"name": "CleaningMetadata", "args": cleaner_result().model_dump()}
    ns, model, state = _cleaner_memory_fixture(
        tmp_path,
        _memory_call(action="delete"),
        completion,
        _memory_call(action="delete"),
    )

    first = ns["data_cleaner_node"](state)
    second_state = worker_state(tmp_path)
    second_state.update(cleaning_metadata=None, user_prompt="Clean a second assignment")
    assert state["_config"] == second_state["_config"]
    second = ns["data_cleaner_node"](second_state)

    assert first["cleaning_metadata"] == second["cleaning_metadata"] == cleaner_result()
    assert [m.tool_call_id for m in _memory_errors(model._requests[2])] == [
        "controlled-call-1"
    ]
    assert [m.tool_call_id for m in _memory_errors(model._requests[3])] == [
        "controlled-call-1",
        "controlled-call-3",
    ]


@pytest.mark.parametrize("action", ["create", "update", "delete"])
def test_cleaner_memory_valid_operations_use_real_store(tmp_path, action):
    args = {"content": "Revised"}
    if action != "create":
        args.update(action=action, id=_CLEANING_MEMORY_ID)
    ns, model, state = _cleaner_memory_fixture(tmp_path, _memory_call(**args))
    store = ns["in_memory_store"]
    if action != "create":
        store.put(_CLEANING_MEMORY, _CLEANING_MEMORY_ID, {"content": "Original"})

    result = ns["data_cleaner_node"](state)

    assert result["cleaning_metadata"] == cleaner_result()
    assert model._emitted == ["manage_memory", "CleaningMetadata"]
    assert not _memory_errors(model._requests[1])
    items = store.search(_CLEANING_MEMORY)
    assert [m.value for m in items] == (
        [] if action == "delete" else [{"content": "Revised"}]
    )
    if action == "update":
        assert items[0].key == _CLEANING_MEMORY_ID


def test_cleaner_memory_keeps_native_validation_for_malformed_uuid(tmp_path):
    ns, model, state = _cleaner_memory_fixture(
        tmp_path, _memory_call(action="create", id="malformed")
    )

    result = ns["data_cleaner_node"](state)

    assert result["cleaning_metadata"] == cleaner_result()
    (error,) = _memory_errors(model._requests[1])
    assert error.tool_call_id == "controlled-call-1"
    assert "uuid" in error.content.lower()
    assert not ns["in_memory_store"].search(_CLEANING_MEMORY)


def test_cleaner_memory_propagates_unexpected_store_exception(tmp_path, monkeypatch):
    ns, model, state = _cleaner_memory_fixture(
        tmp_path, _memory_call(content="Revised")
    )
    failure = ValueError("Unexpected store failure")

    def fail_put(*args, **kwargs):
        raise failure

    monkeypatch.setattr(type(ns["in_memory_store"]), "put", fail_put)
    with pytest.raises(ValueError, match="Unexpected store failure") as error:
        ns["data_cleaner_node"](state)

    assert error.value is failure
    assert model._emitted == ["manage_memory"]
    assert state["cleaning_metadata"] is None


class _HistorySummarySpy:
    def __init__(self, response="Older observations", failure=None):
        self.requests = []
        self.response = response
        self.failure = failure

    def bind(self, *, tools, tool_choice, max_tokens):
        assert tools == [] and tool_choice == "none" and max_tokens == 32
        return self

    def invoke(self, messages):
        self.requests.append(messages)
        if self.failure:
            raise self.failure
        return AIMessage(content=self.response)


def _hosted_cleaner_history(tmp_path, summary, *, budget=300, calls=()):
    ns = load_native(tmp_path, middleware=True)
    ns.update(MAX_CONTEXT=160, CONTEXT_HEADROOM=20)
    ns["prehook_quick"] = ns["make_hosted_history_middleware"](
        summary, model_budget_tokens=budget, max_summary_tokens=32
    )
    model = ControlledChatModel(
        response_name="CleaningMetadata",
        payload=cleaner_result().model_dump(),
        scripted_responses=list(calls),
    )
    ns["data_cleaner_llm"] = model
    agent = ns["create_data_cleaner_agent"](initial_description(), ["retail-fixture"])
    return ns, model, agent


def _history_exchange(prefix, *results):
    ids = [f"{prefix}-{i}" for i in range(len(results))]
    return [
        AIMessage(
            id=prefix,
            content="",
            tool_calls=[
                {"name": "search_memory", "args": {"query": "retail"}, "id": call_id}
                for call_id in ids
            ],
        ),
        *[
            ToolMessage(id=call_id, tool_call_id=call_id, content=content)
            for call_id, content in zip(ids, results)
        ],
    ]


def test_hosted_history_under_budget_passes_messages_without_summarizing(tmp_path):
    summary = _HistorySummarySpy()
    _, model, agent = _hosted_cleaner_history(tmp_path, summary)
    messages = [
        HumanMessage(id="user", content="Clean this data"),
        *_history_exchange("parallel", "First result", "Second result"),
    ]
    result = agent.invoke(
        {"messages": messages}, config={"configurable": {"thread_id": "under-budget"}}
    )

    assert result["structured_response"] == cleaner_result()
    system_prompt, *effective = model._requests[0]
    assert isinstance(system_prompt, SystemMessage)
    assert effective == messages
    assert summary.requests == []


def test_hosted_history_default_cleaner_hook_trims_before_model_call(tmp_path):
    ns, model, _ = _cleaner_memory_fixture(tmp_path)
    agent = ns["data_cleaner_agent"]
    messages = [
        AIMessage(id="stale", content="Earlier observation " * 40_000),
        HumanMessage(id="current", content="Clean this data"),
    ]
    assert ns["count_tokens_approximately"](messages) > 180_000
    result = agent.invoke(
        {"messages": messages},
        config={"configurable": {"thread_id": "default-budget"}},
    )

    assert result["structured_response"] == cleaner_result()
    assert all(m.id != "stale" for m in model._requests[0])
    assert any(m.name == "history_summary" for m in model._requests[0])


def test_hosted_history_reduces_requests_and_keeps_checkpointed_parallel_pairs(
    tmp_path,
):
    summary = _HistorySummarySpy()
    ns, model, agent = _hosted_cleaner_history(tmp_path, summary)
    config = {"configurable": {"thread_id": "reused-history"}}
    first = HumanMessage(id="old-user", content="Earlier assignment")
    agent.invoke({"messages": [first]}, config=config)
    messages = [
        *_history_exchange("old-tool", "TOOL PAYLOAD " * 300, "second old result"),
        AIMessage(
            id="old-observations",
            content=[
                {"type": "reasoning", "text": "PRIVATE REASONING BLOCK"},
                {"type": "text", "text": "Earlier observation " * 160},
            ],
        ),
        HumanMessage(
            id="current-context", name="runtime_context", content="Clean context"
        ),
        HumanMessage(id="current-user", content="Current user request"),
        AIMessage(
            id="current-supervisor", name="supervisor", content="Current assignment"
        ),
        *_history_exchange("latest-tool", "Latest first", "Latest second"),
    ]
    result = agent.invoke({"messages": messages}, config=config)

    assert result["structured_response"] == cleaner_result()
    _, *effective = model._requests[1]
    assert ns["count_tokens_approximately"](effective) <= 300
    assert effective[0].name == "history_summary"
    assert effective[1].id == messages[4].id
    assert str(effective[1].content).startswith(
        "Clean context\n\nObserved cleaner progress:\n"
    )
    assert messages[4].content == "Clean context"
    assert effective[2:] == messages[5:]
    assert len(summary.requests) == 1
    prompt = summary.requests[0]
    assert ns["count_tokens_approximately"](prompt) <= 160 - 20 - 32
    assert "Earlier observation" in prompt[-1].content
    assert "TOOL PAYLOAD" not in prompt[-1].content
    assert "PRIVATE REASONING BLOCK" not in prompt[-1].content
    checkpoint = agent.get_state(config).values
    assert first in checkpoint["messages"]
    assert all(message in checkpoint["messages"] for message in messages)
    assert all(m.name != "history_summary" for m in checkpoint["messages"])
    assert "llm_input_messages" not in checkpoint


@pytest.mark.parametrize(
    ("messages", "error"),
    [
        (
            _history_exchange("latest", "protected result " * 200),
            "protected tool exchange",
        ),
        (
            _history_exchange("missing", "first result " * 200, "missing result")[:-1],
            "incomplete tool exchange",
        ),
        ([ToolMessage(tool_call_id="orphan", content="orphan " * 200)], "orphaned"),
    ],
)
def test_hosted_history_rejects_unsafe_pressured_requests(tmp_path, messages, error):
    summary = _HistorySummarySpy()
    _, model, agent = _hosted_cleaner_history(tmp_path, summary)
    with pytest.raises(ValueError, match=error):
        agent.invoke(
            {"messages": messages}, config={"configurable": {"thread_id": "unsafe"}}
        )

    assert summary.requests == []
    assert model._requests == []


def test_hosted_history_omits_an_oversized_summary(tmp_path):
    summary = _HistorySummarySpy(response="Oversized summary " * 200)
    _, model, agent = _hosted_cleaner_history(tmp_path, summary)
    latest = HumanMessage(content="Current assignment")
    result = agent.invoke(
        {"messages": [AIMessage(content="Earlier observation " * 200), latest]},
        config={"configurable": {"thread_id": "oversized-summary"}},
    )

    assert result["structured_response"] == cleaner_result()
    assert len(summary.requests) == 1
    assert model._requests[0][1:] == [latest]


def test_hosted_history_propagates_summary_failure_before_model_call(tmp_path):
    failure = RuntimeError("Scripted summary failure")
    summary = _HistorySummarySpy(failure=failure)
    _, model, agent = _hosted_cleaner_history(tmp_path, summary)
    with pytest.raises(RuntimeError, match="Scripted summary failure") as caught:
        agent.invoke(
            {
                "messages": [
                    AIMessage(content="Earlier observation " * 200),
                    HumanMessage(content="Clean"),
                ]
            },
            config={"configurable": {"thread_id": "summary-error"}},
        )

    assert caught.value is failure
    assert model._requests == []


def test_hosted_history_keeps_the_cleaner_id_correction_under_pressure(tmp_path):
    summary = _HistorySummarySpy()
    _, model, agent = _hosted_cleaner_history(
        tmp_path,
        summary,
        calls=(
            _memory_call(action="update", content="Revised"),
            _memory_call(action="update", content="Revised", id=_CLEANING_MEMORY_ID),
        ),
    )
    result = agent.invoke(
        {
            "messages": [
                AIMessage(id="stale", content="Earlier observation " * 200),
                HumanMessage(
                    name="runtime_context", content="Clean with current memory"
                ),
            ]
        },
        config={"configurable": {"thread_id": "correction-with-trim"}},
    )

    assert result["structured_response"] == cleaner_result()
    assert model._emitted == ["manage_memory", "manage_memory", "CleaningMetadata"]
    assert [m.tool_call_id for m in _memory_errors(model._requests[1])] == [
        "controlled-call-1"
    ]
    assert all(not any(m.id == "stale" for m in request) for request in model._requests)


@pytest.mark.parametrize("role", ["data_cleaner", "visualization"])
def test_real_agent_nonterminating_tool_fails_strictly(tmp_path, role):
    ns = load_native(tmp_path, middleware=True)
    model = ControlledChatModel(response_name="respond", payload={})
    ns[
        (
            "data_cleaner_llm"
            if role == "data_cleaner"
            else "visualization_orchestrator_llm"
        )
    ] = model
    agent = (
        ns["create_data_cleaner_agent"](initial_description(), [])
        if role == "data_cleaner"
        else ns["create_visualization_agent"]([])
    )
    with pytest.raises(GraphRecursionError):
        ns[f"_safe_{role}_invoke"](
            agent,
            {"messages": [HumanMessage(content="Finish")]},
            config={"configurable": {"thread_id": f"native-loop-{role}"}},
        )
    assert 1 < len(model._requests) < 160


@pytest.mark.parametrize("shape", ["model", "dict", "single"])
def test_native_worker_publishes_figure_deltas_without_replaying_history(
    tmp_path, shape
):
    ns = load_native(tmp_path, middleware=True)
    items = figures(tmp_path)
    envelope = idd_state.VisualizationResults(**FLAGS, visualizations=items[1:])
    state = worker_state(tmp_path)
    state["viz_results"] = [items[0].model_dump()]
    state["viz_paths"] = [items[0].path]
    if shape == "model":
        model = ControlledChatModel(
            response_name="VisualizationResults", payload=envelope.model_dump()
        )
        ns["visualization_orchestrator_llm"] = model
        ns["visualization_agent"] = ns["create_visualization_agent"](["retail-fixture"])
    else:
        payload = envelope.model_dump() if shape == "dict" else items[1]
        ns["visualization_agent"] = SimpleNamespace(
            invoke=lambda *a, **k: {
                "messages": [AIMessage(content="Native fixture complete")],
                "structured_response": payload,
            }
        )
    update = ns["viz_worker"](state)
    expected = items[1:] if shape != "single" else [items[1]]
    assert [
        idd_state.DataVisualization.model_validate(v) for v in update["viz_results"]
    ] == expected
    assert update["viz_paths"] == [v.path for v in expected]
    assert "structured_response" not in update
    assert state["viz_results"] == [items[0].model_dump()]
    assert all(v.visualization_id != items[0].visualization_id for v in expected)


@pytest.mark.parametrize("damage", ["empty", "malformed", "unfinished", "missing"])
def test_native_worker_rejects_invalid_required_completion(tmp_path, damage):
    ns = load_native(tmp_path)
    result = idd_state.VisualizationResults(
        **FLAGS, visualizations=figures(tmp_path)
    ).model_dump()
    if damage == "empty":
        result["visualizations"] = []
    elif damage == "malformed":
        del result["visualizations"][0]["visualization_title"]
    elif damage == "unfinished":
        result["finished_this_task"] = False
    else:
        result = None
    ns["visualization_agent"] = SimpleNamespace(
        invoke=lambda *a, **k: {
            "messages": [AIMessage(content="Incomplete fixture")],
            "structured_response": result,
        }
    )
    with pytest.raises((ValueError, ValidationError)):
        ns["viz_worker"](worker_state(tmp_path))


def _repl_scope_fixture(base):
    import pandas as pd

    ns = load_native(base, middleware=True)
    registry = DataFrameRegistry(data_dir=base / "scope-registry")
    registry.register_dataframe(pd.DataFrame({"value": [10.0, 20.0]}), "scope_a")
    registry.register_dataframe(pd.DataFrame({"value": [100.0, 200.0]}), "scope_b")
    ns.update(get_global_df_registry=lambda: registry, global_df_registry=registry)
    ns["ambient_frame"] = pd.DataFrame({"unrelated": [999.0]})
    return ns, registry


def _invoke_scope(ns, code, df_id="scope_a", call_id="scope-call"):
    return ns["python_repl_tool"].invoke(
        {
            "type": "tool_call",
            "id": call_id,
            "name": "python_repl_tool",
            "args": {"code": code, "df_id": df_id},
        }
    )


@pytest.mark.parametrize(
    "code,expected",
    [
        ("base = 5\ndef compute():\n    return base + 1\nprint(compute())", "6"),
        (
            "frame = df.copy()\nprint(frame['value'].apply(lambda value: value + frame['value'].iloc[0]).tolist())",
            "[20.0, 30.0]",
        ),
        ("offset = 3\nprint(sum(value + offset for value in [1, 2]))", "9"),
    ],
)
def test_repl_same_call_nested_scopes_resolve_assignments(tmp_path, code, expected):
    ns, _ = _repl_scope_fixture(tmp_path)
    result = _invoke_scope(ns, code)
    assert str(result.content).splitlines()[0] == expected
    assert "NameError" not in str(result.content)


def test_repl_fresh_calls_do_not_retain_variables(tmp_path):
    ns, _ = _repl_scope_fixture(tmp_path)
    assert "41" in str(
        _invoke_scope(ns, "call_private = 41\nprint(call_private)").content
    )
    result = _invoke_scope(ns, "print(call_private)")
    assert "NameError" in str(result.content)


def test_repl_registers_only_authored_dataframe_bindings(tmp_path):
    ns, registry = _repl_scope_fixture(tmp_path)
    result = _invoke_scope(
        ns, "frame = df[['value']].copy()\nprint(frame['value'].sum())"
    )
    assert result.artifact["newly_registered_dfs"] == ["frame"]
    assert registry.get_dataframe("frame")["value"].tolist() == [10.0, 20.0]
    assert registry.get_dataframe("ambient_frame") is None


def test_repl_dataframe_rebinding_persists_under_input_id(tmp_path):
    ns, registry = _repl_scope_fixture(tmp_path)
    result = _invoke_scope(
        ns, "df = df.assign(value=df['value'] + 7)\nprint(df['value'].sum())"
    )
    assert "44.0" in str(result.content)
    assert registry.get_dataframe("scope_a")["value"].tolist() == [17.0, 27.0]
    assert not result.artifact.get("newly_registered_dfs")


def test_repl_real_code_errors_remain_errors(tmp_path):
    ns, registry = _repl_scope_fixture(tmp_path)
    result = _invoke_scope(ns, "raise RuntimeError('controlled-repl-failure')")
    assert "RuntimeError" in str(result.content) and "controlled-repl-failure" in str(
        result.content
    )
    assert registry.get_dataframe("scope_a")["value"].tolist() == [10.0, 20.0]


def test_repl_sandbox_still_rejects_outside_writes(tmp_path):
    ns, _ = _repl_scope_fixture(tmp_path)
    outside = tmp_path.parent / (tmp_path.name + "-outside.txt")
    result = _invoke_scope(
        ns, f"open({str(outside.as_posix())!r}, 'w').write('forbidden')"
    )
    assert not outside.exists()
    assert "Error" in str(result.content) or "outside" in str(result.content).lower()


def test_repl_parallel_calls_cannot_cross_dataframe_or_stdout(tmp_path, monkeypatch):
    ns, registry = _repl_scope_fixture(tmp_path)
    original_stdout = sys.stdout
    first_inside, release_first, second_started, second_inside = (
        Event(),
        Event(),
        Event(),
        Event(),
    )
    cls = ns["PythonAstREPLTool"]
    original = cls.invoke

    def intercept(self, value, *args, **kwargs):
        if "FIRST_SCOPE" in value["query"]:
            first_inside.set()
            assert release_first.wait(8)
        else:
            second_inside.set()
        return original(self, value, *args, **kwargs)

    monkeypatch.setattr(cls, "invoke", intercept)

    def second_call():
        second_started.set()
        return _invoke_scope(
            ns, "print('SECOND_SCOPE', float(df['value'].iloc[0]))", "scope_b", "second"
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(
            _invoke_scope,
            ns,
            "print('FIRST_SCOPE', float(df['value'].iloc[0]))",
            "scope_a",
            "first",
        )
        assert first_inside.wait(8)
        second = executor.submit(second_call)
        try:
            assert second_started.wait(8)
            overlapped = second_inside.wait(0.5)
        finally:
            release_first.set()
        first_result = first.result(timeout=8)
        second_result = second.result(timeout=8)
    assert not overlapped, "REPL namespace and stdout capture must execute atomically"
    assert sys.stdout is original_stdout
    assert "FIRST_SCOPE 10.0" in str(first_result.content)
    assert "SECOND_SCOPE" not in str(first_result.content)
    assert "SECOND_SCOPE 100.0" in str(second_result.content)
    assert registry.get_dataframe("scope_a")["value"].tolist() == [10.0, 20.0]
    assert registry.get_dataframe("scope_b")["value"].tolist() == [100.0, 200.0]


def _grounded_cleaner_fixture(base, *calls, payload=None):
    import pandas as pd

    ns, model, state = _cleaner_memory_fixture(base, *calls)
    registry = DataFrameRegistry(data_dir=base / "cleaner-registry")
    registry.register_dataframe(
        pd.DataFrame(
            {"value": [10.0, 20.0, 20.0, None], "group": ["a", "b", "b", "c"]}
        ),
        "retail-fixture",
    )
    state.update(
        user_prompt="ORIGINAL_REQUEST: preserve useful observations and explain caveats",
        next_agent_prompt="CURRENT_ASSIGNMENT: handle missing values and exact duplicates",
    )
    if payload is not None:
        model.payload = payload.model_dump()
    return ns, model, state, registry


def _cleaner_context(request):
    return "\n".join(str(m.content) for m in request if isinstance(m, HumanMessage))


def test_cleaner_current_assignment_and_observed_quality_reach_model(tmp_path):
    ns, model, state, registry = _grounded_cleaner_fixture(tmp_path)
    with override_global_registry(registry):
        ns["data_cleaner_node"](state)
    context = _cleaner_context(model._requests[0])
    assert "ORIGINAL_REQUEST" in context and "CURRENT_ASSIGNMENT" in context
    assert '"duplicate_rows": 1' in context and '"value": 1' in context
    assert "never claim an action" in context.lower()
    assert "once as CSV using export_dataframe" in context
    assert "clip outliers" not in context.lower()
    assert "best-effort values" not in context


@pytest.mark.parametrize("force_unfinished", [False, True])
def test_cleaner_numeric_validation_and_export_complete_only_natively(
    tmp_path, force_unfinished
):
    import pandas as pd

    ns = load_native(tmp_path, middleware=True)
    registry = DataFrameRegistry(data_dir=tmp_path / "numeric-cleaner-registry")
    expected = pd.DataFrame({"quantity": [1, 2, 3], "price": [10.5, 20.0, 30.5]})
    registry.register_dataframe(expected.copy(), "retail-fixture")

    class NumericCleanerModel(ControlledChatModel):
        def _generate(self, messages, **kwargs):
            conversions = [
                m
                for m in messages
                if isinstance(m, ToolMessage) and m.name == "convert_data_types"
            ]
            if conversions:
                visible = json.loads(
                    str(conversions[-1].content).split("result: ", 1)[1]
                )
                assert visible == conversions[-1].artifact
                records = visible["results"]
                complete = all(record["status"] == "ok" for record in records)
                frame = registry.get_dataframe("retail-fixture")
                self.payload = idd_state.CleaningMetadata(
                    **{
                        **FLAGS,
                        "finished_this_task": complete and not force_unfinished,
                    },
                    steps_taken=[
                        "Attempted numeric validation; inspected tool results and exported current frame."
                    ],
                    data_description_after_cleaning=json.dumps(
                        {
                            "rows": len(frame),
                            "dtypes": frame.dtypes.astype(str).to_dict(),
                            "conversion_results": records,
                        }
                    ),
                ).model_dump()
            return super()._generate(messages, **kwargs)

    model = NumericCleanerModel(
        response_name="CleaningMetadata",
        payload={},
        scripted_responses=[
            {
                "name": "convert_data_types",
                "args": {
                    "df_id": "retail-fixture",
                    "column_types": {"quantity": "int", "price": "float"},
                },
            },
            {
                "name": "export_dataframe",
                "args": {
                    "df_id": "retail-fixture",
                    "file_name": "numeric-cleaned",
                    "file_format": "csv",
                },
            },
        ],
    )
    ns["data_cleaner_llm"] = model
    ns["data_cleaner_agent"] = ns["create_data_cleaner_agent"](
        initial_description(), ["retail-fixture"]
    )
    state = worker_state(tmp_path)
    state["cleaning_metadata"] = None
    with override_global_registry(registry):
        if force_unfinished:
            with pytest.raises(ValueError, match="Cleaner returned unfinished"):
                ns["data_cleaner_node"](state)
            assert state["cleaning_metadata"] is None and not state.get(
                "data_cleaning_complete"
            )
        else:
            result = ns["data_cleaner_node"](state)
            assert result["data_cleaning_complete"] is True
            assert isinstance(result["cleaning_metadata"], idd_state.CleaningMetadata)
            assert result["cleaning_metadata"].finished_this_task is True
    pd.testing.assert_frame_equal(registry.get_dataframe("retail-fixture"), expected)
    (export,) = tmp_path.rglob("numeric-cleaned.csv")
    pd.testing.assert_frame_equal(pd.read_csv(export), expected)
    assert model._emitted == [
        "convert_data_types",
        "export_dataframe",
        "CleaningMetadata",
    ]
    assert model.payload["finished_this_task"] is (not force_unfinished)


def test_cleaner_progress_reflects_real_mutation_and_export_is_not_cleaning(tmp_path):
    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path,
        {
            "name": "fill_missing_median",
            "args": {"df_id": "retail-fixture", "column_name": "value"},
        },
        {"name": "detect_and_remove_duplicates", "args": {"df_id": "retail-fixture"}},
    )
    with override_global_registry(registry):
        result = ns["data_cleaner_node"](state)
    assert result["data_cleaning_complete"] is True
    context = _cleaner_context(model._requests[-1])
    assert '"duplicate_rows": 0' in context and '"value": 0' in context
    assert (
        "fill_missing_median" in context and "detect_and_remove_duplicates" in context
    )
    assert "Exporting a CSV does not clean" in context
    assert len(registry.get_dataframe("retail-fixture")) == 3
    assert all(not m.name == "cleaner_progress" for m in result["messages"])
    assert all(
        "Observed cleaner progress:" not in str(m.content)
        for m in result["messages"]
        if isinstance(m, HumanMessage)
    )


def _cleaner_csv_call(base, df_id="retail-fixture", **options):
    return {
        "name": "export_dataframe",
        "args": {
            "df_id": df_id,
            "file_name": str(base / "cleaned"),
            "file_format": "csv",
            **options,
        },
    }


def _cleaner_csv_progress(model, request_index=-1):
    context = next(
        m
        for m in reversed(model._requests[request_index])
        if isinstance(m, HumanMessage) and m.name == "runtime_context"
    )
    return json.loads(
        str(context.content).split("\n\nObserved cleaner progress:\n", 1)[1]
    )


@pytest.mark.parametrize("recovery", ["0", "1"])
def test_cleaner_csv_stale_snapshot_cannot_publish_native_completion(
    tmp_path, monkeypatch, recovery
):
    import pandas as pd

    monkeypatch.setenv("IDD_ALLOW_RECOVERY", recovery)
    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path,
        _cleaner_csv_call(tmp_path),
        {
            "name": "fill_missing_median",
            "args": {"df_id": "retail-fixture", "column_name": "value"},
        },
    )
    with override_global_registry(registry), pytest.raises(
        ValueError, match="outdated CSV snapshot"
    ):
        ns["data_cleaner_node"](state)
    assert pd.read_csv(tmp_path / "cleaned.csv")["value"].isna().sum() == 1
    assert registry.get_dataframe("retail-fixture")["value"].isna().sum() == 0
    assert state["cleaning_metadata"] is None
    assert not state.get("data_cleaning_complete")
    assert model._emitted == [
        "export_dataframe",
        "fill_missing_median",
        "CleaningMetadata",
    ]


def test_cleaner_csv_reexport_restores_native_completion(tmp_path):
    import pandas as pd

    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path,
        _cleaner_csv_call(tmp_path),
        {
            "name": "fill_missing_median",
            "args": {"df_id": "retail-fixture", "column_name": "value"},
        },
        {"name": "detect_and_remove_duplicates", "args": {"df_id": "retail-fixture"}},
        _cleaner_csv_call(tmp_path, overwrite=True),
    )
    with override_global_registry(registry):
        result = ns["data_cleaner_node"](state)
    before_export = _cleaner_csv_progress(model, 3)
    assert before_export["csv_export_snapshots"] == {
        "retail-fixture": {"current": False}
    }
    assert "Re-export" in before_export["csv_export_instruction"]
    assert _cleaner_csv_progress(model)["csv_export_snapshots"] == {
        "retail-fixture": {"current": True}
    }
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "cleaned.csv"),
        registry.get_dataframe("retail-fixture").reset_index(drop=True),
    )
    assert result["cleaning_metadata"] == cleaner_result()
    assert result["data_cleaning_complete"] is True
    assert model._emitted == [
        "export_dataframe",
        "fill_missing_median",
        "detect_and_remove_duplicates",
        "export_dataframe",
        "CleaningMetadata",
    ]


def test_cleaner_csv_real_receipt_preserves_tool_pair_and_checkpoint(tmp_path):
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path,
        {
            "name": "fill_missing_median",
            "args": {"df_id": "retail-fixture", "column_name": "value"},
        },
        {"name": "detect_and_remove_duplicates", "args": {"df_id": "retail-fixture"}},
        _cleaner_csv_call(tmp_path),
    )
    with override_global_registry(registry):
        result = ns["data_cleaner_node"](state)
    message = next(
        m
        for m in model._requests[-1]
        if isinstance(m, ToolMessage) and m.name == "export_dataframe"
    )
    assert message.content == (
        "Exported to cleaned.csv (csv). Exported snapshot dimensions: rows=3, data columns=2."
    )
    assert message.tool_call_id == "controlled-call-3"
    assert message.artifact["action"] == "export"
    assert message.artifact["rows"] == 3 and message.artifact["cols"] == 2
    assert Path(message.artifact["path"]) == tmp_path / "cleaned.csv"
    assert message.artifact["params_used"]["csv"]["sep"] == ","
    receipt = message.artifact["idd_cleaner_csv_snapshot_v1"]
    assert receipt["df_id"] == "retail-fixture"
    assert re.fullmatch("[0-9a-f]{64}", receipt["sha256"])
    checkpoint = ns["data_cleaner_agent"].get_state(state["_config"])
    stored = next(
        m
        for m in checkpoint.values["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == message.tool_call_id
    )
    serde = JsonPlusSerializer()
    restored = serde.loads_typed(serde.dumps_typed(stored))
    assert restored == message
    assert result["data_cleaning_complete"] is True


def test_cleaner_csv_export_dimensions_follow_written_snapshot(tmp_path):
    import pandas as pd

    ns = load_native(tmp_path, middleware=True)
    registry = DataFrameRegistry(data_dir=tmp_path / "snapshot-dimensions-registry")
    unique = pd.DataFrame(
        {"order_id": [f"ORD-{n}" for n in range(1000, 1180)], "units": range(180)}
    )
    registry.register_dataframe(
        pd.concat([unique, unique.head(4)], ignore_index=True), "retail-fixture"
    )

    class SnapshotFollowingCleaner(ControlledChatModel):
        def _generate(self, messages, **kwargs):
            if len(self._requests) == 2:
                exported = next(
                    m
                    for m in reversed(messages)
                    if isinstance(m, ToolMessage) and m.name == "export_dataframe"
                )
                # The model sees the tool content, not the export artifact fields.
                dims = re.search(
                    r"Exported snapshot dimensions: rows=(\d+), data columns=(\d+)\.",
                    exported.content,
                )
                assert (
                    dims
                ), "Successful native CSV result omitted its written dimensions"
                self.payload = (
                    cleaner_result()
                    .model_copy(
                        update={
                            "data_description_after_cleaning": f"Exported snapshot has {dims[1]} rows; data columns: {dims[2]}.",
                            "steps_taken": [
                                "Removed four exact duplicates and exported the selected ID column."
                            ],
                        }
                    )
                    .model_dump()
                )
            return super()._generate(messages, **kwargs)

    model = SnapshotFollowingCleaner(
        response_name="CleaningMetadata",
        payload={},
        scripted_responses=[
            {
                "name": "detect_and_remove_duplicates",
                "args": {"df_id": "retail-fixture"},
            },
            _cleaner_csv_call(tmp_path, columns=["order_id"]),
        ],
    )
    ns["data_cleaner_llm"] = model
    ns["data_cleaner_agent"] = ns["create_data_cleaner_agent"](
        initial_description(), ["retail-fixture"]
    )
    state = worker_state(tmp_path)
    state["cleaning_metadata"] = None
    with override_global_registry(registry):
        result = ns["data_cleaner_node"](state)

    assert result["data_cleaning_complete"] is True
    assert (
        result["cleaning_metadata"].data_description_after_cleaning
        == "Exported snapshot has 180 rows; data columns: 1."
    )
    assert model._emitted == [
        "detect_and_remove_duplicates",
        "export_dataframe",
        "CleaningMetadata",
    ]
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "cleaned.csv"), unique[["order_id"]]
    )
    assert registry.get_dataframe("retail-fixture").shape == (180, 2)
    assert _cleaner_csv_progress(model)["csv_export_snapshots"] == {
        "retail-fixture": {"current": True}
    }


@pytest.mark.parametrize("operation", ["read", "noop", "failed_mutation"])
def test_cleaner_csv_unchanged_snapshot_remains_current(tmp_path, operation):
    import pandas as pd

    last = {
        "read": {"name": "get_dataframe_schema", "args": {"df_id": "retail-fixture"}},
        "noop": {
            "name": "fill_missing_median",
            "args": {"df_id": "retail-fixture", "column_name": "value"},
        },
        "failed_mutation": {
            "name": "fill_missing_median",
            "args": {"df_id": "retail-fixture", "column_name": "absent"},
        },
    }[operation]
    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path,
        {
            "name": "fill_missing_median",
            "args": {"df_id": "retail-fixture", "column_name": "value"},
        },
        {"name": "detect_and_remove_duplicates", "args": {"df_id": "retail-fixture"}},
        _cleaner_csv_call(tmp_path),
        last,
    )
    with override_global_registry(registry):
        result = ns["data_cleaner_node"](state)
    assert _cleaner_csv_progress(model)["csv_export_snapshots"] == {
        "retail-fixture": {"current": True}
    }
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "cleaned.csv"),
        registry.get_dataframe("retail-fixture").reset_index(drop=True),
    )
    assert result["cleaning_metadata"] == cleaner_result()


def test_cleaner_csv_failed_export_does_not_refresh_snapshot(tmp_path):
    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path,
        _cleaner_csv_call(tmp_path),
        {
            "name": "fill_missing_median",
            "args": {"df_id": "retail-fixture", "column_name": "value"},
        },
        _cleaner_csv_call(tmp_path, columns=["absent"], overwrite=True),
    )
    with override_global_registry(registry), pytest.raises(
        ValueError, match="outdated CSV snapshot"
    ):
        ns["data_cleaner_node"](state)
    messages = [
        m
        for m in model._requests[-1]
        if isinstance(m, ToolMessage) and m.name == "export_dataframe"
    ]
    assert "idd_cleaner_csv_snapshot_v1" in messages[0].artifact
    assert "error" in messages[1].artifact
    assert "idd_cleaner_csv_snapshot_v1" not in messages[1].artifact
    assert state["cleaning_metadata"] is None


def test_cleaner_csv_other_dataframe_cannot_refresh_stale_snapshot(tmp_path):
    import pandas as pd

    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path,
        _cleaner_csv_call(tmp_path),
        _cleaner_csv_call(tmp_path, "other-fixture", file_name="other-cleaned"),
        {
            "name": "fill_missing_median",
            "args": {"df_id": "retail-fixture", "column_name": "value"},
        },
        _cleaner_csv_call(
            tmp_path, "other-fixture", file_name="other-cleaned", overwrite=True
        ),
    )
    registry.register_dataframe(pd.DataFrame({"value": [1.0, 2.0]}), "other-fixture")
    state["available_df_ids"] = ["retail-fixture", "other-fixture"]
    with override_global_registry(registry), pytest.raises(
        ValueError, match="outdated CSV snapshot for retail-fixture"
    ):
        ns["data_cleaner_node"](state)
    assert _cleaner_csv_progress(model)["csv_export_snapshots"] == {
        "retail-fixture": {"current": False},
        "other-fixture": {"current": True},
    }


def test_cleaner_csv_new_assignment_keeps_history_without_stale_receipt_leak(tmp_path):
    import pandas as pd

    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path,
        _cleaner_csv_call(tmp_path),
        {
            "name": "fill_missing_median",
            "args": {"df_id": "retail-fixture", "column_name": "value"},
        },
    )
    with override_global_registry(registry), pytest.raises(
        ValueError, match="outdated CSV snapshot"
    ):
        ns["data_cleaner_node"](state)
    old = next(
        m
        for m in model._requests[-1]
        if isinstance(m, ToolMessage) and m.name == "export_dataframe"
    )
    old_artifact = dict(old.artifact)
    expected = pd.DataFrame({"value": [2.0, 4.0]})
    registry.register_dataframe(expected, "new-fixture")
    model.scripted_responses.append(
        _cleaner_csv_call(tmp_path, "new-fixture", file_name="new-cleaned")
    )
    state["available_df_ids"] = ["new-fixture"]
    state["next_agent_prompt"] = "NEW_ASSIGNMENT: validate and export new-fixture."
    with override_global_registry(registry):
        result = ns["data_cleaner_node"](state)
    assert _cleaner_csv_progress(model)["csv_export_snapshots"] == {
        "new-fixture": {"current": True}
    }
    assert old.artifact == old_artifact
    assert any(
        isinstance(m, ToolMessage)
        and m.tool_call_id == old.tool_call_id
        and m.artifact == old_artifact
        for m in model._requests[-1]
    )
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "new-cleaned.csv"), expected)
    assert result["data_cleaning_complete"] is True


def test_cleaner_csv_stale_snapshot_survives_hosted_history_pressure(tmp_path):
    ns, model, state, registry = _grounded_cleaner_fixture(tmp_path)
    summary = _HistorySummarySpy()
    ns["prehook_quick"] = ns["make_hosted_history_middleware"](
        summary, model_budget_tokens=10_000, max_summary_tokens=32
    )
    agent = ns["create_data_cleaner_agent"](initial_description(), ["retail-fixture"])
    ns["data_cleaner_agent"] = agent
    older = AIMessage(
        id="older-csv-observation", content="Earlier observation " * 20_000
    )
    with override_global_registry(registry):
        # Native earlier assignment seeds retained history without data changes.
        agent.invoke(
            {
                "messages": [
                    older,
                    HumanMessage(name="runtime_context", content="Earlier assignment"),
                ],
                "available_df_ids": ["retail-fixture"],
            },
            config=state["_config"],
        )
        model.scripted_responses = [
            _cleaner_csv_call(tmp_path),
            {
                "name": "fill_missing_median",
                "args": {"df_id": "retail-fixture", "column_name": "value"},
            },
        ]
        with pytest.raises(ValueError, match="outdated CSV snapshot"):
            ns["data_cleaner_node"](state)
    assert summary.requests
    assert all(m.id != older.id for m in model._requests[-1])
    assert _cleaner_csv_progress(model)["csv_export_snapshots"] == {
        "retail-fixture": {"current": False}
    }
    stored = agent.get_state(state["_config"]).values["messages"]
    assert any(m.id == older.id and m.content == older.content for m in stored)
    assert any(
        isinstance(m, ToolMessage)
        and m.name == "export_dataframe"
        and "idd_cleaner_csv_snapshot_v1" in m.artifact
        for m in stored
    )
    assert state["cleaning_metadata"] is None
    assert not state.get("data_cleaning_complete")


@pytest.mark.parametrize("recovery", ["0", "1"])
@pytest.mark.parametrize("phase", ["capture", "before_model", "after_model"])
def test_cleaner_csv_fingerprint_failure_stops_without_recovery(
    tmp_path, monkeypatch, recovery, phase
):
    import pandas as pd

    monkeypatch.setenv("IDD_ALLOW_RECOVERY", recovery)
    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path, _cleaner_csv_call(tmp_path)
    )
    real_csv = pd.DataFrame.to_csv
    counts = []
    fail_on = {"capture": 1, "before_model": 2, "after_model": 3}[phase]

    def fail_fingerprint(frame, path_or_buf=None, *args, **kwargs):
        if path_or_buf is None:
            counts.append(1)
            if len(counts) == fail_on:
                raise RuntimeError("snapshot fingerprint canary")
        return real_csv(frame, path_or_buf, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_fingerprint)
    with override_global_registry(registry), pytest.raises(
        ValueError, match="cannot fingerprint"
    ) as caught:
        ns["data_cleaner_node"](state)
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert "canary" in str(caught.value.__cause__)
    assert state["cleaning_metadata"] is None
    assert not state.get("data_cleaning_complete")
    assert len(model._requests) == (2 if phase == "after_model" else 1)


@pytest.mark.parametrize("export_first", [False, True])
def test_cleaner_csv_parallel_snapshot_matches_actual_serialized_order(
    tmp_path, export_first
):
    from threading import Event
    from langchain.agents.middleware import wrap_tool_call
    import pandas as pd

    ns, _, state, registry = _grounded_cleaner_fixture(tmp_path)
    registry.register_dataframe(
        pd.DataFrame({"value": [10.0, None, 30.0]}), "retail-fixture"
    )
    calls = [
        {**_cleaner_csv_call(tmp_path), "id": "parallel-export"},
        {
            "name": "fill_missing_median",
            "args": {"df_id": "retail-fixture", "column_name": "value"},
            "id": "parallel-fill",
        },
    ]
    first_name = "export_dataframe" if export_first else "fill_missing_median"
    finished = Event()

    @wrap_tool_call
    def controlled_order(request, handler):
        first = request.tool_call["name"] == first_name
        if not first:
            assert finished.wait(
                8
            ), "First real tool must finish before the second acquires the production lock"
        result = handler(request)
        if first:
            finished.set()
        return result

    create = ns["create_agent"]

    def ordered_factory(*args, **kwargs):
        kwargs["middleware"] = [controlled_order, *kwargs["middleware"]]
        return create(*args, **kwargs)

    ns["create_agent"] = ordered_factory
    model = ParallelCleanerModel(
        response_name="CleaningMetadata",
        payload=cleaner_result().model_dump(),
        parallel_calls=calls,
    )
    ns["data_cleaner_llm"] = model
    ns["data_cleaner_agent"] = ns["create_data_cleaner_agent"](
        initial_description(), ["retail-fixture"]
    )
    with override_global_registry(registry):
        if export_first:
            with pytest.raises(ValueError, match="outdated CSV snapshot"):
                ns["data_cleaner_node"](state)
        else:
            result = ns["data_cleaner_node"](state)
            assert result["data_cleaning_complete"] is True
    assert pd.read_csv(tmp_path / "cleaned.csv")["value"].isna().sum() == int(
        export_first
    )
    assert registry.get_dataframe("retail-fixture")["value"].isna().sum() == 0
    assert _cleaner_csv_progress(model)["csv_export_snapshots"] == {
        "retail-fixture": {"current": not export_first}
    }


@pytest.mark.parametrize("existing", [False, True])
def test_cleaner_unfinished_native_output_never_publishes_completion(
    tmp_path, existing
):
    incomplete = cleaner_result().model_copy(update={"finished_this_task": False})
    ns, model, state, registry = _grounded_cleaner_fixture(tmp_path, payload=incomplete)
    if existing:
        state.update(cleaning_metadata=incomplete, data_cleaning_complete=True)
    with override_global_registry(registry), pytest.raises(
        ValueError, match="Cleaner.*unfinished"
    ):
        ns["data_cleaner_node"](state)
    assert (
        state.get("cleaning_metadata") is incomplete
        if existing
        else state.get("cleaning_metadata") is None
    )


def test_cleaner_redundant_schema_loop_fails_before_recursion(tmp_path):
    call = {"name": "get_dataframe_schema", "args": {"df_id": "retail-fixture"}}
    ns, model, state, registry = _grounded_cleaner_fixture(tmp_path, *([call] * 8))
    with override_global_registry(registry), pytest.raises(
        ValueError, match="Cleaner.*no progress"
    ):
        ns["data_cleaner_node"](state)
    assert model._emitted == ["get_dataframe_schema"] * 4
    assert state["cleaning_metadata"] is None


def test_cleaner_memory_only_loop_does_not_count_as_cleaning_progress(tmp_path):
    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path, *[_memory_call(content=f"Different memory {i}") for i in range(8)]
    )
    with override_global_registry(registry), pytest.raises(
        ValueError, match="Cleaner.*memory-only"
    ):
        ns["data_cleaner_node"](state)
    assert len(model._emitted) == 3
    assert state["cleaning_metadata"] is None


def test_cleaner_changed_quality_results_reset_retrieval_streak(tmp_path):
    profile = {"name": "check_missing_values", "args": {"df_id": "retail-fixture"}}
    mutation = {
        "name": "fill_missing_median",
        "args": {"df_id": "retail-fixture", "column_name": "value"},
    }
    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path, *([profile] * 3), mutation, *([profile] * 3)
    )
    with override_global_registry(registry):
        result = ns["data_cleaner_node"](state)
    assert result["data_cleaning_complete"] is True
    assert len(model._requests) == 8


def test_cleaner_progress_bound_resets_for_new_assignment_on_same_thread(tmp_path):
    profile = {"name": "get_dataframe_schema", "args": {"df_id": "retail-fixture"}}
    completion = {"name": "CleaningMetadata", "args": cleaner_result().model_dump()}
    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path, *([profile] * 4), profile, completion
    )
    with override_global_registry(registry):
        with pytest.raises(ValueError, match="Cleaner.*no progress"):
            ns["data_cleaner_node"](state)
        next_state = dict(
            state, user_prompt="A fresh assignment", cleaning_metadata=None
        )
        result = ns["data_cleaner_node"](next_state)
    assert result["data_cleaning_complete"] is True
    assert model._emitted[-2:] == ["get_dataframe_schema", "CleaningMetadata"]


def test_cleaner_export_only_keeps_dirty_quality_visible(tmp_path):
    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path,
        {
            "name": "export_dataframe",
            "args": {
                "df_id": "retail-fixture",
                "file_name": "still-dirty",
                "file_format": "csv",
            },
        },
    )
    with override_global_registry(registry):
        ns["data_cleaner_node"](state)
    result = next(
        m
        for m in model._requests[1]
        if isinstance(m, ToolMessage) and m.name == "export_dataframe"
    )
    assert not str(result.content).startswith(("Error", "Failed"))
    assert list(tmp_path.rglob("still-dirty.csv"))
    context = _cleaner_context(model._requests[1])
    assert '"duplicate_rows": 1' in context and '"value": 1' in context
    assert "Exporting a CSV does not clean" in context


def test_cleaner_structured_tool_error_cannot_reset_progress_bound(tmp_path):
    profile = {"name": "check_missing_values", "args": {"df_id": "retail-fixture"}}
    invalid = {
        "name": "fill_missing_median",
        "args": {"df_id": "retail-fixture", "column_name": "not_a_column"},
    }
    ns, model, state, registry = _grounded_cleaner_fixture(
        tmp_path, *([profile] * 3), invalid, profile
    )
    with override_global_registry(registry), pytest.raises(
        ValueError, match="Cleaner.*no progress"
    ):
        ns["data_cleaner_node"](state)
    assert len(model._emitted) == 5
    errors = [
        m
        for m in model._requests[-1]
        if isinstance(m, ToolMessage) and m.name == "fill_missing_median"
    ]
    assert json.loads(errors[-1].content)["status"] == "error"


_VIZ_MEMORY = ("memories", "visualization")


def _viz_memory_fixture(base, *calls):
    ns = load_native(base, middleware=True)
    payload = idd_state.VisualizationResults(**FLAGS, visualizations=figures(base)[:1])
    model = ControlledChatModel(
        response_name="VisualizationResults",
        payload=payload.model_dump(),
        scripted_responses=list(calls),
    )
    ns["visualization_orchestrator_llm"] = model
    ns["visualization_agent"] = ns["create_visualization_agent"](["retail-fixture"])
    state = worker_state(base)
    return ns, model, state


@pytest.mark.parametrize(
    "args",
    [
        {"action": "update", "content": "Revised"},
        {"action": "delete"},
        {"action": "create", "id": _CLEANING_MEMORY_ID, "content": "New"},
    ],
)
def test_viz_memory_contract_rejection_is_paired_and_does_not_mutate_store(
    tmp_path, args
):
    ns, model, state = _viz_memory_fixture(tmp_path, _memory_call(**args))
    store = ns["in_memory_store"]
    store.put(_VIZ_MEMORY, _CLEANING_MEMORY_ID, {"content": "Original"})
    update = ns["viz_worker"](state)
    assert len(update["viz_results"]) == 1
    assert model._emitted == ["manage_memory", "VisualizationResults"]
    (error,) = _memory_errors(model._requests[1])
    assert error.tool_call_id == "controlled-call-1"
    assert "Omit id for create" in error.content and "search_memory" in error.content
    assert store.get(_VIZ_MEMORY, _CLEANING_MEMORY_ID).value == {"content": "Original"}
    assert len(store.search(_VIZ_MEMORY)) == 1


def test_viz_memory_binding_preserves_native_enum_uuid_and_flat_arguments(tmp_path):
    ns, model, state = _viz_memory_fixture(tmp_path)
    ns["viz_worker"](state)
    original = ns["_viz_mm_raw"]
    catalog = next(t for t in ns["visualization_tools"] if t.name == "manage_memory")
    bound = next(
        t for t in model._bindings[0] if getattr(t, "name", None) == "manage_memory"
    )
    assert catalog is original
    assert bound.args_schema is original.args_schema
    schema = bound.args_schema.model_json_schema()["properties"]
    assert set(schema) == {"content", "action", "id"}
    assert schema["action"]["default"] == "create"
    assert set(schema["action"]["enum"]) == {"create", "update", "delete"}
    assert any(x.get("format") == "uuid" for x in schema["id"]["anyOf"])
    assert "Omit id for create" in bound.description
    assert catalog.description != bound.description


def test_viz_memory_corrected_update_completes_natively(tmp_path):
    ns, model, state = _viz_memory_fixture(
        tmp_path,
        _memory_call(action="update", content="Revised"),
        _memory_call(action="update", content="Revised", id=_CLEANING_MEMORY_ID),
    )
    store = ns["in_memory_store"]
    store.put(_VIZ_MEMORY, _CLEANING_MEMORY_ID, {"content": "Original"})
    assert len(ns["viz_worker"](state)["viz_results"]) == 1
    assert store.get(_VIZ_MEMORY, _CLEANING_MEMORY_ID).value == {"content": "Revised"}
    assert model._emitted == ["manage_memory", "manage_memory", "VisualizationResults"]


def test_viz_memory_repeated_contract_violation_fails_closed(tmp_path):
    ns, model, state = _viz_memory_fixture(
        tmp_path, _memory_call(action="delete"), _memory_call(action="update")
    )
    with pytest.raises(
        ValueError, match="Visualization manage_memory.*after.*correction"
    ):
        ns["viz_worker"](state)
    assert model._emitted == ["manage_memory", "manage_memory"]
    assert state["viz_results"] == []
    assert not ns["in_memory_store"].search(_VIZ_MEMORY)


@pytest.mark.parametrize("action", ["create", "update", "delete"])
def test_viz_memory_valid_calls_delegate_to_real_langmem(tmp_path, action):
    args = {"content": "Revised"}
    if action != "create":
        args.update(action=action, id=_CLEANING_MEMORY_ID)
    ns, model, state = _viz_memory_fixture(tmp_path, _memory_call(**args))
    store = ns["in_memory_store"]
    if action != "create":
        store.put(_VIZ_MEMORY, _CLEANING_MEMORY_ID, {"content": "Original"})
    assert len(ns["viz_worker"](state)["viz_results"]) == 1
    assert not _memory_errors(model._requests[1])
    assert [x.value for x in store.search(_VIZ_MEMORY)] == (
        [] if action == "delete" else [{"content": "Revised"}]
    )


@pytest.mark.parametrize(
    "args,term",
    [
        ({"action": "create", "id": "malformed", "content": "New"}, "uuid"),
        ({"action": "remember", "content": "New"}, "input should be"),
    ],
)
def test_viz_memory_other_malformed_arguments_keep_native_validation(
    tmp_path, args, term
):
    ns, model, state = _viz_memory_fixture(tmp_path, _memory_call(**args))
    ns["viz_worker"](state)
    (error,) = _memory_errors(model._requests[1])
    assert term in error.content.lower()
    assert error.artifact != "idd_visualization_memory_id_contract"
    assert not ns["in_memory_store"].search(_VIZ_MEMORY)


def test_viz_memory_unexpected_store_failure_propagates(tmp_path, monkeypatch):
    ns, model, state = _viz_memory_fixture(tmp_path, _memory_call(content="New"))
    failure = RuntimeError("Unexpected visualization store failure")

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(type(ns["in_memory_store"]), "put", fail)
    with pytest.raises(RuntimeError) as caught:
        ns["viz_worker"](state)
    assert caught.value is failure
    assert model._emitted == ["manage_memory"]
    assert state["viz_results"] == []


def test_viz_memory_parallel_rejections_are_one_correction_round(tmp_path, monkeypatch):
    generate = ControlledChatModel._generate

    def parallel(model, *args, **kwargs):
        result = generate(model, *args, **kwargs)
        if len(model._requests) == 1:
            result.generations[0].message.tool_calls.append(
                {
                    "name": "manage_memory",
                    "args": {"action": "update"},
                    "id": "parallel-memory",
                    "type": "tool_call",
                }
            )
        return result

    monkeypatch.setattr(ControlledChatModel, "_generate", parallel)
    ns, model, state = _viz_memory_fixture(tmp_path, _memory_call(action="delete"))
    assert len(ns["viz_worker"](state)["viz_results"]) == 1
    assert {m.tool_call_id for m in _memory_errors(model._requests[1])} == {
        "controlled-call-1",
        "parallel-memory",
    }
    assert not ns["in_memory_store"].search(_VIZ_MEMORY)


def test_viz_memory_correction_resets_for_new_assignment_on_same_thread(tmp_path):
    ns, model, state = _viz_memory_fixture(tmp_path)
    completion = {"name": "VisualizationResults", "args": model.payload}
    model.scripted_responses = [
        _memory_call(action="delete"),
        completion,
        _memory_call(action="update"),
    ]
    config = {"configurable": {"thread_id": "viz-memory-reused-thread"}}
    for assignment in ["first", "second"]:
        result = ns["_safe_visualization_invoke"](
            ns["visualization_agent"],
            {
                "messages": [
                    HumanMessage(
                        name="runtime_context", content=assignment, id=assignment
                    )
                ]
            },
            config=config,
        )
        assert isinstance(result["structured_response"], idd_state.VisualizationResults)
    assert model._emitted == [
        "manage_memory",
        "VisualizationResults",
        "manage_memory",
        "VisualizationResults",
    ]
    assert [m.tool_call_id for m in _memory_errors(model._requests[-1])] == [
        "controlled-call-1",
        "controlled-call-3",
    ]


class ParallelCleanerModel(ControlledChatModel):
    parallel_calls: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if not self._requests:
            self._requests.append(messages)
            self._emitted.extend(call["name"] for call in self.parallel_calls)
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content="", tool_calls=self.parallel_calls)
                    )
                ]
            )
        return super()._generate(messages, stop, run_manager, **kwargs)


@pytest.mark.parametrize("second", ["impute", "convert"])
def test_cleaner_parallel_mutations_preserve_both_updates(
    tmp_path, monkeypatch, second
):
    from threading import Barrier, BrokenBarrierError
    import pandas as pd

    ns = load_native(tmp_path, middleware=True)
    registry = DataFrameRegistry(data_dir=tmp_path / "parallel-registry")
    registry.register_dataframe(
        pd.DataFrame(
            {
                "discount_rate": [0.1, None, 0.3],
                "satisfaction_score": [7.0, None, 9.0],
                "order_date": [
                    "2025-01-01 00:00:00",
                    "2025-01-02 00:00:00",
                    "2025-01-03 00:00:00",
                ],
            }
        ),
        "retail-fixture",
    )
    original = registry.get_dataframe("retail-fixture")
    rendezvous = Barrier(2, timeout=1)
    real_copy = pd.DataFrame.copy

    def overlapping_copy(frame, *args, **kwargs):
        copied = real_copy(frame, *args, **kwargs)
        if frame is original:
            # Force two baseline reads to overlap. A serialized invocation times
            # out alone, then the next invocation reads the already updated frame.
            try:
                rendezvous.wait()
            except BrokenBarrierError:
                pass
        return copied

    monkeypatch.setattr(pd.DataFrame, "copy", overlapping_copy)
    calls = [
        {
            "name": "fill_missing_median",
            "args": {"df_id": "retail-fixture", "column_name": "discount_rate"},
            "id": "parallel-discount",
        },
        {
            "name": (
                "fill_missing_median" if second == "impute" else "convert_data_types"
            ),
            "args": (
                {"df_id": "retail-fixture", "column_name": "satisfaction_score"}
                if second == "impute"
                else {
                    "df_id": "retail-fixture",
                    "column_types": {"order_date": "datetime64[ns]"},
                }
            ),
            "id": "parallel-second",
        },
    ]
    model = ParallelCleanerModel(
        response_name="CleaningMetadata",
        payload=cleaner_result().model_dump(),
        parallel_calls=calls,
    )
    ns["data_cleaner_llm"] = model
    ns["data_cleaner_agent"] = ns["create_data_cleaner_agent"](
        initial_description(), ["retail-fixture"]
    )
    state = worker_state(tmp_path)
    state["cleaning_metadata"] = None
    with override_global_registry(registry):
        result = ns["data_cleaner_node"](state)
    frame = registry.get_dataframe("retail-fixture")
    assert frame["discount_rate"].isna().sum() == 0
    if second == "impute":
        assert frame["satisfaction_score"].isna().sum() == 0
    else:
        assert pd.api.types.is_datetime64_any_dtype(frame["order_date"])
        assert frame["order_date"].tolist() == list(
            pd.date_range("2025-01-01", periods=3)
        )
    tool_results = [m for m in model._requests[-1] if isinstance(m, ToolMessage)]
    assert {m.tool_call_id for m in tool_results} == {c["id"] for c in calls}
    assert all(m.status == "success" for m in tool_results)
    assert len(model._requests) == 2
    assert result["cleaning_metadata"] == cleaner_result()
    assert result["data_cleaning_complete"] is True


def test_cleaner_tool_serialization_releases_after_native_exception(tmp_path):
    from langchain.tools import tool
    import pandas as pd

    ns = load_native(tmp_path, middleware=True)
    registry = DataFrameRegistry(data_dir=tmp_path / "exception-registry")
    registry.register_dataframe(
        pd.DataFrame({"value": [1.0, None, 3.0]}), "retail-fixture"
    )

    @tool
    def cleaner_failure() -> str:
        """Raise an unexpected native tool exception."""
        raise RuntimeError("cleaner serialization canary")

    ns["data_cleaning_tools"] = [*ns["data_cleaning_tools"], cleaner_failure]
    model = ParallelCleanerModel(
        response_name="CleaningMetadata",
        payload=cleaner_result().model_dump(),
        parallel_calls=[{"name": "cleaner_failure", "args": {}, "id": "failure-call"}],
    )
    ns["data_cleaner_llm"] = model
    ns["data_cleaner_agent"] = ns["create_data_cleaner_agent"](
        initial_description(), ["retail-fixture"]
    )
    state = worker_state(tmp_path)
    state["cleaning_metadata"] = None
    with override_global_registry(registry), pytest.raises(
        RuntimeError, match="serialization canary"
    ):
        ns["data_cleaner_node"](state)
    assert state["cleaning_metadata"] is None
    assert not state.get("data_cleaning_complete")
    # Reuse the same factory/lock after the failing ToolNode worker has exited.
    # A new native thread avoids carrying an unfinished tool exchange forward.
    model._requests.clear()
    model.parallel_calls = [
        {
            "name": "fill_missing_median",
            "args": {"df_id": "retail-fixture", "column_name": "value"},
            "id": "corrected-call",
        }
    ]
    state["_config"] = {"configurable": {"thread_id": "cleaner-after-exception"}}
    with override_global_registry(registry):
        result = ns["data_cleaner_node"](state)
    assert registry.get_dataframe("retail-fixture")["value"].tolist() == [1.0, 2.0, 3.0]
    assert result["cleaning_metadata"] == cleaner_result()
    assert result["data_cleaning_complete"] is True


def test_count_bar_canonical_order_and_facade(tmp_path, monkeypatch):
    import idd_core
    from idd_tools import render_count_bar
    from idd_registry import override_global_registry
    from tests.unit.test_figure_provenance import plot_namespace

    ns = plot_namespace(tmp_path, monkeypatch)
    registry = ns["get_global_df_registry"]()
    registry.register_dataframe(ns["pd"].DataFrame({"category": list("ABC")}), "items")
    with override_global_registry(registry):
        for order in ("ABC", [["A"], "B", "C"], {"A": 1, "B": 2, "C": 3}):
            artifact = render_count_bar("items", "category", runtime=ns["RUNTIME"], order=order)
            assert artifact["status"] == "error"
            assert "Order must include every observed category" in artifact["reason"]
            assert "image_path" not in artifact
        valid = render_count_bar("items", "category", runtime=ns["RUNTIME"], order=("C", "B", "A"))
    assert valid["categories"] == ["C", "B", "A"]
    assert valid["counts"] == [1, 1, 1]
    assert idd_core.render_count_bar is render_count_bar
    assert "render_count_bar" in idd_core.__all__


def test_visible_bar_metadata_is_optional(tmp_path, monkeypatch):
    from tests.unit.test_figure_provenance import plot_namespace

    ns = plot_namespace(tmp_path, monkeypatch)
    image = tmp_path / "bar.png"
    Image.new("RGB", (8, 8)).save(image)
    artifact = {"image_path": str(image), "plot_type": "bar", "title": "Category counts"}
    result = ns["_cp5_visible_plot_result"]("saved", artifact)
    assert json.loads(result) == {"message": "saved", **artifact}


@pytest.mark.parametrize(("kind", "bins"), [
    ("scatter", 16), ("box", 16), ("histogram", None),
    ("histogram", 0), ("histogram", -1), ("histogram", "auto"),
])
def test_strict_retail_revision_rejects_unsupported_bins(kind, bins):
    ns = {"sample_choice": "retail_orders", "_cp5_budget_boundary_active": lambda: True}
    execute_definitions(ns, 57, {"_cp5_analyst_plot_plan", "_cp5_analyst_check_plot_plan"})
    plan = ns["_cp5_analyst_plot_plan"]()
    defaults = dict(x=None, y=None, bins=None, hue=None, agg=None, query=None,
                    limit=None, description=None)
    specs = [
        idd_state.VizSpec(**FLAGS, df_id="retail_orders", viz_type=key, viz_id=key,
                          **{**defaults, **fields})
        for key, fields in plan.items()
    ]
    revised = [s.model_copy(update={"bins": 12}) if s.viz_type == "histogram" else s for s in specs]
    ns["_cp5_analyst_check_plot_plan"](revised, True)
    invalid = [s.model_copy(update={"bins": bins}) if s.viz_type == kind else s for s in specs]
    with pytest.raises(ValueError, match="unsupported strict retail"):
        ns["_cp5_analyst_check_plot_plan"](invalid, True)
