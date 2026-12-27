"""Replay generated IDD stages offline and score their saved findings and report."""

import json
import socket
from pathlib import Path

import pandas as pd
import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from idd_graph import dispatch_sections
from idd_state import (
    AnalysisInsights,
    CleaningMetadata,
    DataVisualization,
    ReportOutline,
    Section,
    SectionOutline,
)
from idd_tools import _resolve_artifact_path
from tests.unit.test_analytical_fidelity import AVAILABLE_LINE, COMPLETE_LINE, FIXTURE
from tests.unit.test_cp5_report_grounding import report_agent
from tests.unit.test_native_completion import (
    FLAGS,
    ControlledChatModel,
    analyst_state,
    initial_description,
    load_analyst,
)
from tests.unit.test_patcher_integrity import _compile_report_packager_node, _create_dummy_png
from tests.unit.test_viz_join import notebook
from tools.analytical_fidelity import evaluate


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny_network(*args, **kwargs):
        raise AssertionError("The analytical fidelity replay must stay offline")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setenv("IDD_ALLOW_RECOVERY", "0")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.mark.parametrize("wrong_report", [False, True], ids=["faithful", "wrong-denominator"])
def test_score_saved_idd_findings_and_rendered_markdown(tmp_path, monkeypatch, wrong_report):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    request = (
        "Compare B and C success rates using available and complete cases. "
        "Record the policy, counts, and ranking for both."
    )
    claims_text = "\n".join((AVAILABLE_LINE, COMPLETE_LINE))
    analyst = load_analyst(tmp_path)
    df_id = "ranking-reversal"
    paired_id = "ranking-reversal-complete-cases"
    frame = pd.read_csv(FIXTURE)
    registry = analyst["analyst_registry"]
    assert registry.register_dataframe(frame, df_id) == df_id
    paired = frame.dropna(subset=["B", "C"])
    assert registry.register_dataframe(paired, paired_id) == paired_id
    df_ids = [df_id, paired_id]
    state = analyst_state(tmp_path, supervisor_instruction=request)
    state.update(
        user_prompt=request,
        available_df_ids=df_ids,
        messages=[HumanMessage(content=request)],
    )
    payload = AnalysisInsights(
        **FLAGS,
        summary=claims_text,
        correlation_insights="Correlation was outside this replay.",
        anomaly_insights="Three rows have a missing C observation.",
        recommended_visualizations=[],
        recommended_next_steps=[],
    )
    model = ControlledChatModel(
        response_name="AnalysisInsights",
        payload=payload.model_dump(),
        scripted_responses=[
            {
                "name": "query_dataframe",
                "args": {
                    "df_id": cohort,
                    "params": {"columns": ["B", "C"], "operation": operation},
                },
            }
            for cohort in df_ids
            for operation in ("sum", "count")
        ],
    )
    analyst["analyst_llm"] = model
    analyst["analyst_agent"] = analyst["create_analyst_agent"](initial_description(), df_ids)
    update = analyst["analyst_node"](state)
    findings = update["analysis_insights"]
    assert isinstance(findings, AnalysisInsights)
    assert update["analyst_complete"]
    assert model._emitted == ["query_dataframe"] * 4 + ["AnalysisInsights"]
    query_results = [
        json.loads(message.content.split("\n", 1)[1])["result"]
        for message in model._requests[-1]
        if isinstance(message, ToolMessage) and message.name == "query_dataframe"
    ]
    assert query_results == [
        {"B": 31, "C": 30},
        {"B": 53, "C": 50},
        {"B": 31, "C": 30},
        {"B": 50, "C": 50},
    ]

    outline = SectionOutline(
        **FLAGS,
        name="Ranking by missing-data policy",
        section_num=1,
        description=request,
        goals=[request],
        data_signals_needed={},
        data_signals_available=[df_id],
        expected_figures=[],
        word_target=150,
    )
    report_state = dict(
        report_outline=ReportOutline(
            **outline.model_dump(), title="B/C success-rate comparison", sections=[outline]
        ),
        user_prompt=request,
        available_df_ids=[df_id],
        analysis_insights=findings,
        viz_results=[],
        cleaning_metadata=CleaningMetadata(
            **FLAGS,
            steps_taken=["Preserved blanks for the policy comparison."],
            data_description_after_cleaning="53 rows with binary B and C outcomes.",
        ),
        messages=[HumanMessage(content=request)],
        final_turn_msgs_list=[],
        _config={"configurable": {"thread_id": "ranking-reversal"}},
    )
    section_text = claims_text
    if wrong_report:
        section_text = section_text.replace("B=31/50", "B=31/53")
    response = Section(
        **FLAGS,
        name=outline.name,
        section_num=outline.section_num,
        description=outline.description,
        goals=outline.goals,
        data_signals=[],
        expected_figures=[],
        content=section_text,
    )
    worker, section_model = report_agent(tmp_path, "section", response)
    (assignment,) = dispatch_sections(report_state)
    written = worker["section_worker"](assignment.arg)
    assert written["section_complete"]
    context = "\n".join(str(message.content) for message in section_model._requests[0])
    assert AVAILABLE_LINE in context
    assert COMPLETE_LINE in context

    figures = []
    # The canonical renderer requires three figures even for this text benchmark.
    for number, color in enumerate(((180, 40, 40), (40, 180, 40), (40, 40, 180)), start=1):
        figure_id = f"replay-figure-{number}"
        path = _resolve_artifact_path(f"{figure_id}.png", subdir="visualizations")
        _create_dummy_png(path, color)
        figures.append(DataVisualization(
            **FLAGS,
            path=str(path),
            visualization_id=figure_id,
            visualization_type="bar",
            visualization_style="fixture",
            visualization_description="Image fixture for the report renderer.",
            visualization_title=f"Replay figure {number}",
        ))
    report_state.update(sections=written["sections"], written_sections=written["written_sections"])
    report_state["viz_results"] = figures
    package = _compile_report_packager_node(notebook(), tmp_path)(report_state)
    assert package["report_generator_complete"]
    markdown = Path(package["report_results"].markdown_report_path)
    assert markdown == tmp_path / "reports" / "final_report.md"

    findings_path = _resolve_artifact_path("analysis_insights.json", subdir="findings")
    findings_path.write_text(findings.model_dump_json(indent=2), encoding="utf-8")
    assert AnalysisInsights.model_validate_json(findings_path.read_bytes()) == findings

    result = evaluate(FIXTURE, findings_path, markdown)
    assert result["required_coverage"]["status"] == "PASS"
    complete = result["cases"]["complete_case"]
    assert complete["structured_vs_reference"]["status"] == "PASS"
    if wrong_report:
        assert result["status"] == "FAIL"
        assert complete["report_vs_reference"]["differences"] == ["b_denominator"]
        assert complete["report_vs_structured"]["differences"] == ["b_denominator"]
    else:
        assert result["status"] == "PASS"
