import ast
import json
from pathlib import Path
import subprocess
import sys

import logging
import os
import re
import shutil
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Union
from unittest.mock import MagicMock

from PIL import Image
import pytest

from _patch_notebook import (
    RequiredPatchError,
    apply_dataframe_registry_path_binding_patch,
    apply_dataframe_registry_retained_path_patch,
    apply_notebook_install_guard_patch,
    apply_p1_tm_supervisor_patch,
    replace_required,
    replace_required_regex,
)
from idd_core import (
    DataVisualization,
    FileResult,
    ListOfFiles,
    ReportOutline,
    ReportResults,
    Section,
    VisualizationResults,
    _get_artifacts_base,
    _is_subpath,
    _resolve_artifact_path,
)
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
    convert_to_openai_messages,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from validate_artifact_quality import check_embeds, check_pdf

REPO_ROOT = Path(__file__).resolve().parents[2]
PATCHER = REPO_ROOT / "_patch_notebook.py"
SOURCE_NOTEBOOK = REPO_ROOT / "IntelligentDataDetective_beta_v5.ipynb"
PATCHED_NOTEBOOK = REPO_ROOT / "IntelligentDataDetective_beta_v5_patched.ipynb"


def _run_patcher():
    return subprocess.run(
        [sys.executable, str(PATCHER)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _cell_source(notebook, function_name):
    needle = f"def {function_name}("
    matches = [
        "".join(cell.get("source") or [])
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
        and needle in "".join(cell.get("source") or [])
    ]
    assert (
        len(matches) == 1
    ), f"expected one cell containing {needle}, got {len(matches)}"
    return matches[0]


def _function_node(source, function_name):
    tree = ast.parse(source)
    matches = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function_name
    ]
    assert len(matches) == 1
    return matches[0]


@pytest.fixture(scope="module")
def generated_notebook():
    first = _run_patcher()
    first_bytes = PATCHED_NOTEBOOK.read_bytes()
    second = _run_patcher()
    second_bytes = PATCHED_NOTEBOOK.read_bytes()
    return {
        "first": first,
        "second": second,
        "first_bytes": first_bytes,
        "second_bytes": second_bytes,
        "notebook": json.loads(second_bytes.decode("utf-8")),
    }


@pytest.mark.parametrize(
    ("opener", "closer"),
    [("~" * 3, "~" * 3), ("~" * 4, "~" * 6), ("\x60" * 3, "\x60" * 4),
     ("\x60" * 5, "\x60" * 5)],
)
def test_promoted_markdown_rebases_figures_without_changing_canonical_report(
    generated_notebook, tmp_path, opener, closer,
):
    working = tmp_path / "working"
    artifact_dir = working / "artifacts" / "retail"
    reports = artifact_dir / "reports"
    plots = artifact_dir / "visualizations"
    reports.mkdir(parents=True)
    plots.mkdir()
    (plots / "custom_chart.png").write_bytes(b"figure")
    source_image = "../visualizations/custom_chart.png"
    promoted_image = "artifacts/retail/visualizations/custom_chart.png"
    markdown = reports / "final_report.md"
    content = (
        f'![Retail chart]({source_image} "Caption")\r\n\r\n'
        f"[A regular link]({source_image})\r\n"
        f"\x60![Inline example]({source_image})\x60\r\n"
        f"{opener}md\r\n{opener[:-1]}\r\n![Fenced example]({source_image})\r\n"
        f"  {closer} \t\r\n"
        f"![After the fence]({source_image})\r\n"
        "![Inline data](data:image/png;base64,AA==)\r\n"
        "![Unresolved](../visualizations/missing.png)\r\n"
    ).encode()
    markdown.write_bytes(content)
    html = reports / "final_report.html"
    html_content = f'<img alt="Retail chart" src="{source_image}">'
    html.write_text(html_content, encoding="utf-8")
    destination = tmp_path / "results"

    source = _cell_source(generated_notebook["notebook"], "persist_to_drive")
    functions = [
        _function_node(source, name) for name in ("_is_relative_to", "persist_to_drive")
    ]
    namespace = {
        "PathlibPath": Path,
        "Optional": Optional,
        "Iterable": Iterable,
        "WORKING_DIRECTORY": working,
        "shutil": shutil,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), "<Cell 7>", "exec"), namespace)
    persist = namespace["persist_to_drive"]
    persist(working, dst_root=destination)
    persist(markdown, dst_root=destination)
    persist(html, dst_root=destination)

    expected = content.replace(
        f'![Retail chart]({source_image}'.encode(), f'![Retail chart]({promoted_image}'.encode()
    ).replace(
        f"![After the fence]({source_image})".encode(),
        f"![After the fence]({promoted_image})".encode(),
    )
    assert (destination / markdown.name).read_bytes() == expected
    assert (destination / html.name).read_text(encoding="utf-8") == html_content.replace(
        source_image, promoted_image
    )
    assert (destination / promoted_image).is_file()
    assert (destination / markdown.relative_to(working)).read_bytes() == content
    assert markdown.read_bytes() == content


def test_strict_notebook_hides_dynamic_tools_and_guards_their_entry_points(generated_notebook):
    source = _cell_source(generated_notebook["notebook"], "python_repl_tool")
    tree = ast.parse(source)
    rejected = {"python_repl_tool", "delete_rows", "search_web_for_context", "load_multiple_files"}
    for strict in (True, False):
        group = [SimpleNamespace(name=name) for name in sorted(rejected | {"create_histogram"})]
        namespace = {"_cp5_budget_boundary_active": lambda: strict}
        for name in ("analyst_tools", "init_analyst_tools", "data_cleaning_tools",
                     "file_writer_tools", "visualization_tools", "report_generator_tools"):
            namespace[name] = list(group)
        exec(compile(ast.Module(body=[tree.body[-1]], type_ignores=[]), "<tools>", "exec"), namespace)
        for name in ("analyst_tools", "init_analyst_tools", "data_cleaning_tools",
                     "file_writer_tools", "visualization_tools", "report_generator_tools"):
            assert {tool.name for tool in namespace[name]} == (
                {"create_histogram"} if strict else rejected | {"create_histogram"}
            )

    for name in rejected:
        node = _function_node(source, name)
        first = node.body[1] if ast.get_docstring(node) is not None else node.body[0]
        assert ast.unparse(first) == "_cp5_refuse_dynamic_tool()"


def test_required_replace_fails_fast_when_anchor_drifts():
    with pytest.raises(RequiredPatchError, match="required anchor count was 0"):
        replace_required(
            "current source",
            "missing production anchor",
            "replacement",
            patch_id="TEST-REQUIRED",
        )


def test_replace_required_regex_match_counts():
    text = "alpha beta gamma beta delta"

    # 0 matches: fail-fast on 0
    with pytest.raises(
        RequiredPatchError, match="required structural anchor count was 0"
    ):
        replace_required_regex(
            text,
            r"omega",
            "replacement",
            patch_id="TEST-REGEX-ZERO",
        )

    # 1 match: successful replacement
    single = replace_required_regex(
        text,
        r"alpha",
        "first",
        patch_id="TEST-REGEX-ONE",
    )
    assert single == "first beta gamma beta delta"

    # 2 matches: fail-fast on 2+
    with pytest.raises(
        RequiredPatchError, match="required structural anchor count was 2"
    ):
        replace_required_regex(
            text,
            r"beta",
            "replacement",
            patch_id="TEST-REGEX-TWO",
        )


def test_patcher_is_clean_deterministic_and_preserves_99_cells(generated_notebook):
    for result in (generated_notebook["first"], generated_notebook["second"]):
        combined_output = result.stdout + result.stderr
        assert "anchor not found" not in combined_output.lower()
        assert "⚠️" not in combined_output
        assert "W14J required report pipeline" in result.stdout
        assert "W14J corrected file_writer final/non-final branch" in result.stdout
        assert "W14J route_to_writer uses reachable W14 state" in result.stdout

    assert generated_notebook["first_bytes"] == generated_notebook["second_bytes"]
    assert len(generated_notebook["notebook"]["cells"]) == 99


def test_generated_report_packager_has_required_canonical_pipeline(
    generated_notebook,
):
    notebook = generated_notebook["notebook"]
    source = _cell_source(notebook, "report_packager_node")
    function = _function_node(source, "report_packager_node")
    function_source = ast.get_source_segment(source, function)

    required_fragments = (
        'draft = f"# {title}\\n\\n" + "\\n\\n".join(written_sections)',
        "_dedupe_long_paragraphs(draft)",
        "_normalize_report_headings(draft, title)",
        "_polish_report_scaffold_leadins(draft)",
        '_resolve_artifact_path("final_report.md"',
        '_resolve_artifact_path("final_report.html"',
        '_resolve_artifact_path("final_report.pdf"',
        "_report_pisa.CreatePDF(",
        "rr.model_copy(update={",
        '"report_generator_complete": report_complete',
    )
    for fragment in required_fragments:
        assert fragment in function_source

    assert function_source.count("W14J-REPORT-PIPELINE") == 1
    assert function_source.index('draft = f"') < function_source.index(
        "_dedupe_long_paragraphs(draft)"
    )
    assert function_source.index("_polish_report_scaffold_leadins(draft)") < (
        function_source.index("md_tmp.write_text")
    )
    assert "_report_os.replace(md_tmp, md_path)" in function_source


def test_generated_file_writer_final_semantics_and_branch_selection(
    generated_notebook,
):
    source = _cell_source(generated_notebook["notebook"], "file_writer_node")
    function = _function_node(source, "file_writer_node")

    is_final_assignments = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "is_final"
            for target in node.targets
        )
    ]
    assert len(is_final_assignments) == 1
    expression = ast.Expression(is_final_assignments[0].value)
    ast.fix_missing_locations(expression)
    code = compile(expression, "<is_final>", "eval")
    assert eval(code, {"state": {"report_generator_complete": False}}) is False
    assert eval(code, {"state": {"report_generator_complete": True}}) is True

    non_final_branches = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "not is_final"
    ]
    final_manifest_branches = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.If)
        and ast.unparse(node.test).startswith("is_final and isinstance(")
    ]
    fallback_invocations = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "file_writer_agent"
        and node.func.attr == "invoke"
    ]
    assert len(non_final_branches) == 1
    assert len(final_manifest_branches) == 1
    assert len(fallback_invocations) == 1
    assert final_manifest_branches[0].lineno < fallback_invocations[0].lineno


def test_generated_route_to_writer_uses_only_reachable_state(generated_notebook):
    nb = generated_notebook["notebook"]
    has_def = any(
        "def route_to_writer(" in "".join(c.get("source", []))
        for c in nb["cells"]
        if c.get("cell_type") == "code"
    )
    if has_def:
        source = _cell_source(nb, "route_to_writer")
        function = _function_node(source, "route_to_writer")
        function_source = ast.get_source_segment(source, function)
    else:
        import inspect
        import idd_graph

        function_source = inspect.getsource(idd_graph.route_to_writer)
        function = ast.parse(function_source).body[0]

    for dead_field in (
        "report_sections_agent_generated",
        "report_section_agent_count",
        "report_packager_agent_generated",
    ):
        assert dead_field not in function_source

    class ReportOutline:
        def __init__(self, count):
            self.sections = [object()] * count

    class ReportResults:
        pass

    if has_def:
        module = ast.Module(body=[function], type_ignores=[])
        ast.fix_missing_locations(module)
        namespace = {
            "Literal": __import__("typing").Literal,
            "ReportOutline": ReportOutline,
            "ReportResults": ReportResults,
        }
        exec(compile(module, "<route_to_writer>", "exec"), namespace)
        route_to_writer = namespace["route_to_writer"]
    else:
        import idd_graph

        route_to_writer = idd_graph.route_to_writer

    complete = {
        "report_generator_complete": True,
        "report_results": ReportResults(),
        "report_outline": ReportOutline(2),
        "written_sections": ["section 1", "section 2"],
        "report_draft": "# Complete report",
        "file_writer_complete": False,
    }
    assert route_to_writer(complete) == "file_writer"
    assert route_to_writer({**complete, "report_generator_complete": False}) == (
        "supervisor"
    )
    assert route_to_writer({**complete, "written_sections": ["section 1"]}) == (
        "supervisor"
    )
    assert route_to_writer({**complete, "file_writer_complete": True}) == "END"


def test_obsolete_report_state_fields_are_not_generated(generated_notebook):
    source = "\n".join(
        "".join(cell.get("source") or [])
        for cell in generated_notebook["notebook"]["cells"]
        if cell.get("cell_type") == "code"
    )
    for obsolete_field in (
        "report_outline_agent_generated",
        "report_sections_agent_generated",
        "report_section_agent_count",
        "report_packager_agent_generated",
        "report_content_source",
        "report_generation_trace",
    ):
        assert obsolete_field not in source


def test_generated_supervisor_converts_tool_and_ai_messages_to_human_messages(
    generated_notebook,
):
    notebook = generated_notebook["notebook"]
    source = _cell_source(notebook, "make_supervisor_node")
    assert (
        'HumanMessage(content=f"[Agent Tool Output]: {this_last_agent_reply_msg}"'
        in source
    )
    assert "isinstance(agent_msg, (ToolMessage, AIMessage))" in source
    assert (
        "agent_rq_msgs.append(AIMessage(content=this_last_agent_reply_msg" not in source
    )


def _source_supervisor():
    return _cell_source(
        json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf-8")), "make_supervisor_node"
    )


def test_p1_tm_patch_is_complete_and_idempotent():
    original = _source_supervisor()
    patched = apply_p1_tm_supervisor_patch(original)
    assert patched != original
    assert patched.count("# PATCH: P1-TM") == 3
    assert apply_p1_tm_supervisor_patch(patched) == patched


@pytest.mark.parametrize("damage", ["append", "conversion", "sentinel_incomplete"])
def test_p1_tm_patch_rejects_missing_or_partial_structure(damage):
    original = _source_supervisor()
    if damage == "append":
        source = original.replace(
            "agent_rq_msgs.append(AIMessage(content=this_last_agent_reply_msg, name=this_last_agent_id))",
            "agent_rq_msgs.append(HumanMessage(content=this_last_agent_reply_msg))",
            1,
        )
    elif damage == "conversion":
        source = original.replace(
            "if isinstance(agent_msg, ToolMessage):", "if agent_msg is None:", 1
        )
    else:
        complete = apply_p1_tm_supervisor_patch(original)
        source = complete.replace(
            "if isinstance(agent_msg, (ToolMessage, AIMessage)):  # PATCH: P1-TM",
            "if isinstance(agent_msg, ToolMessage):  # PATCH: P1-TM",
            1,
        )
    with pytest.raises(RequiredPatchError, match="P1-TM"):
        apply_p1_tm_supervisor_patch(source)


def _source_dependency_cell():
    nb = json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf-8"))
    return "".join(nb["cells"][4]["source"])


def test_apply_notebook_install_guard_patch_complete_and_idempotent():
    original = _source_dependency_cell()
    patched = apply_notebook_install_guard_patch(original)
    assert patched != original
    assert patched.count("# PATCH: P2-SKIP-INSTALLS") == 1
    assert "IDD_SKIP_NOTEBOOK_INSTALLS" in patched
    assert "_skip_notebook_installs" in patched
    assert "Skipping in-notebook dependency installation;" in patched
    assert not any(re.match(r"^\s*!pip\b", line) for line in patched.splitlines())
    # Idempotence check
    assert apply_notebook_install_guard_patch(patched) == patched


@pytest.mark.parametrize(
    "damage",
    [
        "missing_anchor",
        "partial_guard_flag",
        "partial_guard_env",
        "corrupted_postcondition",
        "inverted_guard",
        "duplicate_marker",
        "multiple_anchors",
    ],
)
def test_apply_notebook_install_guard_patch_rejects_missing_or_partial_structure(
    damage,
):
    original = _source_dependency_cell()
    if damage == "missing_anchor":
        source = "x = 1\ny = 2\n"
    elif damage == "partial_guard_flag":
        source = original + "\n_skip_notebook_installs = True\n"
    elif damage == "partial_guard_env":
        source = original + '\nos.environ.get("IDD_SKIP_NOTEBOOK_INSTALLS")\n'
    elif damage == "corrupted_postcondition":
        patched = apply_notebook_install_guard_patch(original)
        source = patched.replace(
            "Skipping in-notebook dependency installation;", "hello"
        )
    elif damage == "inverted_guard":
        source = apply_notebook_install_guard_patch(original).replace(
            "if _skip_notebook_installs:", "if not _skip_notebook_installs:", 1
        )
    elif damage == "duplicate_marker":
        source = (
            apply_notebook_install_guard_patch(original) + "\n# PATCH: P2-SKIP-INSTALLS"
        )
    else:  # multiple_anchors
        source = original + "\n" + original
    with pytest.raises(RequiredPatchError, match="P2-SKIP-INSTALLS"):
        apply_notebook_install_guard_patch(source)


def test_generated_dependency_cell_contains_skip_contract(generated_notebook):
    nb = generated_notebook["notebook"]
    assert len(nb["cells"]) == 99
    c4 = nb["cells"][4]
    src4 = "".join(c4["source"])
    assert "# PATCH: P2-SKIP-INSTALLS" in src4
    assert "IDD_SKIP_NOTEBOOK_INSTALLS" in src4
    assert "_skip_notebook_installs" in src4
    assert "Skipping in-notebook dependency installation;" in src4
    assert not any(re.match(r"^\s*!pip\b", line) for line in src4.splitlines())
    # Verify the cell parses as valid Python AST
    ast.parse(src4)


@pytest.mark.parametrize("skip_value", ["1", " TRUE ", "yes", "on", "0", "false", ""])
@pytest.mark.parametrize("use_local_llm", [False, True])
def test_runtime_export_install_guard_matches_notebook(
    monkeypatch, skip_value, use_local_llm
):
    marker = "# PATCH: P2-SKIP-INSTALLS"
    end = "# Optional: Use pre-release versions"
    notebook_source = apply_notebook_install_guard_patch(_source_dependency_cell())
    export_source = (REPO_ROOT / "intelligentdatadetective_beta_v5.py").read_text(
        encoding="utf-8"
    )
    notebook_guard = notebook_source.split(marker, 1)[1].split(end, 1)[0].strip()
    export_guard = export_source.split(marker, 1)[1].split(end, 1)[0].strip()
    assert export_guard == notebook_guard

    monkeypatch.setenv("IDD_SKIP_NOTEBOOK_INSTALLS", skip_value)
    check_call = MagicMock()
    exec(
        export_guard,
        {
            "os": os,
            "sys": sys,
            "subprocess": SimpleNamespace(check_call=check_call),
            "use_local_llm": use_local_llm,
        },
    )
    expected_calls = (
        0
        if skip_value.strip().lower() in {"1", "true", "yes", "on"}
        else 1 + use_local_llm
    )
    assert check_call.call_count == expected_calls


def test_runner_exports_skip_notebook_installs_to_child_process(monkeypatch):
    import run_notebook_live

    monkeypatch.delenv("IDD_SKIP_NOTEBOOK_INSTALLS", raising=False)
    skip_val = run_notebook_live.configure_skip_notebook_installs()
    assert skip_val == "1"
    assert os.environ.get("IDD_SKIP_NOTEBOOK_INSTALLS") == skip_val

    child_val = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import os; print(os.environ.get('IDD_SKIP_NOTEBOOK_INSTALLS', 'MISSING'))",
        ],
        text=True,
    )
    assert child_val.strip() == skip_val


def test_kernel_preflight_checks_notebook_scientific_submodules(monkeypatch):
    import run_notebook_live

    captured = {}
    modules = [
        "numpy",
        "pandas",
        "scipy.stats",
        "sklearn.preprocessing",
        "matplotlib.pyplot",
        "matplotlib.figure",
    ]

    class FakeNotebookClient:
        def __init__(self, notebook, **kwargs):
            self.notebook = notebook
            captured["code"] = notebook.cells[0]["source"]

        def execute(self):
            result = {name: {"ok": True, "version": "test"} for name in modules}
            flag = os.environ.get("IDD_SKIP_NOTEBOOK_INSTALLS")
            self.notebook.cells[0]["outputs"] = [
                {
                    "text": "SCIENTIFIC_STACK_PREFLIGHT="
                    + json.dumps(
                        {
                            "modules": result,
                            "install_flag": flag,
                            "installs_skipped": (flag or "").strip().lower()
                            in {"1", "true", "yes", "on"},
                        }
                    )
                }
            ]

    fake_nbformat = SimpleNamespace(
        v4=SimpleNamespace(
            new_notebook=lambda: SimpleNamespace(cells=[]),
            new_code_cell=lambda source: {"source": source, "outputs": []},
        )
    )
    fake_nbclient = SimpleNamespace(NotebookClient=FakeNotebookClient)
    monkeypatch.setitem(sys.modules, "nbformat", fake_nbformat)
    monkeypatch.setitem(sys.modules, "nbclient", fake_nbclient)

    assert run_notebook_live.probe_kernel_scientific_stack("python3")
    assert "importlib.import_module(name)" in captured["code"]
    for module in modules:
        assert repr(module) in captured["code"]


@pytest.mark.parametrize("nbclient_available", [False, True])
def test_resume_preflight_failure_clears_flag(
    monkeypatch, tmp_path, nbclient_available
):
    import run_notebook_live

    (tmp_path / "current_run_thread_id.txt").write_text("thread-1", encoding="utf-8")
    (tmp_path / "checkpoints.sqlite").touch()
    monkeypatch.setattr(run_notebook_live, "REPO_ROOT", tmp_path)
    monkeypatch.delenv("IDD_SKIP_NOTEBOOK_INSTALLS", raising=False)
    monkeypatch.setattr(sys, "argv", ["run_notebook_live.py", "--resume"])
    monkeypatch.setattr(run_notebook_live, "load_api_key", lambda: "")
    monkeypatch.setattr(run_notebook_live, "load_langsmith_env", lambda: {})
    monkeypatch.setattr(run_notebook_live, "check_nbclient", lambda: nbclient_available)
    monkeypatch.setattr(run_notebook_live, "select_kernel_name", lambda: "python3")
    monkeypatch.setattr(
        run_notebook_live, "probe_kernel_scientific_stack", lambda _: False
    )

    with pytest.raises(SystemExit) as exc:
        run_notebook_live.main()
    assert exc.value.code == 1
    assert not (tmp_path / "_idd_resume.flag").exists()


@pytest.mark.parametrize(
    "skip_value", [None, "1", " TRUE ", "yes", "on", "0", "false", ""]
)
def test_live_runner_preflight_respects_install_override(
    monkeypatch, tmp_path, skip_value
):
    import run_notebook_live

    if skip_value is None:
        monkeypatch.delenv("IDD_SKIP_NOTEBOOK_INSTALLS", raising=False)
    else:
        monkeypatch.setenv("IDD_SKIP_NOTEBOOK_INSTALLS", skip_value)
    monkeypatch.setattr(run_notebook_live, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_notebook_live.py"])
    monkeypatch.setattr(run_notebook_live, "load_api_key", lambda: "")
    monkeypatch.setattr(run_notebook_live, "load_langsmith_env", lambda: {})
    monkeypatch.setattr(run_notebook_live, "check_nbclient", lambda: True)
    monkeypatch.setattr(run_notebook_live, "select_kernel_name", lambda: "python3")
    probe = MagicMock(return_value=False)
    execute = MagicMock(return_value=({}, [], None))
    monkeypatch.setattr(run_notebook_live, "probe_kernel_scientific_stack", probe)
    monkeypatch.setattr(run_notebook_live, "execute_notebook", execute)
    monkeypatch.setattr(
        run_notebook_live, "extract_output_paths_from_notebook", lambda _: []
    )
    monkeypatch.setattr(run_notebook_live, "scan_artifacts", lambda: {})
    monkeypatch.setattr(run_notebook_live, "print_artifact_summary", lambda *_: True)

    installs_skipped = skip_value is None or skip_value.strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    with pytest.raises(SystemExit) as exc:
        run_notebook_live.main()
    assert exc.value.code == (1 if installs_skipped else 0)
    if installs_skipped:
        probe.assert_called_once_with("python3")
        execute.assert_not_called()
    else:
        probe.assert_not_called()
        execute.assert_called_once_with(resume=False)


def _source_dataframe_registry_cell():
    nb = json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        if "class DataFrameRegistry:" in src:
            return src
    raise ValueError("DataFrameRegistry cell not found in source notebook")


@pytest.mark.parametrize("registry_count", [0, 2])
def test_patcher_rejects_missing_or_duplicate_registry_cells(
    monkeypatch, tmp_path, registry_count
):
    import _patch_notebook

    notebook = json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf-8"))
    registry_cells = [
        cell
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
        and "class DataFrameRegistry:" in _patch_notebook.join_source(cell["source"])
    ]
    assert len(registry_cells) == 1
    if registry_count == 0:
        notebook["cells"].remove(registry_cells[0])
    else:
        notebook["cells"].append(registry_cells[0])
    input_path = tmp_path / "input.ipynb"
    output_path = tmp_path / "output.ipynb"
    input_path.write_text(json.dumps(notebook), encoding="utf-8")
    monkeypatch.setattr(_patch_notebook, "INPUT_NB", input_path)
    monkeypatch.setattr(_patch_notebook, "OUTPUT_NB", output_path)

    with pytest.raises(
        RequiredPatchError,
        match=f"expected 1 DataFrameRegistry target cell, found {registry_count}",
    ):
        _patch_notebook.main()
    assert not output_path.exists()


def test_apply_dataframe_registry_path_binding_patch_complete_and_idempotent():
    original = _source_dataframe_registry_cell()
    patched = apply_dataframe_registry_path_binding_patch(original)
    assert patched != original
    assert "# PATCH: P3-DF-REG-PATH" in patched
    assert patched.count("path = self._norm_path(raw_path)") == 2
    # Verify idempotence
    assert apply_dataframe_registry_path_binding_patch(patched) == patched
    # Verify AST is valid
    ast.parse(patched)


@pytest.mark.parametrize(
    "damage",
    [
        "missing_anchor",
        "multiple_anchors",
        "corrupted_postcondition",
        "duplicate_marker",
        "extra_binding",
        "changed_condition",
    ],
)
def test_apply_dataframe_registry_path_binding_patch_rejects_missing_or_partial_structure(
    damage,
):
    original = _source_dataframe_registry_cell()
    if damage == "missing_anchor":
        source = "class DataFrameRegistry:\n    pass\n"
    elif damage == "multiple_anchors":
        source = original + "\n" + original
    else:
        patched = apply_dataframe_registry_path_binding_patch(original)
        if damage == "corrupted_postcondition":
            source = patched.replace(
                "path = self._norm_path(raw_path)  # PATCH: P3-DF-REG-PATH",
                "# PATCH: P3-DF-REG-PATH",
            )
        elif damage == "duplicate_marker":
            source = patched + "\n# PATCH: P3-DF-REG-PATH"
        elif damage == "extra_binding":
            source = patched + "\npath = self._norm_path(raw_path)"
        else:
            source = patched.replace(
                "if df is None and not path.exists():",
                "if df is not None and not path.exists():",
                1,
            )
    with pytest.raises(RequiredPatchError, match="P3-DF-REG-PATH"):
        apply_dataframe_registry_path_binding_patch(source)


def test_generated_dataframe_registry_cell_registers_dataframe(
    generated_notebook, tmp_path
):
    import pandas as pd

    nb = generated_notebook["notebook"]
    reg_cell_src = None
    is_canonical = False
    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        if "# PATCH: CP4-CANONICAL-REGISTRY" in src:
            reg_cell_src = src
            is_canonical = True
            break
        elif "class DataFrameRegistry:" in src:
            reg_cell_src = src
            break
    assert reg_cell_src is not None
    if not is_canonical:
        assert "# PATCH: P3-DF-REG-PATH" in reg_cell_src

    # Compile and execute DataFrameRegistry in an isolated namespace
    import uuid
    from collections import OrderedDict
    from idd_core import BaseNoExtrasModel, DataVisualization, Field, Literal

    ns = {
        "WORKING_DIRECTORY": tmp_path,
        "PathlibPath": Path,
        "pd": pd,
        "uuid": uuid,
        "os": os,
        "OrderedDict": OrderedDict,
        "Dict": Dict,
        "Optional": Optional,
        "List": List,
        "Union": Union,
        "BaseNoExtrasModel": BaseNoExtrasModel,
        "DataVisualization": DataVisualization,
        "Field": Field,
        "Literal": Literal,
    }
    exec(reg_cell_src, ns)

    reg = ns["get_global_df_registry"]()
    df = pd.DataFrame({"col_a": [10, 20, 30], "col_b": ["x", "y", "z"]})
    test_csv = tmp_path / "orders.csv"
    df.to_csv(test_csv, index=False)

    # 1. Register with df and explicit raw_path (the exact call from Cell 49)
    res_id1 = reg.register_dataframe(df, "test_orders", str(test_csv))
    assert res_id1 == "test_orders"
    retrieved1 = reg.get_dataframe("test_orders")
    assert retrieved1 is not None
    assert len(retrieved1) == 3

    # 2. Register with df and NO raw_path (triggers default WORKING_DIRECTORY path)
    res_id2 = reg.register_dataframe(df, "test_memory_only")
    assert res_id2 == "test_memory_only"
    retrieved2 = reg.get_dataframe("test_memory_only")
    assert retrieved2 is not None
    assert len(retrieved2) == 3


def test_retained_registry_path_patch_is_idempotent_and_rejects_corruption():
    original = _source_dataframe_registry_cell()
    patched = apply_dataframe_registry_retained_path_patch(original)
    assert apply_dataframe_registry_retained_path_patch(patched) == patched
    with pytest.raises(RequiredPatchError, match="P3-RETAINED-PATH"):
        apply_dataframe_registry_retained_path_patch(
            patched.replace('"raw_path": str(path)', '"raw_path": str(raw_path)', 1)
        )


@pytest.fixture(params=["notebook", "textual_export"])
def production_registry(request, generated_notebook, tmp_path):
    import threading
    import uuid
    from collections import OrderedDict
    import pandas as pd

    if request.param == "notebook":
        reg_cell = next(
            "".join(cell["source"])
            for cell in generated_notebook["notebook"]["cells"]
            if cell.get("cell_type") == "code"
            and "# PATCH: CP4-CANONICAL-REGISTRY" in "".join(cell["source"])
        )
        ns = {}
        exec(reg_cell, ns)
        reg = ns["DataFrameRegistry"](data_dir=tmp_path)
        reg._is_canonical_idd = True
        return reg
    else:
        source = (REPO_ROOT / "intelligentdatadetective_beta_v5.py").read_text(
            encoding="utf-8"
        )
        # The textual export is not importable; compile only the real registry class.
        registry_source = source.split("class DataFrameRegistry:", 1)[1]
        lines = []
        for line in registry_source.splitlines():
            if line and not line[0].isspace():
                break
            lines.append(line)
        node = ast.parse("class DataFrameRegistry:" + "\n".join(lines)).body[0]
        namespace = {
            "threading": threading,
            "uuid": uuid,
            "OrderedDict": OrderedDict,
            "pd": pd,
            "PathlibPath": Path,
            "WORKING_DIRECTORY": tmp_path,
            "Dict": Dict,
            "Optional": Optional,
            "List": List,
            "os": os,
            "logging": logging,
        }
        exec(
            compile(
                ast.Module(body=[node], type_ignores=[]),
                "<production_registry>",
                "exec",
            ),
            namespace,
        )
        reg = namespace["DataFrameRegistry"]()
        reg._is_canonical_idd = False
        return reg


@pytest.mark.parametrize("explicit_path", [False, True])
def test_production_registry_new_id_paths(production_registry, tmp_path, explicit_path):
    import pandas as pd

    df = pd.DataFrame({"value": [1, 2]})
    is_canonical = getattr(production_registry, "_is_canonical_idd", False)
    if is_canonical and not explicit_path:
        # Canonical registry writes auto-generated backing storage (.pkl in data_dir)
        assert production_registry.register_dataframe(df, "new") == "new"
        actual_path = Path(production_registry.get_raw_path_from_id("new"))
        assert actual_path.is_file()
        assert production_registry.registry["new"]["raw_path"] == str(actual_path)
        pd.testing.assert_frame_equal(production_registry.get_dataframe("new"), df)
        # Verify reload from disk on cache eviction
        production_registry.cache.clear()
        production_registry.registry["new"]["df"] = None
        pd.testing.assert_frame_equal(
            production_registry.get_dataframe("new", load_if_not_exists=True), df
        )
    else:
        path = tmp_path / ("explicit.csv" if explicit_path else "new.csv")
        kwargs = {"raw_path": str(path)} if explicit_path else {}
        assert production_registry.register_dataframe(df, "new", **kwargs) == "new"
        assert path.is_file()
        assert production_registry.registry["new"]["raw_path"] == str(path)
        assert production_registry.get_raw_path_from_id("new") == str(path)
        pd.testing.assert_frame_equal(production_registry.get_dataframe("new"), df)


@pytest.mark.parametrize("raw_path", ["", None, "explicit.csv"])
@pytest.mark.parametrize("with_dataframe", [False, True])
def test_production_registry_existing_id_paths(
    production_registry, tmp_path, raw_path, with_dataframe
):
    import pandas as pd

    df = pd.DataFrame({"value": [1]})
    original_path = tmp_path / "original.csv"
    production_registry.register_dataframe(df, "existing", str(original_path))
    updated = pd.DataFrame({"value": [2]}) if with_dataframe else None
    explicit = str(tmp_path / raw_path) if raw_path else raw_path
    production_registry.register_dataframe(updated, "existing", explicit)
    is_canonical = getattr(production_registry, "_is_canonical_idd", False)
    if is_canonical and not raw_path and with_dataframe:
        # In canonical registry, updating with dataframe without explicit raw_path
        # writes to owned backing storage in data_dir, preserving original_path as source
        expected = Path(production_registry.get_raw_path_from_id("existing"))
        assert expected.is_file()
        assert production_registry.registry["existing"]["raw_path"] == str(expected)
        # Verify original user file was not overwritten
        assert pd.read_csv(original_path)["value"].iloc[0] == 1
    elif (
        is_canonical and raw_path and not with_dataframe and not Path(explicit).exists()
    ):
        # Canonical registry validates that reload source path exists when df is None;
        # if file does not exist, registration is rejected and original path is preserved
        expected = original_path
        assert production_registry.registry["existing"]["raw_path"] == str(expected)
        assert production_registry.get_raw_path_from_id("existing") == str(expected)
    elif raw_path:
        expected = tmp_path / raw_path
        assert production_registry.registry["existing"]["raw_path"] == str(expected)
        assert production_registry.get_raw_path_from_id("existing") == str(expected)
    elif with_dataframe:
        expected = tmp_path / "existing.csv"
        pd.testing.assert_frame_equal(pd.read_csv(expected), updated)
        assert production_registry.registry["existing"]["raw_path"] == str(expected)
        assert production_registry.get_raw_path_from_id("existing") == str(expected)
    else:
        expected = original_path
        assert production_registry.registry["existing"]["raw_path"] == str(expected)
        assert production_registry.get_raw_path_from_id("existing") == str(expected)
    if updated is not None:
        pd.testing.assert_frame_equal(
            production_registry.get_dataframe("existing"), updated
        )


@pytest.mark.parametrize("with_dataframe", [False, True])
def test_production_registry_relative_path_reload_after_chdir(
    production_registry, tmp_path, monkeypatch, with_dataframe
):
    import pandas as pd

    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame({"value": [3, 4]})
    original_path = tmp_path / "relative.csv"
    df.to_csv(original_path, index=False)
    production_registry.register_dataframe(
        df if with_dataframe else None, "relative", "relative.csv"
    )
    assert production_registry.registry["relative"]["raw_path"] == str(original_path)
    assert production_registry.get_raw_path_from_id("relative") == str(original_path)
    production_registry.cache.clear()
    production_registry.registry["relative"]["df"] = None
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    pd.testing.assert_frame_equal(
        production_registry.get_dataframe("relative", load_if_not_exists=True), df
    )


def _supervisor_message_statements(source):
    function = _function_node(source, "make_supervisor_node")
    append_sites = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Expr)
        and "agent_rq_msgs.append(" in ast.unparse(node)
        and "this_last_agent_reply_msg" in ast.unparse(node)
    ]
    conversion_sites = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.If)
        and "isinstance(agent_msg," in ast.unparse(node.test)
        and "corresponding_agent_msg" in ast.unparse(node)
    ]
    assert len(append_sites) == 1
    assert len(conversion_sites) == 2
    return append_sites[0], conversion_sites


def _execute_message_statement(statement, **values):
    namespace = {
        "AIMessage": AIMessage,
        "HumanMessage": HumanMessage,
        "ToolMessage": ToolMessage,
        **values,
    }
    module = ast.Module(body=[statement], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, "<supervisor_message>", "exec"), namespace)
    return namespace


def _has_orphaned_tool_call(messages):
    calls = {call["id"] for msg in messages for call in msg.get("tool_calls", [])}
    outputs = {msg["tool_call_id"] for msg in messages if msg["role"] == "tool"}
    return bool(calls - outputs or outputs - calls)


def test_generated_supervisor_model_messages_have_safe_roles_and_tool_linkage(
    generated_notebook,
):
    original_append, original_conversions = _supervisor_message_statements(
        _source_supervisor()
    )
    generated_source = _cell_source(
        generated_notebook["notebook"], "make_supervisor_node"
    )
    patched_append, patched_conversions = _supervisor_message_statements(
        generated_source
    )

    def append_reply(statement):
        values = _execute_message_statement(
            statement,
            agent_rq_msgs=[],
            this_last_agent_reply_msg="worker finished",
            this_last_agent_id="analyst",
        )
        return values["agent_rq_msgs"][0]

    assert (
        convert_to_openai_messages([append_reply(original_append)])[0]["role"]
        == "assistant"
    )
    appended = convert_to_openai_messages([append_reply(patched_append)])
    assert appended == [
        {
            "role": "user",
            "name": "analyst",
            "content": "[Agent Tool Output]: worker finished",
        }
    ]

    orphaned_call = AIMessage(
        content="worker requested tool",
        name="analyst",
        tool_calls=[{"name": "inspect_data", "args": {}, "id": "worker-call-1"}],
    )
    orphaned_output = ToolMessage(
        content="tool result", tool_call_id="missing-call", name="analyst"
    )
    for old_site, new_site in zip(original_conversions, patched_conversions):
        old = _execute_message_statement(old_site, agent_msg=orphaned_call)[
            "corresponding_agent_msg"
        ]
        assert _has_orphaned_tool_call(convert_to_openai_messages([old]))
        for worker_message in (orphaned_call, orphaned_output):
            normalized = _execute_message_statement(new_site, agent_msg=worker_message)[
                "corresponding_agent_msg"
            ]
            payload = convert_to_openai_messages([normalized])
            assert len(payload) == 1
            assert payload[0]["role"] == "user"
            assert payload[0]["name"] == "analyst"
            assert not _has_orphaned_tool_call(payload)


def _create_dummy_png(path: Path, color=(200, 50, 50)):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (120, 80), color=color)
    img.save(str(path), format="PNG")


class DummyRuntime:
    def __init__(self, base_dir: Path):
        self.run_dir = str(base_dir)
        self.artifacts_dir = str(base_dir)


class DummyNextAgentMetadata:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class DummyCommand:
    def __init__(self, goto=None, update=None):
        self.goto = goto
        self.update = update or {}

    def get(self, key, default=None):
        return self.update.get(key, default)

    def __getitem__(self, key):
        return self.update[key]


def _compile_report_packager_node(notebook, base_dir: Path, mock_safe_invoke=None):
    source = _cell_source(notebook, "report_packager_node")
    function = _function_node(source, "report_packager_node")
    helpers = [
        _function_node(source, name)
        for name in ("_cp5_report_inventory", "_cp5_report_runtime_context")
    ]
    module = ast.Module(body=[*helpers, function], type_ignores=[])
    ast.fix_missing_locations(module)
    code = compile(module, "<report_packager_node>", "exec")

    logger = logging.getLogger("test_report_packager")
    runtime = DummyRuntime(base_dir)

    if mock_safe_invoke is None:

        def mock_safe_invoke(agent, payload, config=None):
            return {
                "structured_response": ReportResults(
                    markdown_report_path="",
                    html_report_path="",
                    pdf_report_path="",
                    reply_msg_to_supervisor="Done draft",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                "messages": [
                    AIMessage(
                        content="Report Packager finished draft.",
                        name="report_packager",
                    )
                ],
            }

    ns = {
        "Optional": Optional,
        "List": List,
        "Dict": Dict,
        "Any": Any,
        "Union": Union,
        "State": dict,
        "sample_prompt_text": "sample prompt",
        "ReportOutline": ReportOutline,
        "Section": Section,
        "DataVisualization": DataVisualization,
        "VisualizationResults": VisualizationResults,
        "ReportResults": ReportResults,
        "NextAgentMetadata": DummyNextAgentMetadata,
        "Command": DummyCommand,
        "AIMessage": AIMessage,
        "HumanMessage": HumanMessage,
        "SendAgentMessage": AIMessage,
        "ChatPromptTemplate": ChatPromptTemplate,
        "MessagesPlaceholder": MessagesPlaceholder,
        "report_generator_prompt_template": ChatPromptTemplate.from_messages(
            [("system", "Task: {report_task}")]
        ),
        "report_generator_tools": [],
        "DEFAULT_TOOLING_GUIDELINES": "guidelines",
        "enhanced_retrieve_mem": lambda s: "memories",
        "get_global_df_registry": lambda: None,
        "_safe_report_packager_invoke": mock_safe_invoke,
        "report_packager_agent": object(),
        "_resolve_artifact_path": _resolve_artifact_path,
        "_get_artifacts_base": _get_artifacts_base,
        "_is_subpath": _is_subpath,
        "update_memory_with_kind": lambda *args, **kwargs: None,
        "in_memory_store": None,
        "get_store": lambda: None,
        "_pl_logger": logger,
        "WORKING_DIRECTORY": base_dir,
        "RUNTIME": runtime,
        "PathlibPath": Path,
        "os": os,
        "re": re,
    }
    exec(code, ns)
    return ns["report_packager_node"]


def _compile_file_writer_node(
    notebook, base_dir: Path, mock_finalizer=None, mock_fw_agent=None
):
    source = _cell_source(notebook, "file_writer_node")
    function = _function_node(source, "file_writer_node")
    module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(module)
    code = compile(module, "<file_writer_node>", "exec")

    logger = logging.getLogger("test_file_writer")
    runtime = DummyRuntime(base_dir)

    if mock_fw_agent is None:
        mock_fw_agent = MagicMock()
        mock_fw_agent.invoke.side_effect = AssertionError(
            "Fallback file_writer_agent was invoked!"
        )

    ns = {
        "Optional": Optional,
        "List": List,
        "Dict": Dict,
        "Any": Any,
        "Union": Union,
        "State": dict,
        "sample_prompt_text": "sample prompt",
        "get_global_df_registry": lambda: None,
        "file_writer_tools": [],
        "ReportResults": ReportResults,
        "VisualizationResults": VisualizationResults,
        "ListOfFiles": ListOfFiles,
        "FileResult": FileResult,
        "_normalize_meta": lambda x: x or {},
        "enhanced_retrieve_mem": lambda s: "memories",
        "ChatPromptTemplate": ChatPromptTemplate,
        "MessagesPlaceholder": MessagesPlaceholder,
        "DEFAULT_TOOLING_GUIDELINES": "guidelines",
        "HumanMessage": HumanMessage,
        "AIMessage": AIMessage,
        "SendAgentMessage": AIMessage,
        "PathlibPath": Path,
        "os": os,
        "re": re,
        "_pl_logger": logger,
        "RUNTIME": runtime,
        "WORKING_DIRECTORY": base_dir,
        "create_agent": lambda *args, **kwargs: mock_finalizer,
        "file_writer_llm": object(),
        "InMemorySaver": lambda: None,
        "in_memory_store": None,
        "ToolStrategy": lambda x: x,
        "_make_unknown_tool_guard": lambda *args: None,
        "file_writer_agent": mock_fw_agent,
        "_resolve_artifact_path": _resolve_artifact_path,
        "_get_artifacts_base": _get_artifacts_base,
        "_is_subpath": _is_subpath,
    }
    prompt_source = "".join(notebook["cells"][25]["source"])
    prompt_assignment = next(
        node
        for node in ast.parse(prompt_source).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "file_writer_prompt_template"
            for t in node.targets
        )
    )
    exec(
        compile(
            ast.Module(body=[prompt_assignment], type_ignores=[]),
            "<generated file writer prompt>",
            "exec",
        ),
        ns,
    )
    exec(code, ns)
    return ns["file_writer_node"]


def test_report_renderer_runtime_with_actual_files(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart_rev.png"
    fig2 = viz_dir / "chart_growth.png"
    fig3 = viz_dir / "chart_churn.png"
    _create_dummy_png(fig1, (10, 100, 200))
    _create_dummy_png(fig2, (20, 150, 50))
    _create_dummy_png(fig3, (200, 50, 10))

    report_packager_node = _compile_report_packager_node(
        generated_notebook["notebook"], tmp_path
    )

    dv1 = DataVisualization(
        path="visualizations/chart_rev.png",
        visualization_id="chart_rev",
        visualization_type="bar",
        visualization_description="Revenue comparison",
        visualization_style="seaborn",
        visualization_title="Revenue By Region",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path="visualizations/chart_growth.png",
        visualization_id="chart_growth",
        visualization_type="line",
        visualization_description="Quarterly Growth",
        visualization_style="seaborn",
        visualization_title="Quarterly Growth",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    sec1 = Section(
        name="Regional Performance",
        section_num=1,
        description="Regional numbers",
        goals=["evaluate revenue"],
        data_signals=["regional_sales"],
        expected_figures=[dv1],
        content=(
            "As discussed in detail, the northern regional business sector showed "
            "unprecedented growth of 15% during the third fiscal quarter, surpassing "
            "all projected metrics and establishing strong market leadership across "
            "all product divisions. This comprehensive analysis evaluates revenue "
            "trends, customer acquisition rates, and margin expansions across sectors."
        ),
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    sec2 = Section(
        name="Growth Trends",
        section_num=2,
        description="Growth trends over quarters",
        goals=["evaluate growth"],
        data_signals=["quarterly_growth"],
        expected_figures=[dv2],
        content=(
            "Quarterly growth shows solid upward momentum across all operational sectors. "
            "Increased investment in core product capability and enhanced distribution "
            "networks contributed significantly to sustainable profitability and long-term "
            "customer retention. Forward-looking indicators suggest continued resilience "
            "in the coming quarters, supporting overall strategic objectives."
        ),
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    dv3 = DataVisualization(
        path="visualizations/chart_churn.png",
        visualization_id="chart_churn",
        visualization_type="scatter",
        visualization_description="Churn analysis",
        visualization_style="seaborn",
        visualization_title="Customer Churn Analysis",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )

    state = {
        "messages": [HumanMessage(content="Generate report", name="supervisor")],
        "final_turn_msgs_list": [
            HumanMessage(content="Generate report", name="supervisor")
        ],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
        "report_outline": ReportOutline(
            name="Executive Summary",
            section_num=0,
            description="Overview",
            goals=["summary"],
            data_signals_needed={},
            data_signals_available=[],
            expected_figures=[],
            word_target=300,
            title="Quarterly Performance Analysis",
            sections=[],
            reply_msg_to_supervisor="outline ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [sec1, sec2],
        "written_sections": [
            f"## Regional Performance\n\n{sec1.content}",
            f"## Growth Trends\n\n{sec2.content}",
        ],
        "visualization_results": VisualizationResults(
            visualizations=[dv3],
            reply_msg_to_supervisor="viz ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
    }

    res = report_packager_node(state)
    assert res.get("report_generator_complete") is True

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"

    assert md_file.is_file() and md_file.stat().st_size > 0
    assert html_file.is_file() and html_file.stat().st_size > 0
    assert pdf_file.is_file() and pdf_file.stat().st_size > 0

    embed_checks = check_embeds(md_file, html_file)
    for check in embed_checks:
        assert check.passed, f"Embed check failed: {check.name} ({check.detail})"

    pdf_check = check_pdf(pdf_file)
    assert pdf_check.passed, f"PDF check failed: {pdf_check.detail}"

    html_content = html_file.read_text(encoding="utf-8")
    md_content = md_file.read_text(encoding="utf-8")
    assert "../visualizations/chart_rev.png" in html_content
    assert "\\" not in re.findall(r'<img[^>]+src="([^">]+)"', html_content)[0]
    assert "\\" not in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md_content)[0]


def test_report_renderer_figure_deduplication(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart_dup.png"
    fig2 = viz_dir / "chart_2.png"
    fig3 = viz_dir / "chart_3.png"
    _create_dummy_png(fig1, (10, 100, 200))
    _create_dummy_png(fig2, (20, 150, 50))
    _create_dummy_png(fig3, (200, 50, 10))

    report_packager_node = _compile_report_packager_node(
        generated_notebook["notebook"], tmp_path
    )

    dv1 = DataVisualization(
        path="visualizations/chart_dup.png",
        visualization_id="chart_dup",
        visualization_type="bar",
        visualization_description="Duplicate Chart",
        visualization_style="seaborn",
        visualization_title="Duplicate Chart Title",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path="visualizations/chart_2.png",
        visualization_id="chart_2",
        visualization_type="line",
        visualization_description="Chart 2",
        visualization_style="seaborn",
        visualization_title="Chart 2 Title",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv3 = DataVisualization(
        path="visualizations/chart_3.png",
        visualization_id="chart_3",
        visualization_type="scatter",
        visualization_description="Chart 3",
        visualization_style="seaborn",
        visualization_title="Chart 3 Title",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    sec1 = Section(
        name="Dup Section",
        section_num=1,
        description="Duplicate chart section",
        goals=["test deduplication"],
        data_signals=["signals"],
        expected_figures=[dv1, dv2, dv3],
        content="This is section content with enough text to describe the duplicate chart scenario.",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )

    state = {
        "messages": [HumanMessage(content="Generate report", name="supervisor")],
        "final_turn_msgs_list": [
            HumanMessage(content="Generate report", name="supervisor")
        ],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
        "report_outline": ReportOutline(
            name="Summary",
            section_num=0,
            description="Overview",
            goals=["summary"],
            data_signals_needed={},
            data_signals_available=[],
            expected_figures=[],
            word_target=100,
            title="Deduplication Report",
            sections=[],
            reply_msg_to_supervisor="outline ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [sec1],
        "written_sections": [f"## Dup Section\n\n{sec1.content}"],
        "visualization_results": VisualizationResults(
            visualizations=[dv1, dv2, dv3],
            reply_msg_to_supervisor="viz ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), "visualizations/chart_dup.png", str(fig2), str(fig3)],
    }

    res = report_packager_node(state)
    assert res.get("report_generator_complete") is True

    md_content = (reports_dir / "final_report.md").read_text(encoding="utf-8")
    html_content = (reports_dir / "final_report.html").read_text(encoding="utf-8")

    md_matches = re.findall(r"chart_dup\.png", md_content)
    html_matches = re.findall(r"chart_dup\.png", html_content)
    assert (
        len(md_matches) == 1
    ), f"Expected chart_dup.png once in markdown, got {len(md_matches)}"
    assert (
        len(html_matches) == 1
    ), f"Expected chart_dup.png once in html, got {len(html_matches)}"


def test_report_renderer_preserves_and_normalizes_preexisting_markdown_images(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart_existing.png"
    fig2 = viz_dir / "chart_existing_2.png"
    fig3 = viz_dir / "chart_existing_3.png"
    _create_dummy_png(fig1, (10, 100, 200))
    _create_dummy_png(fig2, (20, 150, 50))
    _create_dummy_png(fig3, (200, 50, 10))

    report_packager_node = _compile_report_packager_node(
        generated_notebook["notebook"], tmp_path
    )

    dv1 = DataVisualization(
        path="visualizations/chart_existing.png",
        visualization_id="chart_existing",
        visualization_type="bar",
        visualization_description="Existing Chart",
        visualization_style="seaborn",
        visualization_title="Existing Chart Title",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path="visualizations/chart_existing_2.png",
        visualization_id="chart_existing_2",
        visualization_type="line",
        visualization_description="Existing Chart 2",
        visualization_style="seaborn",
        visualization_title="Existing Chart 2 Title",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv3 = DataVisualization(
        path="visualizations/chart_existing_3.png",
        visualization_id="chart_existing_3",
        visualization_type="scatter",
        visualization_description="Existing Chart 3",
        visualization_style="seaborn",
        visualization_title="Existing Chart 3 Title",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    preexisting_md = (
        "## Analysis Section\n\n"
        "Here is the chart:\n\n"
        f"![Existing Chart]({fig1})\n\n"
        f"![Existing Chart 2]({fig2})\n\n"
        f"![Existing Chart 3]({fig3})\n\n"
        + ("Substantive body text describing the visual observations in detail. " * 10)
    )

    state = {
        "messages": [HumanMessage(content="Generate report", name="supervisor")],
        "final_turn_msgs_list": [
            HumanMessage(content="Generate report", name="supervisor")
        ],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
        "report_outline": ReportOutline(
            name="Summary",
            section_num=0,
            description="Overview",
            goals=["summary"],
            data_signals_needed={},
            data_signals_available=[],
            expected_figures=[],
            word_target=100,
            title="Preexisting Image Report",
            sections=[],
            reply_msg_to_supervisor="outline ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [],
        "written_sections": [preexisting_md],
        "visualization_results": VisualizationResults(
            visualizations=[dv1, dv2, dv3],
            reply_msg_to_supervisor="viz ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
    }

    res = report_packager_node(state)
    assert res.get("report_generator_complete") is True

    md_content = (reports_dir / "final_report.md").read_text(encoding="utf-8")
    assert "../visualizations/chart_existing.png" in md_content
    assert md_content.count("chart_existing.png") == 1


def test_report_renderer_transactional_generation_and_stale_output(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart_t1.png"
    fig2 = viz_dir / "chart_t2.png"
    fig3 = viz_dir / "chart_t3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    dv1 = DataVisualization(
        path=str(fig1),
        visualization_id="t1",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 1",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path=str(fig2),
        visualization_id="t2",
        visualization_type="line",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 2",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv3 = DataVisualization(
        path=str(fig3),
        visualization_id="t3",
        visualization_type="scatter",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 3",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )

    stale_md = reports_dir / "final_report.md"
    stale_html = reports_dir / "final_report.html"
    stale_pdf = reports_dir / "final_report.pdf"

    stale_md.write_text("STALE MD CONTENT", encoding="utf-8")
    stale_html.write_text("STALE HTML CONTENT", encoding="utf-8")
    stale_pdf.write_text("STALE PDF CONTENT", encoding="utf-8")

    report_packager_node = _compile_report_packager_node(
        generated_notebook["notebook"], tmp_path
    )

    class MockPisaErr:
        err = 1

    monkeypatch.setattr(
        "xhtml2pdf.pisa.CreatePDF", lambda *args, **kwargs: MockPisaErr()
    )

    state = {
        "messages": [HumanMessage(content="Generate report", name="supervisor")],
        "final_turn_msgs_list": [
            HumanMessage(content="Generate report", name="supervisor")
        ],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
        "report_outline": ReportOutline(
            name="Summary",
            section_num=0,
            description="Overview",
            goals=["summary"],
            data_signals_needed={},
            data_signals_available=[],
            expected_figures=[],
            word_target=100,
            title="Failed Report",
            sections=[],
            reply_msg_to_supervisor="outline ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [],
        "written_sections": [
            f"## Section 1\n\n![F1]({fig1})\n\n![F2]({fig2})\n\n![F3]({fig3})\n\nSome text."
        ],
        "visualization_results": VisualizationResults(
            visualizations=[dv1, dv2, dv3],
            reply_msg_to_supervisor="viz ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
    }

    res = report_packager_node(state)
    assert res.get("report_generator_complete") is False

    assert stale_md.read_text(encoding="utf-8") == "STALE MD CONTENT"
    assert stale_html.read_text(encoding="utf-8") == "STALE HTML CONTENT"
    assert stale_pdf.read_text(encoding="utf-8") == "STALE PDF CONTENT"

    tmp_files = list(reports_dir.glob("_tmp_*"))
    assert len(tmp_files) == 0, f"Leftover temporary files found: {tmp_files}"


def test_file_writer_node_final_manifest_runtime(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart_rev.png"
    fig2 = viz_dir / "chart_growth.png"
    fig3 = viz_dir / "chart_churn.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    md_file.write_text(
        "# Final Report\n\n"
        f"![Rev](../visualizations/{fig1.name})\n"
        f"![Growth](../visualizations/{fig2.name})\n"
        f"![Churn](../visualizations/{fig3.name})\n",
        encoding="utf-8",
    )
    html_file.write_text(
        "<h1>Final Report</h1>\n"
        f'<img src="../visualizations/{fig1.name}">\n'
        f'<img src="../visualizations/{fig2.name}">\n'
        f'<img src="../visualizations/{fig3.name}">\n',
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    mock_fw_agent = MagicMock()
    mock_fw_agent.invoke.side_effect = AssertionError(
        "Ordinary write-agent fallback was invoked!"
    )

    fr_report = FileResult(
        write_success=True,
        file_path=str(html_file),
        file_type="html",
        file_name="final_report.html",
        file_description="Final HTML report",
        is_final_report=True,
        category_tag="report",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    fr_md = FileResult(
        write_success=True,
        file_path=str(md_file),
        file_type="markdown",
        file_name="final_report.md",
        file_description="Final MD report",
        is_final_report=False,
        category_tag="report",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    fr_pdf = FileResult(
        write_success=True,
        file_path=str(pdf_file),
        file_type="pdf",
        file_name="final_report.pdf",
        file_description="Final PDF report",
        is_final_report=False,
        category_tag="report",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    fr_v1 = FileResult(
        write_success=True,
        file_path=str(fig1),
        file_type="png",
        file_name="chart_rev.png",
        file_description="Chart Rev",
        is_final_report=False,
        category_tag="visualization",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    fr_v2 = FileResult(
        write_success=True,
        file_path=str(fig2),
        file_type="png",
        file_name="chart_growth.png",
        file_description="Chart Growth",
        is_final_report=False,
        category_tag="visualization",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    fr_v3 = FileResult(
        write_success=True,
        file_path=str(fig3),
        file_type="png",
        file_name="chart_churn.png",
        file_description="Chart Churn",
        is_final_report=False,
        category_tag="visualization",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    mock_manifest_result = ListOfFiles(
        files=[fr_report, fr_md, fr_pdf, fr_v1, fr_v2, fr_v3],
        reply_msg_to_supervisor="Manifest ready",
        finished_this_task=True,
        expect_reply=False,
    )

    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_finalizer.invoke.return_value = {
        "structured_response": mock_manifest_result,
        "messages": [AIMessage(content="Manifest ready", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
        mock_fw_agent=mock_fw_agent,
    )

    runtime = DummyRuntime(tmp_path)
    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=[
                DataVisualization(
                    path=str(fig1),
                    visualization_id="v1",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig2),
                    visualization_id="v2",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig3),
                    visualization_id="v3",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
            ],
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
        "written_sections": ["# Final Report\n\nContent"],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": runtime}},
    }

    res = file_writer_node(state)
    assert res.get("file_writer_complete") is True
    assert Path(res.get("final_report_path")).resolve() == html_file.resolve()
    mock_fw_agent.invoke.assert_not_called()


def test_file_writer_node_incomplete_manifest_missing_visualization(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    md_file.write_text("# Final Report", encoding="utf-8")
    html_file.write_text("<h1>Final Report</h1>", encoding="utf-8")
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    fig1 = viz_dir / "chart_rev.png"
    fig2 = viz_dir / "chart_growth.png"
    fig3 = viz_dir / "chart_missing.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    # fig3 is intentionally NOT created on disk

    mock_fw_agent = MagicMock()
    mock_fw_agent.invoke.side_effect = AssertionError(
        "Ordinary write-agent fallback was invoked!"
    )

    fr_report = FileResult(
        write_success=True,
        file_path=str(html_file),
        file_type="html",
        file_name="final_report.html",
        file_description="Final HTML report",
        is_final_report=True,
        category_tag="report",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    fr_md = FileResult(
        write_success=True,
        file_path=str(md_file),
        file_type="markdown",
        file_name="final_report.md",
        file_description="Final MD report",
        is_final_report=False,
        category_tag="report",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    fr_pdf = FileResult(
        write_success=True,
        file_path=str(pdf_file),
        file_type="pdf",
        file_name="final_report.pdf",
        file_description="Final PDF report",
        is_final_report=False,
        category_tag="report",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    fr_v1 = FileResult(
        write_success=True,
        file_path=str(fig1),
        file_type="png",
        file_name="chart_rev.png",
        file_description="Chart Rev",
        is_final_report=False,
        category_tag="visualization",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    fr_v2 = FileResult(
        write_success=True,
        file_path=str(fig2),
        file_type="png",
        file_name="chart_growth.png",
        file_description="Chart Growth",
        is_final_report=False,
        category_tag="visualization",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    fr_v3 = FileResult(
        write_success=True,
        file_path=str(fig3),
        file_type="png",
        file_name="chart_missing.png",
        file_description="Chart Missing",
        is_final_report=False,
        category_tag="visualization",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    mock_manifest_result = ListOfFiles(
        files=[fr_report, fr_md, fr_pdf, fr_v1, fr_v2, fr_v3],
        reply_msg_to_supervisor="Manifest ready",
        finished_this_task=True,
        expect_reply=False,
    )

    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_finalizer.invoke.return_value = {
        "structured_response": mock_manifest_result,
        "messages": [AIMessage(content="Manifest ready", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
        mock_fw_agent=mock_fw_agent,
    )

    runtime = DummyRuntime(tmp_path)
    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=[
                DataVisualization(
                    path=str(fig1),
                    visualization_id="v1",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig2),
                    visualization_id="v2",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig3),
                    visualization_id="v3",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
            ],
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
        "written_sections": ["# Final Report\n\nContent"],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": runtime}},
    }

    res = file_writer_node(state)
    assert res.get("file_writer_complete") is False


# --- Task B: Stale Markdown Source Selection Tests ---


def test_renderer_rejects_stale_canonical_markdown_source(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart_b1.png"
    fig2 = viz_dir / "chart_b2.png"
    fig3 = viz_dir / "chart_b3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    stale_md = reports_dir / "final_report.md"
    stale_md.write_text(
        "# STALE REPORT TITLE\n\nStale old report body", encoding="utf-8"
    )

    def mock_safe_invoke(agent, payload, config=None):
        return {
            "structured_response": ReportResults(
                markdown_report_path=str(stale_md),
                html_report_path="",
                pdf_report_path="",
                reply_msg_to_supervisor="Done draft",
                finished_this_task=True,
                expect_reply=False,
            ),
            "messages": [AIMessage(content="Packager done", name="report_packager")],
        }

    report_packager_node = _compile_report_packager_node(
        generated_notebook["notebook"], tmp_path, mock_safe_invoke=mock_safe_invoke
    )

    state = {
        "messages": [HumanMessage(content="Generate report", name="supervisor")],
        "final_turn_msgs_list": [
            HumanMessage(content="Generate report", name="supervisor")
        ],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
        "report_outline": ReportOutline(
            name="Summary",
            section_num=0,
            description="Overview",
            goals=["summary"],
            data_signals_needed={},
            data_signals_available=[],
            expected_figures=[],
            word_target=100,
            title="Fresh Report 2026",
            sections=[],
            reply_msg_to_supervisor="outline ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [],
        "written_sections": [
            "## Fresh Section\n\nAuthoritative draft text from written sections."
        ],
        "visualization_results": VisualizationResults(
            visualizations=[
                DataVisualization(
                    path=str(fig1),
                    visualization_id="b1",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig2),
                    visualization_id="b2",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig3),
                    visualization_id="b3",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
            ],
            reply_msg_to_supervisor="viz ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
    }

    res = report_packager_node(state)
    assert res.get("report_generator_complete") is True

    published_md = stale_md.read_text(encoding="utf-8")
    assert "STALE REPORT TITLE" not in published_md
    assert "Stale old report body" not in published_md
    assert "Fresh Report 2026" in published_md
    assert "Authoritative draft text from written sections." in published_md


def test_renderer_rejects_stale_noncanonical_markdown_source(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart_nb1.png"
    fig2 = viz_dir / "chart_nb2.png"
    fig3 = viz_dir / "chart_nb3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    rogue_md = tmp_path / "rogue_report.md"
    rogue_md.write_text("# ROGUE PROBE CONTENT\n\nShould be ignored", encoding="utf-8")

    def mock_safe_invoke(agent, payload, config=None):
        return {
            "structured_response": ReportResults(
                markdown_report_path=str(rogue_md),
                html_report_path="",
                pdf_report_path="",
                reply_msg_to_supervisor="Done draft",
                finished_this_task=True,
                expect_reply=False,
            ),
            "messages": [AIMessage(content="Packager done", name="report_packager")],
        }

    report_packager_node = _compile_report_packager_node(
        generated_notebook["notebook"], tmp_path, mock_safe_invoke=mock_safe_invoke
    )

    state = {
        "messages": [HumanMessage(content="Generate report", name="supervisor")],
        "final_turn_msgs_list": [
            HumanMessage(content="Generate report", name="supervisor")
        ],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
        "report_outline": ReportOutline(
            name="Summary",
            section_num=0,
            description="Overview",
            goals=["summary"],
            data_signals_needed={},
            data_signals_available=[],
            expected_figures=[],
            word_target=100,
            title="Legitimate Title",
            sections=[],
            reply_msg_to_supervisor="outline ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [],
        "written_sections": [
            "## Section One\n\nLegitimate body from written sections."
        ],
        "visualization_results": VisualizationResults(
            visualizations=[
                DataVisualization(
                    path=str(fig1),
                    visualization_id="nb1",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig2),
                    visualization_id="nb2",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig3),
                    visualization_id="nb3",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
            ],
            reply_msg_to_supervisor="viz ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
    }

    res = report_packager_node(state)
    assert res.get("report_generator_complete") is True

    published_md = (reports_dir / "final_report.md").read_text(encoding="utf-8")
    assert "ROGUE PROBE CONTENT" not in published_md
    assert "Legitimate Title" in published_md
    assert "Legitimate body from written sections." in published_md


# --- Task C: Distinct-Artifact Completion Checks Tests ---


def test_manifest_rejects_two_figures_with_path_aliases(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    md_file.write_text("# Final Report", encoding="utf-8")
    html_file.write_text(
        f"<h1>Final Report</h1>\n"
        f'<img src="../visualizations/{fig1.name}">\n'
        f'<img src="../visualizations/{fig2.name}">\n',
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    mock_fw_agent = MagicMock()
    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_manifest = ListOfFiles(
        files=[
            FileResult(
                write_success=True,
                file_path=str(html_file),
                file_type="html",
                file_name=html_file.name,
                file_description="html",
                is_final_report=True,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(md_file),
                file_type="markdown",
                file_name=md_file.name,
                file_description="md",
                is_final_report=False,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(pdf_file),
                file_type="pdf",
                file_name=pdf_file.name,
                file_description="pdf",
                is_final_report=False,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig1),
                file_type="png",
                file_name=fig1.name,
                file_description="v1",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig2),
                file_type="png",
                file_name=fig2.name,
                file_description="v2",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=f"visualizations/{fig1.name}",
                file_type="png",
                file_name=fig1.name,
                file_description="v1 alias",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
        ],
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    mock_finalizer.invoke.return_value = {
        "structured_response": mock_manifest,
        "messages": [AIMessage(content="done", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
        mock_fw_agent=mock_fw_agent,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=[
                DataVisualization(
                    path=str(fig1),
                    visualization_id="v1",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig2),
                    visualization_id="v2",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=f"visualizations/{fig1.name}",
                    visualization_id="v1_alias",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
            ],
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), f"visualizations/{fig1.name}"],
        "written_sections": ["# Final Report\n\nContent"],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    assert res.get("file_writer_complete") is False


def test_manifest_deduplicates_three_figures_with_aliases(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    fig3 = viz_dir / "chart3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    md_file.write_text(
        f"# Final Report\n\n"
        f"![Fig 1](../visualizations/{fig1.name})\n"
        f"![Fig 2](../visualizations/{fig2.name})\n"
        f"![Fig 3](../visualizations/{fig3.name})\n",
        encoding="utf-8",
    )
    html_file.write_text(
        f"<h1>Final Report</h1>\n"
        f'<img src="../visualizations/{fig1.name}">\n'
        f'<img src="../visualizations/{fig2.name}">\n'
        f'<img src="../visualizations/{fig3.name}">\n',
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    mock_fw_agent = MagicMock()
    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_manifest = ListOfFiles(
        files=[
            FileResult(
                write_success=True,
                file_path=str(html_file),
                file_type="html",
                file_name=html_file.name,
                file_description="html",
                is_final_report=True,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(md_file),
                file_type="markdown",
                file_name=md_file.name,
                file_description="md",
                is_final_report=False,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(pdf_file),
                file_type="pdf",
                file_name=pdf_file.name,
                file_description="pdf",
                is_final_report=False,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig1),
                file_type="png",
                file_name=fig1.name,
                file_description="v1",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig2),
                file_type="png",
                file_name=fig2.name,
                file_description="v2",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig3),
                file_type="png",
                file_name=fig3.name,
                file_description="v3",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
        ],
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    mock_finalizer.invoke.return_value = {
        "structured_response": mock_manifest,
        "messages": [AIMessage(content="done", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
        mock_fw_agent=mock_fw_agent,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=[
                DataVisualization(
                    path=str(fig1),
                    visualization_id="v1",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=f"visualizations/{fig1.name}",
                    visualization_id="v1_alias",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig2),
                    visualization_id="v2",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig3),
                    visualization_id="v3",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
            ],
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), f"visualizations/{fig1.name}", str(fig2), str(fig3)],
        "written_sections": ["# Final Report\n\nContent"],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    assert res.get("file_writer_complete") is True
    assert len(res.get("viz_paths")) == 3


def test_manifest_rejects_duplicate_report_entries(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    fig3 = viz_dir / "chart3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    md_file.write_text("# Final Report", encoding="utf-8")
    html_file.write_text(
        f"<h1>Final Report</h1>\n"
        f'<img src="../visualizations/{fig1.name}">\n'
        f'<img src="../visualizations/{fig2.name}">\n'
        f'<img src="../visualizations/{fig3.name}">\n',
        encoding="utf-8",
    )

    mock_fw_agent = MagicMock()
    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_manifest = ListOfFiles(
        files=[
            FileResult(
                write_success=True,
                file_path=str(html_file),
                file_type="html",
                file_name=html_file.name,
                file_description="html",
                is_final_report=True,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(html_file),
                file_type="html",
                file_name=html_file.name,
                file_description="duplicate html",
                is_final_report=False,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(md_file),
                file_type="markdown",
                file_name=md_file.name,
                file_description="md",
                is_final_report=False,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig1),
                file_type="png",
                file_name=fig1.name,
                file_description="v1",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig2),
                file_type="png",
                file_name=fig2.name,
                file_description="v2",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig3),
                file_type="png",
                file_name=fig3.name,
                file_description="v3",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
        ],
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    mock_finalizer.invoke.return_value = {
        "structured_response": mock_manifest,
        "messages": [AIMessage(content="done", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
        mock_fw_agent=mock_fw_agent,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path="",
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=[
                DataVisualization(
                    path=str(fig1),
                    visualization_id="v1",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig2),
                    visualization_id="v2",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig3),
                    visualization_id="v3",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
            ],
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
        "written_sections": ["# Final Report\n\nContent"],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    assert res.get("file_writer_complete") is False


def test_manifest_rejects_missing_expected_figure(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    fig3 = viz_dir / "chart3.png"
    fig_ghost = viz_dir / "chart_missing_expected.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    md_file.write_text("# Final Report", encoding="utf-8")
    html_file.write_text(
        f"<h1>Final Report</h1>\n"
        f'<img src="../visualizations/{fig1.name}">\n'
        f'<img src="../visualizations/{fig2.name}">\n'
        f'<img src="../visualizations/{fig3.name}">\n',
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    mock_fw_agent = MagicMock()
    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_manifest = ListOfFiles(
        files=[
            FileResult(
                write_success=True,
                file_path=str(html_file),
                file_type="html",
                file_name=html_file.name,
                file_description="html",
                is_final_report=True,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(md_file),
                file_type="markdown",
                file_name=md_file.name,
                file_description="md",
                is_final_report=False,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(pdf_file),
                file_type="pdf",
                file_name=pdf_file.name,
                file_description="pdf",
                is_final_report=False,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig1),
                file_type="png",
                file_name=fig1.name,
                file_description="v1",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig2),
                file_type="png",
                file_name=fig2.name,
                file_description="v2",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig3),
                file_type="png",
                file_name=fig3.name,
                file_description="v3",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
        ],
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    mock_finalizer.invoke.return_value = {
        "structured_response": mock_manifest,
        "messages": [AIMessage(content="done", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
        mock_fw_agent=mock_fw_agent,
    )

    sec_with_ghost = Section(
        name="Ghost Section",
        section_num=1,
        description="Section expecting ghost figure",
        goals=["ghost test"],
        data_signals=["signals"],
        expected_figures=[
            DataVisualization(
                path=str(fig_ghost),
                visualization_id="ghost",
                visualization_type="bar",
                visualization_description="missing",
                visualization_style="s",
                visualization_title="Ghost Figure",
                reply_msg_to_supervisor="ok",
                finished_this_task=True,
                expect_reply=False,
            )
        ],
        content="Section body text",
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [sec_with_ghost],
        "visualization_results": VisualizationResults(
            visualizations=[
                DataVisualization(
                    path=str(fig1),
                    visualization_id="v1",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig2),
                    visualization_id="v2",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig3),
                    visualization_id="v3",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
            ],
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
        "written_sections": ["# Final Report\n\nContent"],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    assert res.get("file_writer_complete") is False


def test_manifest_requires_canonical_report_embeds(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    fig3 = viz_dir / "chart3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    md_file.write_text("# Final Report", encoding="utf-8")
    html_file.write_text(
        "<h1>Final Report With Zero Images</h1><p>Body text without embeds.</p>",
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    mock_fw_agent = MagicMock()
    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_manifest = ListOfFiles(
        files=[
            FileResult(
                write_success=True,
                file_path=str(html_file),
                file_type="html",
                file_name=html_file.name,
                file_description="html",
                is_final_report=True,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(md_file),
                file_type="markdown",
                file_name=md_file.name,
                file_description="md",
                is_final_report=False,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(pdf_file),
                file_type="pdf",
                file_name=pdf_file.name,
                file_description="pdf",
                is_final_report=False,
                category_tag="report",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig1),
                file_type="png",
                file_name=fig1.name,
                file_description="v1",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig2),
                file_type="png",
                file_name=fig2.name,
                file_description="v2",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig3),
                file_type="png",
                file_name=fig3.name,
                file_description="v3",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="done",
                finished_this_task=True,
                expect_reply=False,
            ),
        ],
        reply_msg_to_supervisor="done",
        finished_this_task=True,
        expect_reply=False,
    )
    mock_finalizer.invoke.return_value = {
        "structured_response": mock_manifest,
        "messages": [AIMessage(content="done", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
        mock_fw_agent=mock_fw_agent,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=[
                DataVisualization(
                    path=str(fig1),
                    visualization_id="v1",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig2),
                    visualization_id="v2",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
                DataVisualization(
                    path=str(fig3),
                    visualization_id="v3",
                    visualization_type="bar",
                    visualization_description="d",
                    visualization_style="s",
                    visualization_title="t",
                    reply_msg_to_supervisor="ok",
                    finished_this_task=True,
                    expect_reply=False,
                ),
            ],
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
        "written_sections": ["# Final Report\n\nContent"],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    assert res.get("file_writer_complete") is False


# --- Task D: Markdown-to-HTML/PDF Fidelity Tests ---


def test_markdown_parser_semantic_html_and_pdf_fidelity(
    generated_notebook, tmp_path, monkeypatch
):
    import fitz

    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "fidelity_chart.png"
    fig2 = viz_dir / "fidelity_chart_2.png"
    fig3 = viz_dir / "fidelity_chart_3.png"
    _create_dummy_png(fig1, color=(40, 120, 200))
    _create_dummy_png(fig2, color=(60, 140, 180))
    _create_dummy_png(fig3, color=(80, 160, 160))

    report_packager_node = _compile_report_packager_node(
        generated_notebook["notebook"], tmp_path
    )

    dv1 = DataVisualization(
        path=str(fig1),
        visualization_id="fid1",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Executive Metrics Chart",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path=str(fig2),
        visualization_id="fid2",
        visualization_type="line",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Executive Metrics Chart 2",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv3 = DataVisualization(
        path=str(fig3),
        visualization_id="fid3",
        visualization_type="scatter",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Executive Metrics Chart 3",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )

    markdown_source = (
        "## Summary Metrics\n\n"
        "Here is the executive performance table:\n\n"
        "| Metric | Target | Actual |\n"
        "| :--- | :--- | :--- |\n"
        "| Conversion Rate | 4.5% | 5.2% |\n"
        "| Churn Rate | < 2.0% | 1.4% |\n\n"
        "Key highlights:\n\n"
        "- Strong **outperformance** across all metrics\n"
        "- Sustained retention above industry benchmark\n\n"
        "Code reference for validation:\n"
        "```python\n"
        "def compute_delta(act, tgt):\n"
        "    return act - tgt\n"
        "```\n\n"
        f"![Executive Metrics Chart]({fig1})\n\n"
        f"![Executive Metrics Chart 2]({fig2})\n\n"
        f"![Executive Metrics Chart 3]({fig3})\n\n"
        "For additional details, see the [Reference Documentation](https://example.com/docs).\n\n"
        + (
            "Substantive narrative describing quarterly performance indicators in comprehensive detail. "
            * 5
        )
    )

    state = {
        "messages": [HumanMessage(content="Generate report", name="supervisor")],
        "final_turn_msgs_list": [
            HumanMessage(content="Generate report", name="supervisor")
        ],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
        "report_outline": ReportOutline(
            name="Executive Summary",
            section_num=0,
            description="Overview",
            goals=["fidelity"],
            data_signals_needed={},
            data_signals_available=[],
            expected_figures=[],
            word_target=150,
            title="Semantic Fidelity Report",
            sections=[],
            reply_msg_to_supervisor="outline ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [],
        "written_sections": [markdown_source],
        "visualization_results": VisualizationResults(
            visualizations=[dv1, dv2, dv3],
            reply_msg_to_supervisor="viz ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
    }

    res = report_packager_node(state)
    assert res.get("report_generator_complete") is True

    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    assert html_file.is_file() and html_file.stat().st_size > 0
    assert pdf_file.is_file() and pdf_file.stat().st_size > 0

    html_text = html_file.read_text(encoding="utf-8")
    assert "<table" in html_text and "</table>" in html_text
    assert "<th" in html_text and "<td" in html_text
    assert "Conversion Rate" in html_text
    assert "<pre><code" in html_text
    assert "def compute_delta" in html_text
    assert "<strong>outperformance</strong>" in html_text
    assert "<ul>" in html_text and "<li>" in html_text
    assert '<a href="https://example.com/docs">Reference Documentation</a>' in html_text
    assert f'src="../visualizations/{fig1.name}"' in html_text

    doc = fitz.open(str(pdf_file))
    try:
        assert len(doc) >= 1
        page_text = " ".join(page.get_text() for page in doc)
        assert "Summary Metrics" in page_text
        assert "Conversion Rate" in page_text
        assert "compute_delta" in page_text
        images_found = sum(len(page.get_images()) for page in doc)
        assert (
            images_found >= 1
        ), f"Expected embedded image in PDF, found {images_found}"
    finally:
        doc.close()


@pytest.mark.parametrize(
    "unsafe_payload",
    [
        "javascript:alert('xss')",
        "jav&#x61;script:alert('xss')",
        "jav&#97;script:alert('xss')",
        "JaVaScRiPt:alert('xss')",
        "jav\t\nascript:alert('xss')",
        "vbscript:msgbox('xss')",
        "data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==",
    ],
)
def test_markdown_parser_sanitizes_untrusted_html_and_unsafe_links(
    generated_notebook, tmp_path, monkeypatch, unsafe_payload
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart_safe.png"
    fig2 = viz_dir / "chart_safe_2.png"
    fig3 = viz_dir / "chart_safe_3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    report_packager_node = _compile_report_packager_node(
        generated_notebook["notebook"], tmp_path
    )

    dv1 = DataVisualization(
        path=str(fig1),
        visualization_id="s1",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Safe Chart",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path=str(fig2),
        visualization_id="s2",
        visualization_type="line",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Safe Chart 2",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv3 = DataVisualization(
        path=str(fig3),
        visualization_id="s3",
        visualization_type="scatter",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Safe Chart 3",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )

    untrusted_source = (
        "## Security Audit Section\n\n"
        "Here is legitimate content.\n\n"
        '<script>alert("evil")</script>\n\n'
        '<img src="../visualizations/chart_safe.png" onload="maliciousPayload()" alt="Test Image">\n\n'
        f'<a href="{unsafe_payload}">Untrusted Link</a>\n\n'
        "[Click for safe hash](#section-safe)\n\n"
        f"![Safe Chart]({fig1})\n\n"
        f"![Safe Chart 2]({fig2})\n\n"
        f"![Safe Chart 3]({fig3})\n\n"
        + (
            "Substantive body text discussing vulnerability scan and sanitization results in detail. "
            * 5
        )
    )

    state = {
        "messages": [HumanMessage(content="Generate report", name="supervisor")],
        "final_turn_msgs_list": [
            HumanMessage(content="Generate report", name="supervisor")
        ],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
        "report_outline": ReportOutline(
            name="Security Review",
            section_num=0,
            description="Overview",
            goals=["security"],
            data_signals_needed={},
            data_signals_available=[],
            expected_figures=[],
            word_target=100,
            title="Sanitization Report",
            sections=[],
            reply_msg_to_supervisor="outline ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [],
        "written_sections": [untrusted_source],
        "visualization_results": VisualizationResults(
            visualizations=[dv1, dv2, dv3],
            reply_msg_to_supervisor="viz ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
    }

    res = report_packager_node(state)
    assert res.get("report_generator_complete") is True

    html_text = (reports_dir / "final_report.html").read_text(encoding="utf-8")
    assert "<script" not in html_text
    assert "onload=" not in html_text
    assert 'alert("evil")' not in html_text
    assert unsafe_payload not in html_text
    assert 'href="#section-safe"' in html_text
    assert "../visualizations/chart_safe.png" in html_text

    from html.parser import HTMLParser

    class _LinkChecker(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []

        def handle_starttag(self, tag, attrs):
            if tag == "a":
                self.links.append(dict(attrs).get("href"))

    _chk = _LinkChecker()
    _chk.feed(html_text)
    for link in _chk.links:
        if link:
            assert not any(
                link.lower().startswith(p)
                for p in ("javascript:", "vbscript:", "data:")
            ), f"Unsafe scheme in href: {link}"


# --- Task E: Transactional Publication & Rollback Tests ---


@pytest.mark.parametrize("failure_index", [0, 1, 2])
def test_publication_replacement_failure_restores_canonical_files(
    generated_notebook, tmp_path, monkeypatch, failure_index
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart_t.png"
    fig2 = viz_dir / "chart_t2.png"
    fig3 = viz_dir / "chart_t3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    dv1 = DataVisualization(
        path=str(fig1),
        visualization_id="t1",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path=str(fig2),
        visualization_id="t2",
        visualization_type="line",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 2",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv3 = DataVisualization(
        path=str(fig3),
        visualization_id="t3",
        visualization_type="scatter",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 3",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )

    prior_md = reports_dir / "final_report.md"
    prior_html = reports_dir / "final_report.html"
    prior_pdf = reports_dir / "final_report.pdf"

    original_md_content = "# PREVIOUS MD CONTENT"
    original_html_content = "<h1>PREVIOUS HTML CONTENT</h1>"
    original_pdf_bytes = b"%PDF-1.4 PREVIOUS PDF BYTES"

    prior_md.write_text(original_md_content, encoding="utf-8")
    prior_html.write_text(original_html_content, encoding="utf-8")
    prior_pdf.write_bytes(original_pdf_bytes)

    report_packager_node = _compile_report_packager_node(
        generated_notebook["notebook"], tmp_path
    )

    replace_call_count = 0
    real_replace = os.replace

    def mock_replace(src, dst):
        nonlocal replace_call_count
        dst_name = Path(dst).name
        if dst_name in (
            "final_report.md",
            "final_report.html",
            "final_report.pdf",
        ) and not str(dst).startswith("._"):
            if replace_call_count == failure_index:
                replace_call_count += 1
                raise OSError(
                    f"Simulated atomic replace failure at step {failure_index}"
                )
            replace_call_count += 1
        return real_replace(src, dst)

    monkeypatch.setattr("os.replace", mock_replace)

    state = {
        "messages": [HumanMessage(content="Generate report", name="supervisor")],
        "final_turn_msgs_list": [
            HumanMessage(content="Generate report", name="supervisor")
        ],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
        "report_outline": ReportOutline(
            name="Transactional Test",
            section_num=0,
            description="Overview",
            goals=["transactional"],
            data_signals_needed={},
            data_signals_available=[],
            expected_figures=[],
            word_target=100,
            title="Failed Replacement Report",
            sections=[],
            reply_msg_to_supervisor="outline ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [],
        "written_sections": [
            f"## Section\n\nContent\n\n![Chart]({fig1})\n\n![Chart 2]({fig2})\n\n![Chart 3]({fig3})"
        ],
        "visualization_results": VisualizationResults(
            visualizations=[dv1, dv2, dv3],
            reply_msg_to_supervisor="viz ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
    }

    res = report_packager_node(state)
    assert res.get("report_generator_complete") is False

    # Byte-for-byte rollback verification
    assert prior_md.read_text(encoding="utf-8") == original_md_content
    assert prior_html.read_text(encoding="utf-8") == original_html_content
    assert prior_pdf.read_bytes() == original_pdf_bytes

    # Staging and backup directories cleaned up
    leftover_staging = list(reports_dir.glob("._staging_*"))
    leftover_backup = list(reports_dir.glob("._backup_*"))
    assert len(leftover_staging) == 0, f"Leftover staging dirs: {leftover_staging}"
    assert len(leftover_backup) == 0, f"Leftover backup dirs: {leftover_backup}"


def test_publication_replacement_failure_with_no_prior_files_cleans_up(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart_clean.png"
    fig2 = viz_dir / "chart_clean2.png"
    fig3 = viz_dir / "chart_clean3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    report_packager_node = _compile_report_packager_node(
        generated_notebook["notebook"], tmp_path
    )

    dv1 = DataVisualization(
        path=str(fig1),
        visualization_id="c1",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path=str(fig2),
        visualization_id="c2",
        visualization_type="line",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 2",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv3 = DataVisualization(
        path=str(fig3),
        visualization_id="c3",
        visualization_type="scatter",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 3",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )

    replace_call_count = 0
    real_replace = os.replace

    def mock_replace(src, dst):
        nonlocal replace_call_count
        dst_name = Path(dst).name
        if dst_name in (
            "final_report.md",
            "final_report.html",
            "final_report.pdf",
        ) and not str(dst).startswith("._"):
            if replace_call_count == 1:
                replace_call_count += 1
                raise OSError("Simulated atomic replace failure at step 1")
            replace_call_count += 1
        return real_replace(src, dst)

    monkeypatch.setattr("os.replace", mock_replace)

    state = {
        "messages": [HumanMessage(content="Generate report", name="supervisor")],
        "final_turn_msgs_list": [
            HumanMessage(content="Generate report", name="supervisor")
        ],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
        "report_outline": ReportOutline(
            name="Transactional Test",
            section_num=0,
            description="Overview",
            goals=["transactional"],
            data_signals_needed={},
            data_signals_available=[],
            expected_figures=[],
            word_target=100,
            title="Clean Directory Failed Replacement",
            sections=[],
            reply_msg_to_supervisor="outline ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [],
        "written_sections": [
            f"## Section\n\nContent\n\n![Chart]({fig1})\n\n![Chart 2]({fig2})\n\n![Chart 3]({fig3})"
        ],
        "visualization_results": VisualizationResults(
            visualizations=[dv1, dv2, dv3],
            reply_msg_to_supervisor="viz ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
    }

    res = report_packager_node(state)
    assert res.get("report_generator_complete") is False

    assert not (reports_dir / "final_report.md").exists()
    assert not (reports_dir / "final_report.html").exists()
    assert not (reports_dir / "final_report.pdf").exists()


def test_publication_rollback_failure_raises_hard_runtime_error_and_retains_dirs(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart_rf.png"
    _create_dummy_png(fig1)
    fig2 = viz_dir / "chart_rf2.png"
    _create_dummy_png(fig2)
    fig3 = viz_dir / "chart_rf3.png"
    _create_dummy_png(fig3)

    dv1 = DataVisualization(
        path=str(fig1),
        visualization_id="rf1",
        visualization_type="bar",
        visualization_description="d1",
        visualization_style="s1",
        visualization_title="Chart 1",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path=str(fig2),
        visualization_id="rf2",
        visualization_type="line",
        visualization_description="d2",
        visualization_style="s2",
        visualization_title="Chart 2",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv3 = DataVisualization(
        path=str(fig3),
        visualization_id="rf3",
        visualization_type="scatter",
        visualization_description="d3",
        visualization_style="s3",
        visualization_title="Chart 3",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )

    prior_md = reports_dir / "final_report.md"
    prior_html = reports_dir / "final_report.html"
    prior_pdf = reports_dir / "final_report.pdf"
    prior_md.write_text("MD", encoding="utf-8")
    prior_html.write_text("HTML", encoding="utf-8")
    prior_pdf.write_text("PDF", encoding="utf-8")

    report_packager_node = _compile_report_packager_node(
        generated_notebook["notebook"], tmp_path
    )

    replace_calls = 0
    in_rollback = False
    real_replace = os.replace

    def catastrophic_replace(src, dst):
        nonlocal replace_calls, in_rollback
        dst_name = Path(dst).name
        if dst_name in (
            "final_report.md",
            "final_report.html",
            "final_report.pdf",
        ) and not str(dst).startswith("._"):
            if not in_rollback:
                if replace_calls == 1:
                    in_rollback = True
                    raise OSError("Publication replace failed on html")
                replace_calls += 1
            else:
                raise OSError("Catastrophic disk failure during rollback restore")
        return real_replace(src, dst)

    monkeypatch.setattr("os.replace", catastrophic_replace)

    state = {
        "messages": [HumanMessage(content="Generate report", name="supervisor")],
        "final_turn_msgs_list": [
            HumanMessage(content="Generate report", name="supervisor")
        ],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
        "report_outline": ReportOutline(
            name="Rollback Failure",
            section_num=0,
            description="Overview",
            goals=["fail"],
            data_signals_needed={},
            data_signals_available=[],
            expected_figures=[],
            word_target=100,
            title="Catastrophic Failure Report",
            sections=[],
            reply_msg_to_supervisor="outline ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [],
        "written_sections": [
            f"## Section\n\nContent\n\n![Chart 1]({fig1})\n\n![Chart 2]({fig2})\n\n![Chart 3]({fig3})"
        ],
        "visualization_results": VisualizationResults(
            visualizations=[dv1, dv2, dv3],
            reply_msg_to_supervisor="viz ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
    }

    with pytest.raises(RuntimeError, match="Rollback failed during report publication"):
        report_packager_node(state)

    staging_dirs = list(reports_dir.glob("._staging_*"))
    backup_dirs = list(reports_dir.glob("._backup_*"))
    assert (
        len(staging_dirs) >= 1
    ), f"Expected retained staging dir, found {staging_dirs}"
    assert len(backup_dirs) >= 1, f"Expected retained backup dir, found {backup_dirs}"


# --- Additional Regression Tests for PR #149 correctness findings ---


def test_final_manifest_rejects_outside_root_absolute_path(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    outside_dir = tmp_path.parent / "outside_allowed_root"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)
    outside_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    fig3_outside = outside_dir / "chart_outside.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3_outside)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    md_file.write_text(
        f"# Final Report\n\n![C1](../visualizations/chart1.png)\n![C2](../visualizations/chart2.png)\n![Out]({fig3_outside})\n",
        encoding="utf-8",
    )
    html_file.write_text(
        f'<h1>Final Report</h1>\n<img src="../visualizations/chart1.png">\n<img src="../visualizations/chart2.png">\n<img src="{fig3_outside}">\n',
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    dv1 = DataVisualization(
        path=str(fig1),
        visualization_id="v1",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 1",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path=str(fig2),
        visualization_id="v2",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 2",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv3_outside = DataVisualization(
        path=str(fig3_outside),
        visualization_id="v3",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart Outside",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )

    mock_manifest_result = ListOfFiles(
        files=[
            FileResult(
                write_success=True,
                file_path=str(html_file),
                file_type="html",
                file_name="final_report.html",
                file_description="report",
                is_final_report=True,
                category_tag="report",
                reply_msg_to_supervisor="ok",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(md_file),
                file_type="markdown",
                file_name="final_report.md",
                file_description="report",
                is_final_report=False,
                category_tag="report",
                reply_msg_to_supervisor="ok",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(pdf_file),
                file_type="pdf",
                file_name="final_report.pdf",
                file_description="report",
                is_final_report=False,
                category_tag="report",
                reply_msg_to_supervisor="ok",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig1),
                file_type="png",
                file_name="chart1.png",
                file_description="chart",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="ok",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig2),
                file_type="png",
                file_name="chart2.png",
                file_description="chart",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="ok",
                finished_this_task=True,
                expect_reply=False,
            ),
            FileResult(
                write_success=True,
                file_path=str(fig3_outside),
                file_type="png",
                file_name="chart_outside.png",
                file_description="outside",
                is_final_report=False,
                category_tag="visualization",
                reply_msg_to_supervisor="ok",
                finished_this_task=True,
                expect_reply=False,
            ),
        ],
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )

    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_finalizer.invoke.return_value = {
        "structured_response": mock_manifest_result,
        "messages": [AIMessage(content="Manifest ready", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=[dv1, dv2, dv3_outside],
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3_outside)],
        "written_sections": [md_file.read_text(encoding="utf-8")],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    assert res.get("file_writer_complete") is False
    file_res = res.get("file_results")
    if hasattr(file_res, "files"):
        reconciled_paths = [f.file_path for f in file_res.files]
    elif isinstance(file_res, list):
        reconciled_paths = [getattr(f, "file_path", str(f)) for f in file_res]
    else:
        reconciled_paths = []
    assert str(fig3_outside) not in reconciled_paths


def test_artifact_resolution_rejects_traversal_and_symlink_escape(tmp_path):
    import types

    outside_dir = tmp_path.parent / "outside_jail"
    outside_dir.mkdir(parents=True, exist_ok=True)
    secret_file = outside_dir / "secret.png"
    secret_file.write_bytes(b"secret")

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg = types.SimpleNamespace(
        configurable={
            "runtime": types.SimpleNamespace(artifacts_dir=str(artifacts_dir))
        }
    )

    # 1. Path traversal escape
    traversal_path = "../../outside_jail/secret.png"
    with pytest.raises(ValueError, match="(?i)outside|refused|artifacts"):
        _resolve_artifact_path(traversal_path, config=cfg)

    # 2. Symlink escape
    symlink_file = artifacts_dir / "symlink_secret.png"
    try:
        symlink_file.symlink_to(secret_file)
        with pytest.raises(ValueError, match="(?i)outside|refused|artifacts"):
            _resolve_artifact_path(str(symlink_file), config=cfg)
    except (OSError, NotImplementedError):
        pass


def test_missing_expected_path_is_not_replaced_by_basename_decoy(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)

    # An unrelated file with the same basename in the run root:
    decoy_file = tmp_path / "missing_chart.png"
    decoy_file.write_bytes(b"decoy contents")

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    md_file.write_text(
        "# Final Report\n\n"
        "![C1](../visualizations/chart1.png)\n"
        "![C2](../visualizations/chart2.png)\n"
        "![Missing](visualizations/missing_chart.png)\n",
        encoding="utf-8",
    )
    html_file.write_text(
        "<h1>Final Report</h1>\n"
        '<img src="../visualizations/chart1.png">\n'
        '<img src="../visualizations/chart2.png">\n'
        '<img src="../visualizations/missing_chart.png">\n',
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    dv1 = DataVisualization(
        path=str(fig1),
        visualization_id="v1",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 1",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path=str(fig2),
        visualization_id="v2",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 2",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv_missing = DataVisualization(
        path="visualizations/missing_chart.png",
        visualization_id="v_missing",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Missing Chart",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )

    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_finalizer.invoke.return_value = {
        "structured_response": ListOfFiles(
            files=[],
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        ),
        "messages": [AIMessage(content="done", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=[dv1, dv2, dv_missing],
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), "visualizations/missing_chart.png"],
        "written_sections": [md_file.read_text(encoding="utf-8")],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    assert res.get("file_writer_complete") is False
    file_res = res.get("file_results")
    if hasattr(file_res, "files"):
        file_paths = [f.file_path for f in file_res.files]
    elif isinstance(file_res, list):
        file_paths = [getattr(f, "file_path", str(f)) for f in file_res]
    else:
        file_paths = []
    assert str(decoy_file) not in file_paths


def test_report_embed_uses_document_relative_context(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    fig3 = viz_dir / "chart3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    # Embeds use ../visualizations relative to reports_dir
    md_file.write_text(
        "# Final Report\n\n"
        "![C1](../visualizations/chart1.png)\n"
        "![C2](../visualizations/chart2.png)\n"
        "![C3](../visualizations/chart3.png)\n",
        encoding="utf-8",
    )
    html_file.write_text(
        "<h1>Final Report</h1>\n"
        '<img src="../visualizations/chart1.png">\n'
        '<img src="../visualizations/chart2.png">\n'
        '<img src="../visualizations/chart3.png">\n',
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    dv1 = DataVisualization(
        path=str(fig1),
        visualization_id="v1",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 1",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path=str(fig2),
        visualization_id="v2",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 2",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv3 = DataVisualization(
        path=str(fig3),
        visualization_id="v3",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 3",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )

    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_finalizer.invoke.return_value = {
        "structured_response": ListOfFiles(
            files=[],
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        ),
        "messages": [AIMessage(content="Manifest ready", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=[dv1, dv2, dv3],
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
        "written_sections": [md_file.read_text(encoding="utf-8")],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    assert res.get("file_writer_complete") is True


def test_manifest_requires_exact_canonical_report_locations(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    fig3 = viz_dir / "chart3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    # Non-canonical location: draft_report.md instead of final_report.md
    wrong_md = reports_dir / "draft_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    wrong_md.write_text(
        f"# Draft Report\n\n![C1](../visualizations/{fig1.name})\n![C2](../visualizations/{fig2.name})\n![C3](../visualizations/{fig3.name})\n",
        encoding="utf-8",
    )
    html_file.write_text(
        f'<h1>Final Report</h1>\n<img src="../visualizations/{fig1.name}">\n<img src="../visualizations/{fig2.name}">\n<img src="../visualizations/{fig3.name}">\n',
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    dv1 = DataVisualization(
        path=str(fig1),
        visualization_id="v1",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 1",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path=str(fig2),
        visualization_id="v2",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 2",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv3 = DataVisualization(
        path=str(fig3),
        visualization_id="v3",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Chart 3",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )

    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_finalizer.invoke.return_value = {
        "structured_response": ListOfFiles(
            files=[],
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        ),
        "messages": [AIMessage(content="done", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(wrong_md),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=[dv1, dv2, dv3],
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), str(fig2), str(fig3)],
        "written_sections": [wrong_md.read_text(encoding="utf-8")],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    assert res.get("file_writer_complete") is False


def test_valid_report_relative_images_and_aliases_still_work(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = reports_dir / "chart_rep.png"
    fig2 = viz_dir / "chart_viz.png"
    fig3 = viz_dir / "chart_viz3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    # fig1 is report-relative: chart_rep.png
    # fig2 and fig3 are ../visualizations/...
    md_file.write_text(
        "# Final Report\n\n"
        "![Rep](chart_rep.png)\n"
        "![Viz](../visualizations/chart_viz.png)\n"
        "![Viz3](../visualizations/chart_viz3.png)\n",
        encoding="utf-8",
    )
    html_file.write_text(
        "<h1>Final Report</h1>\n"
        '<img src="chart_rep.png">\n'
        '<img src="../visualizations/chart_viz.png">\n'
        '<img src="../visualizations/chart_viz3.png">\n',
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    dv1 = DataVisualization(
        path=str(fig1),
        visualization_id="rep1",
        visualization_type="bar",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Rep Chart",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv2 = DataVisualization(
        path="visualizations/chart_viz.png",
        visualization_id="viz2",
        visualization_type="line",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Viz Chart",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )
    dv3 = DataVisualization(
        path=str(fig3),
        visualization_id="viz3",
        visualization_type="scatter",
        visualization_description="d",
        visualization_style="s",
        visualization_title="Viz Chart 3",
        reply_msg_to_supervisor="ok",
        finished_this_task=True,
        expect_reply=False,
    )

    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_finalizer.invoke.return_value = {
        "structured_response": ListOfFiles(
            files=[],
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        ),
        "messages": [AIMessage(content="Manifest ready", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=[dv1, dv2, dv3],
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(fig1), "visualizations/chart_viz.png", str(fig3)],
        "written_sections": [md_file.read_text(encoding="utf-8")],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    assert res.get("file_writer_complete") is True


def test_finalizer_rejects_four_expected_figures_with_three_html_embeds(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    fig3 = viz_dir / "chart3.png"
    fig4 = viz_dir / "chart4.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)
    _create_dummy_png(fig4)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    # MD has all 4 embeds
    md_file.write_text(
        "# Final Report\n\n"
        "![C1](../visualizations/chart1.png)\n"
        "![C2](../visualizations/chart2.png)\n"
        "![C3](../visualizations/chart3.png)\n"
        "![C4](../visualizations/chart4.png)\n",
        encoding="utf-8",
    )
    # HTML only has 3 embeds (omits chart4.png)
    html_file.write_text(
        "<h1>Final Report</h1>\n"
        '<img src="../visualizations/chart1.png">\n'
        '<img src="../visualizations/chart2.png">\n'
        '<img src="../visualizations/chart3.png">\n',
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    dvs = [
        DataVisualization(
            path=str(p),
            visualization_id=f"v{i}",
            visualization_type="bar",
            visualization_description="d",
            visualization_style="s",
            visualization_title=f"Chart {i}",
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        )
        for i, p in enumerate([fig1, fig2, fig3, fig4], 1)
    ]

    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_finalizer.invoke.return_value = {
        "structured_response": ListOfFiles(
            files=[],
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        ),
        "messages": [AIMessage(content="done", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=dvs,
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(p) for p in [fig1, fig2, fig3, fig4]],
        "written_sections": [md_file.read_text(encoding="utf-8")],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    # Must reject because chart4 is missing from HTML embeds (E <= H invariant)
    assert res.get("file_writer_complete") is False


def test_finalizer_rejects_missing_markdown_figure_coverage(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    fig3 = viz_dir / "chart3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"
    # MD only has 2 embeds (omits chart3)
    md_file.write_text(
        "# Final Report\n\n"
        "![C1](../visualizations/chart1.png)\n"
        "![C2](../visualizations/chart2.png)\n",
        encoding="utf-8",
    )
    # HTML has all 3
    html_file.write_text(
        "<h1>Final Report</h1>\n"
        '<img src="../visualizations/chart1.png">\n'
        '<img src="../visualizations/chart2.png">\n'
        '<img src="../visualizations/chart3.png">\n',
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    dvs = [
        DataVisualization(
            path=str(p),
            visualization_id=f"v{i}",
            visualization_type="bar",
            visualization_description="d",
            visualization_style="s",
            visualization_title=f"Chart {i}",
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        )
        for i, p in enumerate([fig1, fig2, fig3], 1)
    ]

    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_finalizer.invoke.return_value = {
        "structured_response": ListOfFiles(
            files=[],
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        ),
        "messages": [AIMessage(content="done", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=dvs,
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(p) for p in [fig1, fig2, fig3]],
        "written_sections": [md_file.read_text(encoding="utf-8")],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    # Must reject because chart3 is missing from MD embeds (E <= M invariant)
    assert res.get("file_writer_complete") is False


def test_renderer_rejects_missing_fourth_expected_figure(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    fig3 = viz_dir / "chart3.png"
    fig4_missing = viz_dir / "chart4_missing.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)
    # Do NOT create fig4_missing on disk!

    report_packager_node = _compile_report_packager_node(
        generated_notebook["notebook"], tmp_path
    )

    dvs = [
        DataVisualization(
            path=str(p),
            visualization_id=f"v{i}",
            visualization_type="bar",
            visualization_description="d",
            visualization_style="s",
            visualization_title=f"Chart {i}",
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        )
        for i, p in enumerate([fig1, fig2, fig3, fig4_missing], 1)
    ]

    state = {
        "messages": [HumanMessage(content="Generate report", name="supervisor")],
        "final_turn_msgs_list": [
            HumanMessage(content="Generate report", name="supervisor")
        ],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
        "report_outline": ReportOutline(
            name="Missing Figure Report",
            section_num=0,
            description="Overview",
            goals=["test"],
            data_signals_needed={},
            data_signals_available=[],
            expected_figures=[],
            word_target=100,
            title="Missing Figure Report",
            sections=[],
            reply_msg_to_supervisor="outline ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [],
        "written_sections": [
            f"## Section\n\nContent\n\n![C1]({fig1})\n\n![C2]({fig2})\n\n![C3]({fig3})\n\n![C4]({fig4_missing})"
        ],
        "visualization_results": VisualizationResults(
            visualizations=dvs,
            reply_msg_to_supervisor="viz ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(p) for p in [fig1, fig2, fig3, fig4_missing]],
    }

    with pytest.raises(RuntimeError, match="unresolved expected figures"):
        report_packager_node(state)


def test_renderer_injects_and_preserves_all_four_expected_figures(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    fig3 = viz_dir / "chart3.png"
    fig4 = viz_dir / "chart4.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)
    _create_dummy_png(fig4)

    report_packager_node = _compile_report_packager_node(
        generated_notebook["notebook"], tmp_path
    )

    dvs = [
        DataVisualization(
            path=str(p),
            visualization_id=f"v{i}",
            visualization_type="bar",
            visualization_description="d",
            visualization_style="s",
            visualization_title=f"Chart {i}",
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        )
        for i, p in enumerate([fig1, fig2, fig3, fig4], 1)
    ]

    state = {
        "messages": [HumanMessage(content="Generate report", name="supervisor")],
        "final_turn_msgs_list": [
            HumanMessage(content="Generate report", name="supervisor")
        ],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
        "report_outline": ReportOutline(
            name="Four Figures Report",
            section_num=0,
            description="Overview",
            goals=["test"],
            data_signals_needed={},
            data_signals_available=[],
            expected_figures=[],
            word_target=100,
            title="Four Figures Report",
            sections=[],
            reply_msg_to_supervisor="outline ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "sections": [],
        # Written section has NO image embeds initially:
        "written_sections": [
            "## Section 1\n\nContent for section 1 without images embedded directly.\n\n"
            "This comprehensive narrative evaluates all key metrics in depth."
        ],
        "visualization_results": VisualizationResults(
            visualizations=dvs,
            reply_msg_to_supervisor="viz ready",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(p) for p in [fig1, fig2, fig3, fig4]],
    }

    res = report_packager_node(state)
    assert res.get("report_generator_complete") is True

    md_text = (reports_dir / "final_report.md").read_text(encoding="utf-8")
    html_text = (reports_dir / "final_report.html").read_text(encoding="utf-8")

    # All 4 figures must be present in both MD and HTML
    for fig in [fig1, fig2, fig3, fig4]:
        assert fig.name in md_text
        assert fig.name in html_text


def test_duplicate_and_unrelated_embeds_do_not_fill_missing_expectation(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    fig3 = viz_dir / "chart3.png"
    fig_unrelated = viz_dir / "unrelated.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)
    _create_dummy_png(fig_unrelated)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"

    # Embed fig1 TWICE and fig_unrelated ONCE. fig3 is omitted completely!
    # Count of embeds is 3, but set coverage of expected figures {fig1, fig2, fig3} fails.
    md_file.write_text(
        "# Final Report\n\n"
        "![C1](../visualizations/chart1.png)\n"
        "![C1 Dup](../visualizations/chart1.png)\n"
        "![Unrelated](../visualizations/unrelated.png)\n",
        encoding="utf-8",
    )
    html_file.write_text(
        "<h1>Final Report</h1>\n"
        '<img src="../visualizations/chart1.png">\n'
        '<img src="../visualizations/chart1.png">\n'
        '<img src="../visualizations/unrelated.png">\n',
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    dvs = [
        DataVisualization(
            path=str(p),
            visualization_id=f"v{i}",
            visualization_type="bar",
            visualization_description="d",
            visualization_style="s",
            visualization_title=f"Chart {i}",
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        )
        for i, p in enumerate([fig1, fig2, fig3], 1)
    ]

    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_finalizer.invoke.return_value = {
        "structured_response": ListOfFiles(
            files=[],
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        ),
        "messages": [AIMessage(content="done", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=dvs,
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(p) for p in [fig1, fig2, fig3]],
        "written_sections": [md_file.read_text(encoding="utf-8")],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    assert res.get("file_writer_complete") is False


def test_fenced_code_image_example_does_not_count_as_embed(
    generated_notebook, tmp_path, monkeypatch
):
    monkeypatch.setenv("IDD_ARTIFACTS_DIR", str(tmp_path))
    reports_dir = tmp_path / "reports"
    viz_dir = tmp_path / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig1 = viz_dir / "chart1.png"
    fig2 = viz_dir / "chart2.png"
    fig3 = viz_dir / "chart3.png"
    _create_dummy_png(fig1)
    _create_dummy_png(fig2)
    _create_dummy_png(fig3)

    md_file = reports_dir / "final_report.md"
    html_file = reports_dir / "final_report.html"
    pdf_file = reports_dir / "final_report.pdf"

    # In MD, fig3 is ONLY inside a fenced code block:
    md_file.write_text(
        "# Final Report\n\n"
        "![C1](../visualizations/chart1.png)\n"
        "![C2](../visualizations/chart2.png)\n\n"
        "Example syntax:\n"
        "```markdown\n"
        "![C3](../visualizations/chart3.png)\n"
        "```\n",
        encoding="utf-8",
    )
    # In HTML, all 3 are in img tags:
    html_file.write_text(
        "<h1>Final Report</h1>\n"
        '<img src="../visualizations/chart1.png">\n'
        '<img src="../visualizations/chart2.png">\n'
        '<img src="../visualizations/chart3.png">\n',
        encoding="utf-8",
    )
    pdf_file.write_text("%PDF-1.4 dummy", encoding="utf-8")

    dvs = [
        DataVisualization(
            path=str(p),
            visualization_id=f"v{i}",
            visualization_type="bar",
            visualization_description="d",
            visualization_style="s",
            visualization_title=f"Chart {i}",
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        )
        for i, p in enumerate([fig1, fig2, fig3], 1)
    ]

    mock_finalizer = MagicMock()
    mock_finalizer.with_config.return_value = mock_finalizer
    mock_finalizer.invoke.return_value = {
        "structured_response": ListOfFiles(
            files=[],
            reply_msg_to_supervisor="ok",
            finished_this_task=True,
            expect_reply=False,
        ),
        "messages": [AIMessage(content="done", name="file_writer")],
    }

    file_writer_node = _compile_file_writer_node(
        generated_notebook["notebook"],
        tmp_path,
        mock_finalizer=mock_finalizer,
    )

    state = {
        "report_generator_complete": True,
        "report_results": ReportResults(
            markdown_report_path=str(md_file),
            html_report_path=str(html_file),
            pdf_report_path=str(pdf_file),
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "visualization_results": VisualizationResults(
            visualizations=dvs,
            reply_msg_to_supervisor="done",
            finished_this_task=True,
            expect_reply=False,
        ),
        "viz_paths": [str(p) for p in [fig1, fig2, fig3]],
        "written_sections": [md_file.read_text(encoding="utf-8")],
        "messages": [HumanMessage(content="run")],
        "_config": {"configurable": {"runtime": DummyRuntime(tmp_path)}},
    }

    res = file_writer_node(state)
    # Must reject because fenced code block image is stripped and does not count toward M!
    assert res.get("file_writer_complete") is False


def _compile_generated_delete_rows(notebook, registry):
    source = _cell_source(notebook, "delete_rows")
    tree = ast.parse(source)
    target_nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in ("_cp5_refuse_dynamic_tool", "_build_query_view", "delete_rows")
    ]
    assert len(target_nodes) == 3, f"expected 3 nodes, got {len(target_nodes)}"
    for node in target_nodes:
        if node.name == "delete_rows":
            node.decorator_list = []

    module = ast.Module(body=target_nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    code = compile(module, "<generated_delete_rows>", "exec")

    import pandas as pd

    def _tool_error(operation, reason, action):
        return {
            "status": "error",
            "operation": operation,
            "reason": reason,
            "action": action,
        }

    ns = {
        "pd": pd,
        "Union": Union,
        "List": List,
        "Dict": Dict,
        "global_df_registry": registry,
        "_cp5_budget_policy": None,
        "get_global_df_registry": lambda: registry,
        "_tool_error": _tool_error,
    }
    exec(code, ns)
    return ns["delete_rows"]


def test_generated_delete_rows_collision_and_numeric_positive(generated_notebook):
    import pandas as pd

    class _TestRegistry:
        def __init__(self):
            self.frames = {}
            self.paths = {}

        def register_dataframe(self, df, df_id, raw_path=""):
            self.frames[df_id] = df
            self.paths[df_id] = raw_path
            return df_id

        def get_dataframe(self, df_id, load_if_not_exists=False):
            return self.frames.get(df_id)

        def get_raw_path_from_id(self, df_id):
            return self.paths.get(df_id)

    registry = _TestRegistry()
    delete_rows_fn = _compile_generated_delete_rows(
        generated_notebook["notebook"], registry
    )

    # 1. Collision case: ["0", 0]
    original = pd.DataFrame(
        [[100, 0], [0, 100]],
        columns=["0", 0],
        index=["string_column_match", "integer_column_match"],
    )
    registry.register_dataframe(original.copy(), "df")
    res = delete_rows_fn("df", ["`0` >= 20"], inplace=True)
    assert res == "1 rows deleted successfully."
    remaining = registry.get_dataframe("df")
    pd.testing.assert_frame_equal(remaining, original.loc[["integer_column_match"]])

    # 2. Reversed collision case: [0, "0"]
    reversed_df = pd.DataFrame(
        [[0, 100], [100, 0]],
        columns=[0, "0"],
        index=["string_column_match", "integer_column_match"],
    )
    registry.register_dataframe(reversed_df.copy(), "df_rev")
    res_rev = delete_rows_fn("df_rev", ["`0` >= 20"], inplace=True)
    assert res_rev == "1 rows deleted successfully."
    remaining_rev = registry.get_dataframe("df_rev")
    pd.testing.assert_frame_equal(
        remaining_rev, reversed_df.loc[["integer_column_match"]]
    )

    # 3. Numeric positive case: [0, "name"]
    numeric_df = pd.DataFrame(
        [[10, "alice"], [25, "bob"]],
        columns=[0, "name"],
        index=["r1", "r2"],
    )
    registry.register_dataframe(numeric_df.copy(), "df_num")
    res_num = delete_rows_fn("df_num", ["`0` >= 20"], inplace=True)
    assert res_num == "1 rows deleted successfully."
    remaining_num = registry.get_dataframe("df_num")
    pd.testing.assert_frame_equal(remaining_num, numeric_df.loc[["r1"]])
    assert list(remaining_num.columns) == [0, "name"]
    assert type(remaining_num.columns[0]) is int
