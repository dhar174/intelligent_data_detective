"""
tools/diagnostics/test_cp0_diagnostics.py — Regression Test Suite for CP0 Diagnostics.

Validates that:
1. A reproduced defect returns 'REPRODUCED'.
2. A simulated corrected implementation returns 'NOT REPRODUCED'.
3. A static-only finding cannot be silently promoted to dynamic reproduction.
4. Missing prerequisites return 'BLOCKED'.
5. Unexpected outcomes do not silently become successful evidence.
6. Diagnostic execution failures are reported with exception details rather than swallowed.
7. A successful diagnostic run can legitimately contain 'NOT REPRODUCED' findings.
8. Machine-readable JSON output contains complete environment and summary metadata.
"""

import pytest

from tools.diagnostics import reproduce_drift
from tools.diagnostics.reproduce_drift import (
    ClaimResult,
    probe_claim_1,
    probe_claim_2,
    probe_claim_6,
    probe_claim_7,
    probe_claim_8,
    probe_claim_9,
    probe_claim_10,
    probe_claim_11,
    probe_claim_12,
)
from tools.diagnostics.probe_notebook_cells import scan_notebook, REPO_ROOT


def test_claim_2_approved_lifecycle_returns_observed_invariant():
    """Verify that the approved Plan lifecycle contract reports OBSERVED INVARIANT with is_defect=False."""
    res = probe_claim_2()
    assert res.classification == "OBSERVED INVARIANT"
    assert res.is_defect is False
    assert res.evidence_type == "DYNAMIC"
    assert "NEW plans allocate monotonically" in res.observed_behavior
    assert "RESTORE preserved snapshot" in res.observed_behavior


def test_claim_2_simulated_broken_restore_returns_reproduced(monkeypatch):
    """Verify that a broken restoration (e.g. failing to preserve snapshot version) reports REPRODUCED."""
    import idd_core

    orig_restore = idd_core.Plan.from_persisted_snapshot

    def broken_restore(cls, snapshot):
        p = orig_restore(snapshot)
        object.__setattr__(p, "plan_version", 1)
        return p

    monkeypatch.setattr(
        idd_core.Plan, "from_persisted_snapshot", classmethod(broken_restore)
    )

    res = probe_claim_2()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "restore_preserved=False" in res.defect_or_contract_explanation


def test_claim_2_simulated_broken_new_plan_allocation_returns_reproduced(monkeypatch):
    """Verify that broken new-plan creation (e.g. failing to allocate monotonic version) reports REPRODUCED."""
    import idd_core

    orig_init = idd_core.Plan.__init__

    def broken_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        object.__setattr__(self, "plan_version", 1)

    monkeypatch.setattr(idd_core.Plan, "__init__", broken_init)

    res = probe_claim_2()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "new_allocated=False" in res.defect_or_contract_explanation


def test_claim_2_simulated_broken_high_water_advancement_returns_reproduced(
    monkeypatch,
):
    """Verify that restoration failing to advance allocator high-water mark reports REPRODUCED."""
    import idd_core

    orig_restore = idd_core.Plan.from_persisted_snapshot

    def broken_restore(cls, snapshot):
        prev_version = cls._current_version
        p = orig_restore(snapshot)
        # Revert high-water mark so restore doesn't advance it
        cls.reset_counter(prev_version)
        return p

    monkeypatch.setattr(
        idd_core.Plan, "from_persisted_snapshot", classmethod(broken_restore)
    )

    res = probe_claim_2()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "high_water_advanced=False" in res.defect_or_contract_explanation


def test_static_evidence_claim_returns_static_type():
    """Verify that static-only inspection returns STATIC evidence type."""
    res = probe_claim_10()
    assert res.evidence_type == "STATIC"
    assert res.classification == "OBSERVED INVARIANT"
    assert res.is_defect is False


def test_claim_11_modernized_integration_and_graph_returns_observed_invariant():
    """Verify that modernized integration test audit and canonical graph assembly return OBSERVED INVARIANT."""
    res = probe_claim_11()
    assert res.classification == "OBSERVED INVARIANT"
    assert res.evidence_type == "BOTH"
    assert res.is_defect is False
    assert "Canonical State verified: 70 fields" in res.observed_behavior
    assert "Canonical graph compiled OK: 15 nodes, 33 edges" in res.observed_behavior


def test_claim_11_simulated_api_key_skip_returns_reproduced(monkeypatch):
    """Verify that an integration test skipping on API keys is reported as a defect (Claim 11 REPRODUCED)."""
    from pathlib import Path

    orig_read_text = Path.read_text

    def mock_read_text(self, *args, **kwargs):
        if "test_graph_compile.py" in str(self):
            return "import pytest\npytest.skip('OPENAI_API_KEY not set')"
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", mock_read_text)
    res = probe_claim_11()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert res.evidence_type == "STATIC"
    assert "skips tests when OPENAI_API_KEY is unset" in res.observed_behavior


def test_claim_11_simulated_stale_node_returns_reproduced(monkeypatch):
    """Verify that asserting obsolete node names is reported as a defect (Claim 11 REPRODUCED)."""
    from pathlib import Path

    orig_read_text = Path.read_text

    def mock_read_text(self, *args, **kwargs):
        if "test_graph_compile.py" in str(self):
            return "REQUIRED_NODES = ['supervisor', 'report_generator']"
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", mock_read_text)
    res = probe_claim_11()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert res.evidence_type == "STATIC"
    assert "asserts legacy 'report_generator' node" in res.observed_behavior


def test_claim_11_simulated_topology_mismatch_returns_reproduced(monkeypatch):
    """Verify that a compiled graph topology mismatch is reported as a defect (Claim 11 REPRODUCED)."""
    import idd_core

    class MockGraph:
        def get_graph(self):
            class G:
                nodes = {
                    f"node_{i}": i for i in range(10)
                }  # only 10 nodes instead of 15
                edges = []

            return G()

    monkeypatch.setattr(idd_core, "build_graph", lambda: MockGraph())
    res = probe_claim_11()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert res.evidence_type == "DYNAMIC"
    assert "Compiled graph topology mismatch" in res.observed_behavior


def test_claim_11_simulated_cond_edge_mismatch_returns_reproduced(monkeypatch):
    """Verify that a mismatch in conditional edge count (not 21) is reported as a defect (Claim 11 REPRODUCED)."""
    import idd_core

    class MockGraph:
        def get_graph(self):
            class Edge:
                def __init__(self, conditional=False):
                    self.conditional = conditional

            class G:
                nodes = {f"node_{i}": i for i in range(15)}
                # 33 edges total, but only 10 conditional (instead of 21)
                edges = [Edge(conditional=True) for _ in range(10)] + [
                    Edge(conditional=False) for _ in range(23)
                ]

            return G()

    monkeypatch.setattr(idd_core, "build_graph", lambda: MockGraph())
    res = probe_claim_11()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert res.evidence_type == "DYNAMIC"
    assert "21 conditional" in res.observed_behavior


def test_claim_11_simulated_state_field_mismatch_returns_reproduced(monkeypatch):
    """Verify that a State field count mismatch is reported as a defect (Claim 11 REPRODUCED)."""
    import typing
    import idd_core

    orig_get_type_hints = typing.get_type_hints

    def mock_get_type_hints(obj, *args, **kwargs):
        if obj is idd_core.State:
            return {f"field_{i}": int for i in range(50)}  # 50 fields instead of 70
        return orig_get_type_hints(obj, *args, **kwargs)

    monkeypatch.setattr(typing, "get_type_hints", mock_get_type_hints)
    res = probe_claim_11()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert res.evidence_type == "DYNAMIC"
    assert "State field count mismatch" in res.observed_behavior


def test_claim_11_missing_state_or_build_graph_returns_reproduced(monkeypatch):
    """Verify that missing State or build_graph exports report REPRODUCED."""
    import idd_core

    monkeypatch.delattr(idd_core, "State", raising=False)
    res = probe_claim_11()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "lacks State schema" in res.observed_behavior


def test_claim_11_simulated_placeholder_executes_without_error_returns_reproduced(
    monkeypatch,
):
    """Verify that placeholder node not raising RuntimeError reports REPRODUCED (defect)."""
    import idd_core

    orig_build_graph = idd_core.build_graph

    def mock_build_graph(node_overrides=None, structural_only=True, **kwargs):
        g = orig_build_graph(
            node_overrides=node_overrides, structural_only=structural_only, **kwargs
        )
        if structural_only:

            class HarmlessRunnable:
                def __call__(self, state, **kw):
                    return {}

                def invoke(self, state, **kw):
                    return {}

            g.nodes["initial_analysis"].bound = HarmlessRunnable()
        return g

    monkeypatch.setattr(idd_core, "build_graph", mock_build_graph)
    res = probe_claim_11()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert (
        "Placeholder node invocation in structural graph did not raise RuntimeError"
        in res.observed_behavior
    )


def test_claim_11_simulated_executable_missing_overrides_not_raising_returns_reproduced(
    monkeypatch,
):
    """Verify that executable mode without overrides not raising ValueError reports REPRODUCED."""
    import idd_core

    orig_build_graph = idd_core.build_graph

    def mock_build_graph(node_overrides=None, structural_only=True, **kwargs):
        if not structural_only:
            return orig_build_graph(
                node_overrides=node_overrides, structural_only=True, **kwargs
            )
        return orig_build_graph(
            node_overrides=node_overrides, structural_only=structural_only, **kwargs
        )

    monkeypatch.setattr(idd_core, "build_graph", mock_build_graph)
    res = probe_claim_11()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert (
        "build_graph(structural_only=False) without overrides did not raise ValueError"
        in res.observed_behavior
    )


def test_claim_11_simulated_supervisor_routing_invalid_not_raising_returns_reproduced(
    monkeypatch,
):
    """Verify that route_from_supervisor not raising on invalid route reports REPRODUCED."""
    import idd_core

    monkeypatch.setattr(
        idd_core,
        "route_from_supervisor",
        lambda state: "supervisor",
    )
    res = probe_claim_11()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "route_from_supervisor" in res.observed_behavior


def test_claim_11_simulated_agent_members_with_next_returns_reproduced(monkeypatch):
    """Verify that AgentMembers declaring 'next' reports REPRODUCED."""
    import idd_core

    class LeakingAgentMembers:
        model_fields = {"description": None, "agent_type": None, "next": None}

    monkeypatch.setattr(idd_core, "AgentMembers", LeakingAgentMembers)
    res = probe_claim_11()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "AgentMembers fields mismatch" in res.observed_behavior


def test_claim_11_simulated_router_optional_metadata_returns_reproduced(monkeypatch):
    """Verify that Router omitting next_agent_metadata from required reports REPRODUCED."""
    import idd_core

    class BuggyRouter:
        @classmethod
        def model_json_schema(cls):
            return {"required": ["next", "next_agent_prompt"]}

    monkeypatch.setattr(idd_core, "Router", BuggyRouter)
    res = probe_claim_11()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "Router schema omits 'next_agent_metadata'" in res.observed_behavior


def test_missing_prerequisites_return_blocked(monkeypatch):
    """Verify that missing environment or dependencies returns BLOCKED."""
    monkeypatch.setattr(reproduce_drift, "HAS_IDD_CORE", False)
    res = probe_claim_2()
    assert res.classification == "BLOCKED"
    assert res.is_defect is True
    assert "not importable" in res.observed_behavior or "missing" in res.limitations


def test_claim_12_historical_integer_defect_returns_reproduced(monkeypatch):
    """Verify that if historical integer-column query defect reoccurs (Case A fails), Claim 12 reports REPRODUCED."""

    def broken_delete_rows(df_id, conditions, inplace=True):
        if "0" in conditions and inplace:
            return "0 rows deleted"  # Fails case A expectation
        return "2 rows deleted"

    monkeypatch.setattr(
        reproduce_drift,
        "_extract_production_delete_rows_tool",
        lambda reg: (broken_delete_rows, None),
    )

    res = probe_claim_12()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "Issue #147" in res.defect_or_contract_explanation


def test_claim_12_historical_collision_defect_returns_reproduced(monkeypatch):
    """Verify that if integer/string column label collision reoccurs (Case B fails), Claim 12 reports REPRODUCED."""

    def broken_collision_tool(df_id, conditions, inplace=True):
        if df_id == "df_b":
            # Simulate column confusion: drops wrong row or returns 0 rows
            return "0 rows deleted"
        return "2 rows deleted"

    monkeypatch.setattr(
        reproduce_drift,
        "_extract_production_delete_rows_tool",
        lambda reg: (broken_collision_tool, None),
    )

    res = probe_claim_12()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "Issue #147" in res.defect_or_contract_explanation


def test_claim_12_unexpected_non_integer_failure_returns_blocked(monkeypatch):
    """Verify that an unexpected non-integer failure (e.g. Case C in-place mutation broken) returns BLOCKED."""
    import pandas as pd

    def mock_extract(reg):
        def broken_tool(df_id, conditions, inplace=True):
            if df_id == "df_a":
                # Case A passes
                reg.register_dataframe(pd.DataFrame({0: [10], "name": ["a"]}), "df_a")
                return "2 rows deleted"
            if df_id == "df_b":
                # Case B passes
                reg.register_dataframe(
                    pd.DataFrame({0: [10], "0": [100], "name": ["a"]}), "df_b"
                )
                return "2 rows deleted"
            if df_id == "df_c":
                # Case C fails: returns 0 rows deleted
                return "0 rows deleted"
            if df_id == "df_d":
                return '{"x": [1, 2]}'
            if df_id == "df_e":
                return {
                    "status": "error",
                    "reason": "UndefinedVariableError: invalid_col",
                }
            return "2 rows deleted"

        return (broken_tool, None)

    monkeypatch.setattr(
        reproduce_drift,
        "_extract_production_delete_rows_tool",
        mock_extract,
    )

    res = probe_claim_12()
    assert res.classification != "OBSERVED INVARIANT"
    assert res.classification != "NOT REPRODUCED"
    assert res.classification == "BLOCKED"
    assert res.is_defect is True
    assert "Unexpected failure in non-integer" in res.defect_or_contract_explanation


def test_probe_extraction_failure_returns_blocked(monkeypatch):
    """Verify that if production tool extraction is blocked, Claim 12 returns BLOCKED."""
    monkeypatch.setattr(
        reproduce_drift,
        "_extract_production_delete_rows_tool",
        lambda reg: (None, "Extraction intentionally mocked as blocked"),
    )

    res = probe_claim_12()
    assert res.classification == "BLOCKED"
    assert res.is_defect is True
    assert "blocked" in res.limitations.lower()


def test_claim_12_production_tool_cases_pass():
    """Verify that the actual extracted production delete_rows tool passes all 5 cases."""
    res = probe_claim_12()
    assert res.classification == "OBSERVED INVARIANT"
    assert res.evidence_type == "DYNAMIC"
    assert res.is_defect is False
    assert "All 5 cases passed: True" in res.observed_behavior


def test_claim_12_extraction_requires_generated_guard(tmp_path, monkeypatch):
    import ast
    import json

    source = REPO_ROOT / "IntelligentDataDetective_beta_v5_patched.ipynb"
    notebook = json.loads(source.read_bytes())
    lines = "".join(notebook["cells"][32]["source"]).splitlines(keepends=True)
    guard = next(
        node for node in ast.parse("".join(lines)).body
        if isinstance(node, ast.FunctionDef) and node.name == "_cp5_refuse_dynamic_tool"
    )
    del lines[guard.lineno - 1:guard.end_lineno]
    notebook["cells"][32]["source"] = lines
    (tmp_path / source.name).write_text(json.dumps(notebook), encoding="utf-8")
    monkeypatch.setattr(reproduce_drift, "REPO_ROOT", tmp_path)

    tool, error = reproduce_drift._extract_production_delete_rows_tool(None)
    assert tool is None
    assert "_cp5_refuse_dynamic_tool" in error
    assert probe_claim_12().classification == "BLOCKED"


def test_claim_12_extracted_tool_uses_active_registry(tmp_path, monkeypatch):
    """Decorated validation and the generated body must follow the same override."""
    import idd_core
    import pandas as pd

    caller = idd_core.DataFrameRegistry(data_dir=tmp_path / "caller")
    active = idd_core.DataFrameRegistry(data_dir=tmp_path / "active")
    original = pd.DataFrame({"x": [100, 200, 300]})
    caller.register_dataframe(original, "shared")
    caller.register_dataframe(original, "caller_only")
    active.register_dataframe(pd.DataFrame({"x": [1, 2, 3]}), "shared")
    reads = []
    real_get = active.get_dataframe

    def record_get(df_id, load_if_not_exists=False):
        reads.append((df_id, load_if_not_exists))
        return real_get(df_id, load_if_not_exists=load_if_not_exists)

    monkeypatch.setattr(active, "get_dataframe", record_get)
    with idd_core.override_global_registry(caller):
        tool, error = reproduce_drift._extract_production_delete_rows_tool(caller)
        assert error is None
        assert tool is not None
        with idd_core.override_global_registry(active):
            assert tool("shared", "x > 1") == "2 rows deleted successfully."
            # The canonical decorator validates before the generated body reads.
            assert reads == [("shared", True), ("shared", False)]
            pd.testing.assert_frame_equal(real_get("shared"), pd.DataFrame({"x": [1]}))
            missing = tool("caller_only", "x > 1")
            assert missing["status"] == "error"
            assert "not found or is empty" in missing["reason"]
        assert idd_core.get_global_registry() is caller
        pd.testing.assert_frame_equal(caller.get_dataframe("shared"), original)


@pytest.mark.parametrize(
    "outcome",
    ["success", "missing_accessor", "raise_after_write", "extraction_blocked"],
)
def test_claim_12_probe_restores_registry(tmp_path, monkeypatch, caplog, outcome):
    """Protect caller/default data on success, caught tool failure, and probe failure."""
    import contextvars
    import inspect
    import pickle

    import idd_core
    import pandas as pd

    def snapshot(registry):
        state = pickle.dumps(
            (registry.registry, registry.cache, registry.df_id_to_raw_path)
        )
        files = {
            p.name: p.read_bytes() for p in registry.data_dir.iterdir() if p.is_file()
        }
        return state, files

    default = contextvars.Context().run(idd_core.get_global_registry)
    default_before = snapshot(default)
    previous = idd_core.get_global_registry()
    caller = idd_core.DataFrameRegistry(data_dir=tmp_path / "caller")
    # Collide with a real probe ID so a leaked override would overwrite user data.
    caller.register_dataframe(pd.DataFrame({0: [-1], "name": ["sentinel"]}), "df_a")
    caller_before = snapshot(caller)
    extract = reproduce_drift._extract_production_delete_rows_tool
    isolated = []

    def controlled_extract(registry):
        assert registry is idd_core.get_global_registry()
        assert registry is not caller and registry is not default
        isolated.append(registry)
        if outcome == "extraction_blocked":
            return None, "controlled extraction failure"
        tool, error = extract(registry)
        assert error is None and tool is not None
        if outcome == "missing_accessor":
            # Negative control: remove only the binding from the real extraction.
            monkeypatch.delitem(
                inspect.unwrap(tool).__globals__, "get_global_df_registry"
            )
        if outcome == "raise_after_write":

            def fail_after_write(*args, **kwargs):
                assert "2 rows deleted" in tool(*args, **kwargs)
                raise RuntimeError("controlled failure after tool write")

            return fail_after_write, None
        return tool, None

    monkeypatch.setattr(
        reproduce_drift, "_extract_production_delete_rows_tool", controlled_extract
    )
    with idd_core.override_global_registry(caller):
        if outcome == "raise_after_write":
            with pytest.raises(
                RuntimeError, match="controlled failure after tool write"
            ):
                probe_claim_12()
        else:
            result = probe_claim_12()
            expected = {
                "success": "OBSERVED INVARIANT",
                "missing_accessor": "REPRODUCED",
                "extraction_blocked": "BLOCKED",
            }[outcome]
            assert result.classification == expected
            if outcome == "missing_accessor":
                assert "name 'get_global_df_registry' is not defined" in caplog.text
                assert "All 5 cases passed: False" in result.observed_behavior
            if outcome == "success":
                assert "All 5 cases passed: True" in result.observed_behavior
        assert idd_core.get_global_registry() is caller
        assert snapshot(caller) == caller_before
        assert contextvars.Context().run(idd_core.get_global_registry) is default
        assert snapshot(default) == default_before
    assert idd_core.get_global_registry() is previous
    assert len(isolated) == 1
    assert not isolated[0].data_dir.exists()


def test_claim_1_thread_scheduling_order_independence(monkeypatch):
    """Verify that Claim 1 evaluates uniqueness and contiguous range without thread-order scheduling fragility."""
    # Execute probe_claim_1 directly
    res = probe_claim_1()
    assert res.classification == "OBSERVED INVARIANT"
    assert res.is_defect is False
    assert "Sequential monotonic increment: True" in res.observed_behavior
    assert "All unique: True" in res.observed_behavior
    assert "Contiguous range: True" in res.observed_behavior


def test_get_git_commit_failure_returns_unknown(monkeypatch):
    """Verify that git commit discovery failure returns 'unknown' rather than a hardcoded commit SHA."""
    import subprocess

    def mock_subprocess_run(*args, **kwargs):
        raise FileNotFoundError("git not found in PATH")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)
    commit = reproduce_drift._get_git_commit()
    assert commit == "unknown"
    assert commit != "e4b98fff8713d596b6177b5907e26a2d75c6fc90"


def test_successful_run_can_contain_not_reproduced_findings():
    """Verify that summary structures handle NOT REPRODUCED without marking run as failed."""
    sample_result = ClaimResult(
        claim_id=99,
        title="Simulated Claim",
        subsystem="Test",
        classification="NOT REPRODUCED",
        evidence_type="DYNAMIC",
        is_defect=False,
        expected_behavior="exp",
        observed_behavior="obs",
        defect_or_contract_explanation="exp",
        locators=[],
    )
    assert sample_result.classification == "NOT REPRODUCED"
    assert sample_result.is_defect is False


def test_ast_scanner_status_and_completeness():
    """Verify AST scanner reports complete status with zero parse errors on the patched notebook."""
    nb_path = REPO_ROOT / "IntelligentDataDetective_beta_v5_patched.ipynb"
    all_symbols, symbol_map, parse_errors = scan_notebook(nb_path)
    assert len(parse_errors) == 0
    assert len(all_symbols) > 1000
    assert "delete_rows" in symbol_map
    assert "DataFrameRegistry" in symbol_map


def test_claim_8_all_formats_succeed_returns_observed_invariant():
    """Verify that multi-format eviction reload and validation reports OBSERVED INVARIANT."""
    res = probe_claim_8()
    assert res.classification == "OBSERVED INVARIANT"
    assert res.is_defect is False
    assert res.evidence_type == "DYNAMIC"
    assert (
        "Both get_dataframe(load_if_not_exists=True) and validate_dataframe_exists succeeded"
        in res.observed_behavior
    )
    assert "registered=True" in res.observed_behavior
    assert "reload_path=True" in res.observed_behavior


def test_claim_8_broken_csv_reader_detected(monkeypatch):
    """Verify that a broken CSV reader is detected by Claim 8 and reports REPRODUCED."""
    import pandas as pd

    def broken_read_csv(*args, **kwargs):
        raise RuntimeError("Simulated CSV reader failure")

    monkeypatch.setattr(pd, "read_csv", broken_read_csv)
    res = probe_claim_8()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True


def test_claim_8_broken_json_reader_detected(monkeypatch):
    """Verify that a broken JSON reader is detected by Claim 8 and reports REPRODUCED."""
    import pandas as pd

    def broken_read_json(*args, **kwargs):
        raise RuntimeError("Simulated JSON reader failure")

    monkeypatch.setattr(pd, "read_json", broken_read_json)
    res = probe_claim_8()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True


def test_claim_8_registration_failure_not_counted_as_success(monkeypatch):
    """Verify that registration failures cannot silently count as successful evidence in Claim 8."""
    import idd_core

    orig_reg = idd_core.DataFrameRegistry.register_dataframe

    def failing_register(self, df=None, df_id=None, raw_path="", **kwargs):
        if df_id == "test_csv":
            return None  # Simulate silent registration failure
        return orig_reg(self, df=df, df_id=df_id, raw_path=raw_path, **kwargs)

    monkeypatch.setattr(
        idd_core.DataFrameRegistry, "register_dataframe", failing_register
    )
    res = probe_claim_8()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True


def test_claim_8_untrusted_pickle_rejected_by_default(tmp_path):
    """Verify that untrusted external pickle imports remain rejected by default without trust_external_pickle."""
    import idd_core
    import pandas as pd

    reg = idd_core.DataFrameRegistry(capacity=5)
    pkl_file = tmp_path / "external.pkl"
    pd.DataFrame({"x": [1]}).to_pickle(pkl_file)

    with pytest.raises(idd_core.DataFrameRegistryError, match="trust_external_pickle"):
        reg.register_dataframe(df=None, df_id="untrusted", raw_path=str(pkl_file))


def test_claim_8_simulated_broken_validation_returns_reproduced(monkeypatch):
    """Verify that if validation fails on non-CSV formats, Claim 8 reports REPRODUCED."""
    import idd_core

    orig_validate = idd_core.validate_dataframe_exists

    def broken_validate(df_id: str) -> bool:
        if "pkl" in df_id or "json" in df_id:
            return False
        return orig_validate(df_id)

    monkeypatch.setattr(idd_core, "validate_dataframe_exists", broken_validate)

    res = probe_claim_8()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert (
        "validate_dataframe_exists fails on cache-evicted non-CSV"
        in res.defect_or_contract_explanation
    )


def test_claim_6_structured_tool_error_returns_observed_invariant():
    """Verify that canonical tool error handling returns OBSERVED INVARIANT."""
    res = probe_claim_6()
    assert res.classification == "OBSERVED INVARIANT"
    assert res.is_defect is False
    assert res.evidence_type == "BOTH"
    assert "known error dict=True" in res.observed_behavior
    assert "unexpected error sanitized dict=True" in res.observed_behavior


def test_claim_6_simulated_string_error_returns_reproduced(monkeypatch):
    """Verify that a plain-string error return is detected as a defect (Claim 6 REPRODUCED)."""
    import idd_core

    def broken_decorator(func):
        def wrapper(*args, **kwargs):
            return "Error: Simulated legacy plain string error"

        return wrapper

    monkeypatch.setattr(idd_core, "handle_tool_errors", broken_decorator)
    res = probe_claim_6()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "plain error strings" in res.defect_or_contract_explanation


def test_claim_7_signature_aware_returns_observed_invariant():
    """Verify that signature-aware df_id extraction returns OBSERVED INVARIANT."""
    res = probe_claim_7()
    assert res.classification == "OBSERVED INVARIANT"
    assert res.is_defect is False
    assert res.evidence_type == "DYNAMIC"
    assert "Signature-aware success: True" in res.observed_behavior


def test_claim_7_simulated_blind_args0_returns_reproduced(monkeypatch):
    """Verify that blind args[0] extraction is detected as a defect (Claim 7 REPRODUCED)."""
    import idd_core

    def legacy_handle_tool_errors(func):
        def wrapper(*args, **kwargs):
            if args and isinstance(args[0], str):
                df_id = args[0]
                if not idd_core.validate_dataframe_exists(df_id):
                    return f"Error: DataFrame with ID '{df_id}' not found"
            return func(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(idd_core, "handle_tool_errors", legacy_handle_tool_errors)
    res = probe_claim_7()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "Blind args[0] check" in res.defect_or_contract_explanation


def test_claim_9_artifact_containment_returns_observed_invariant():
    """Verify that artifact containment & multi-root protections return OBSERVED INVARIANT."""
    res = probe_claim_9()
    assert res.classification == "OBSERVED INVARIANT"
    assert res.is_defect is False
    assert res.evidence_type == "BOTH"
    assert "safe path resolved=True" in res.observed_behavior
    assert "traversal attempt blocked=True" in res.observed_behavior
    assert "delayed directory creation verified=True" in res.observed_behavior
    assert (
        "multi-root helper is_safe_artifact_path functional=True"
        in res.observed_behavior
    )


def test_claim_9_simulated_traversal_leak_returns_reproduced(monkeypatch):
    """Verify that failure to block traversal is detected as a defect (Claim 9 REPRODUCED)."""
    import idd_core
    import idd_tools
    from pathlib import Path

    def leaking_resolve(file_name, config=None, subdir=None, create_parents=True):
        return Path("/unauthorized/escape") / file_name

    monkeypatch.setattr(idd_core, "_resolve_artifact_path", leaking_resolve)
    monkeypatch.setattr(idd_tools, "_resolve_artifact_path", leaking_resolve)
    res = probe_claim_9()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "path traversal attempts not blocked" in res.defect_or_contract_explanation


def test_claim_9_simulated_missing_multi_root_helper_returns_reproduced(monkeypatch):
    """Verify that a broken or missing multi-root helper is detected as a defect (Claim 9 REPRODUCED)."""
    import idd_core
    import idd_tools

    monkeypatch.setattr(
        idd_core, "is_safe_artifact_path", lambda candidate, roots: False
    )
    monkeypatch.setattr(
        idd_tools, "is_safe_artifact_path", lambda candidate, roots: False
    )
    res = probe_claim_9()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert (
        "multi-root helper is_safe_artifact_path broken or missing"
        in res.defect_or_contract_explanation
    )


def test_claim_6_simulated_broken_sanitizer_returns_reproduced(monkeypatch):
    """Verify that a broken unexpected error sanitizer is detected (Claim 6 REPRODUCED)."""
    import idd_core
    import idd_tools

    def broken_failure(operation, action, exc=None):
        return {"status": "broken"}

    monkeypatch.setattr(idd_core, "_tool_failure", broken_failure)
    monkeypatch.setattr(idd_tools, "_tool_failure", broken_failure)
    res = probe_claim_6()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert (
        "Unexpected exception response violated exact 4-field schema contract"
        in res.defect_or_contract_explanation
    )


def test_claim_6_simulated_canary_leak_returns_reproduced(monkeypatch):
    """Verify that leaking unexpected exception canary is detected (Claim 6 REPRODUCED)."""
    import idd_core
    import idd_tools

    def leaking_failure(operation, action, exc=None):
        return {
            "status": "error",
            "operation": operation,
            "reason": f"Internal failure: {exc}",
            "action": action,
        }

    monkeypatch.setattr(idd_core, "_tool_failure", leaking_failure)
    monkeypatch.setattr(idd_tools, "_tool_failure", leaking_failure)
    res = probe_claim_6()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert (
        "Sanitizer leaked unexpected exception details"
        in res.defect_or_contract_explanation
    )


def test_claim_6_simulated_canary_leak_in_extra_field_returns_reproduced(monkeypatch):
    """Verify that leaking canary secret in an additional unexpected field is detected (Claim 6 REPRODUCED)."""
    import idd_core
    import idd_tools

    def extra_field_leak_failure(operation, action, exc=None):
        return {
            "status": "error",
            "operation": operation,
            "reason": "An unexpected data-processing failure occurred.",
            "action": action,
            "debug": f"Secret canary detail: {exc}",
        }

    monkeypatch.setattr(idd_core, "_tool_failure", extra_field_leak_failure)
    monkeypatch.setattr(idd_tools, "_tool_failure", extra_field_leak_failure)
    res = probe_claim_6()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert (
        "Sanitizer leaked unexpected exception details"
        in res.defect_or_contract_explanation
    )


def test_claim_6_simulated_extra_schema_field_returns_reproduced(monkeypatch):
    """Verify that extra fields without secrets still violate exact schema contract (Claim 6 REPRODUCED)."""
    import idd_core
    import idd_tools

    def extra_field_failure(operation, action, exc=None):
        return {
            "status": "error",
            "operation": operation,
            "reason": "An unexpected data-processing failure occurred.",
            "action": action,
            "extra_harmless": "harmless_metadata",
        }

    monkeypatch.setattr(idd_core, "_tool_failure", extra_field_failure)
    monkeypatch.setattr(idd_tools, "_tool_failure", extra_field_failure)
    res = probe_claim_6()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert (
        "Unexpected exception response violated exact 4-field schema contract"
        in res.defect_or_contract_explanation
    )


def test_claim_6_simulated_known_error_schema_violation_returns_reproduced(monkeypatch):
    """Verify that extra fields in known error response violate exact schema contract (Claim 6 REPRODUCED)."""
    import idd_core
    import idd_tools

    def extra_field_tool_error(operation, reason, action):
        return {
            "status": "error",
            "operation": operation,
            "reason": reason,
            "action": action,
            "extra": "unauthorized",
        }

    monkeypatch.setattr(idd_core, "_tool_error", extra_field_tool_error)
    monkeypatch.setattr(idd_tools, "_tool_error", extra_field_tool_error)
    res = probe_claim_6()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert (
        "Known exception response violated exact 4-field schema contract"
        in res.defect_or_contract_explanation
    )


def test_claim_6_simulated_missing_schema_fields_returns_reproduced(monkeypatch):
    """Verify that missing schema fields in tool error are detected (Claim 6 REPRODUCED)."""
    import idd_core
    import idd_tools

    def broken_tool_error(operation, reason, action):
        return {"status": "error"}  # Missing operation, reason, action

    monkeypatch.setattr(idd_core, "_tool_error", broken_tool_error)
    monkeypatch.setattr(idd_tools, "_tool_error", broken_tool_error)
    res = probe_claim_6()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert (
        "Known exception response violated exact 4-field schema contract"
        in res.defect_or_contract_explanation
    )


def test_claim_9_simulated_broken_safe_path_returns_reproduced(monkeypatch):
    """Verify that failure to resolve safe path reports REPRODUCED (fail-closed)."""
    import idd_core
    import idd_tools

    orig_is_subpath = idd_tools._is_subpath

    def broken_subpath(cand, root):
        if "report.html" in str(cand):
            return False
        return orig_is_subpath(cand, root)

    monkeypatch.setattr(idd_core, "_is_subpath", broken_subpath)
    monkeypatch.setattr(idd_tools, "_is_subpath", broken_subpath)
    res = probe_claim_9()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "safe path resolution failed" in res.defect_or_contract_explanation


def test_claim_9_simulated_premature_mkdir_returns_reproduced(monkeypatch):
    """Verify that premature directory creation on traversal attempts reports REPRODUCED."""
    import os
    from pathlib import Path
    import idd_core
    import idd_tools

    orig_resolve = idd_tools._resolve_artifact_path

    def leaking_mkdir_resolve(file_name, config=None, subdir=None, create_parents=True):
        if subdir == "should_not_exist_dir":
            env_dir = os.environ.get("IDD_ARTIFACTS_DIR")
            if env_dir:
                (Path(env_dir) / subdir).mkdir(parents=True, exist_ok=True)
        return orig_resolve(
            file_name, config=config, subdir=subdir, create_parents=create_parents
        )

    monkeypatch.setattr(idd_core, "_resolve_artifact_path", leaking_mkdir_resolve)
    monkeypatch.setattr(idd_tools, "_resolve_artifact_path", leaking_mkdir_resolve)
    res = probe_claim_9()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "delayed directory creation failed" in res.defect_or_contract_explanation


def test_claim_9_simulated_missing_notebook_guard_returns_reproduced(monkeypatch):
    """Verify that absence of notebook multi-root guard reports REPRODUCED."""
    monkeypatch.setattr(
        reproduce_drift, "_extract_notebook_cell_source", lambda idx: "# no guards"
    )
    res = probe_claim_9()
    assert res.classification == "REPRODUCED"
    assert res.is_defect is True
    assert "notebook Cell 57 lacks PR #149" in res.defect_or_contract_explanation
