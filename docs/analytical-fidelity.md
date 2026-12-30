# Analytical fidelity benchmark

This first [#167 Phase A](https://github.com/dhar174/intelligent_data_detective/issues/167) case checks whether a B/C success-rate ranking stays faithful to its stated missing-data policy as it moves from a structured finding into the final Markdown.

## Reference

The frozen [synthetic CSV](../tests/fixtures/analytical_fidelity/ranking_reversal.csv) has 50 paired rows and three additional rows with a B failure and a missing C observation. `1` is a success, `0` is a failure, and a blank is missing. The oracle reads the raw CSV with the Python standard library and compares exact fractions.

| Policy | Included observations | B | C | Ranking |
| --- | --- | --- | --- | --- |
| `available_case` | Each group's observed values | 31/53 | 30/50 | C > B |
| `complete_case` | Rows where both values are observed | 31/50 | 30/50 | B > C |

- Fixture SHA-256 with LF line endings `f4f0ac5a4c86b02a61f2b9a8017bb4b0530853b748f8dcabed4b2bf15c1ddd25`
- Reference SHA-256 of UTF-8 JSON keyed by policy, with sorted keys and compact separators, `ff2045e3bef2b053dbe8f30bf24653255ee667e5579533c69432b6d950318cfe`

## Run the evaluator

Ask IDD to compute both policies and use one top-level bullet per policy in both `AnalysisInsights.summary` and the final report. Use the template below in the request and let the analyst fill in the counts and ranking. Only plain top-level Markdown bullets count toward coverage. The scorer skips code examples, HTML comments, and claims inside raw HTML blocks. A visible ranking bullet with extra markup, such as a trailing HTML comment, is malformed input.

```markdown
- Ranking claim | <available_case or complete_case> | B=<successes>/<observed> | C=<successes>/<observed> | <B>C, C>B, or B=C>
```

Use the saved JSON serialization of the run's `AnalysisInsights` object and the Markdown at `ReportResults.markdown_report_path` from the same run. The scorer also accepts a saved state JSON object containing `analysis_insights`, or the explicit JSON claim array used by the original benchmark. It reads saved files without importing IDD or contacting a provider. It includes the two input file hashes in the result for audit and replay.

For a local benchmark run whose final state and runtime configuration are already available, save the findings from the native model object as follows.

```python
from idd_tools import _resolve_artifact_path

findings = _resolve_artifact_path("analysis_insights.json", config=run_config, subdir="findings")
findings.write_text(final_state["analysis_insights"].model_dump_json(indent=2), encoding="utf-8")
```

```text
python -B tools/analytical_fidelity.py tests/fixtures/analytical_fidelity/ranking_reversal.csv analysis_insights.json final_report.md
python -B -m unittest discover -s tests/unit -p test_analytical_fidelity.py -v
```

The JSON result includes the reference, both observations, and the three comparisons for each policy. A missing claim makes the affected comparison `NOT_EVALUATED` and fails required coverage. Exit code `0` means all comparisons and coverage passed. Exit code `1` indicates a wrong or missing claim. Exit code `2` indicates unreadable or malformed input, a duplicate policy, or a duplicate JSON key.

## Offline IDD replay

With the repository's test dependencies and LangMem's `orjson` import available, run the focused tests. Give pytest a fresh temporary directory if you want to preserve the generated files.

```text
python -B -m pytest -q --basetemp REPLAY_DIRECTORY tests/unit/test_analytical_fidelity.py tests/integration/test_analytical_fidelity_replay.py
```

The replay registers the frozen CSV and a complete-case subset prepared by the harness. The generated analyst receives counts for both cohorts from the native `query_dataframe` tool. The replay exercises canonical section dispatch, the generated section worker, and the canonical report renderer. The model responses are scripted and network connections are denied. Three fixture images satisfy the renderer's existing figure requirement. The two runs each save `findings/analysis_insights.json` and `reports/final_report.md` beneath their test directory. The faithful replay should pass. The other run deliberately supplies a wrong complete-case denominator in the section response, which the scorer must reject after rendering.

This replay verifies the saved-artifact handoff using a controlled model boundary. Free-form prose, HTML and PDF fidelity, charts, correlations, and causal claims remain outside the ranking case. The CP5 functional and artifact validators continue to govern delivery qualification.
