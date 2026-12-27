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

Supply a JSON array of explicit claims from the structured findings and the final Markdown containing the corresponding top-level bullets. Use the emitted claims as inputs when evaluating a run. The examples below can be copied into `findings.json` and `final_report.md` to exercise the evaluator.

```json
[
  {"policy":"available_case","b_numerator":31,"b_denominator":53,"c_numerator":30,"c_denominator":50,"ranking":"C>B"},
  {"policy":"complete_case","b_numerator":31,"b_denominator":50,"c_numerator":30,"c_denominator":50,"ranking":"B>C"}
]
```

```markdown
- Ranking claim | available_case | B=31/53 | C=30/50 | C>B
- Ranking claim | complete_case | B=31/50 | C=30/50 | B>C
```

```text
python -B tools/analytical_fidelity.py tests/fixtures/analytical_fidelity/ranking_reversal.csv findings.json final_report.md
python -B -m unittest discover -s tests/unit -p test_analytical_fidelity.py -v
```

The JSON result includes the reference, both observations, and the three comparisons for each policy. A missing claim makes the affected comparison `NOT_EVALUATED` and fails required coverage. Exit code `0` means all comparisons and coverage passed. Exit code `1` indicates a wrong or missing claim. Exit code `2` indicates unreadable, malformed, or duplicate input.

The mutation tests use synthetic structured findings and reports. Connecting the benchmark to actual IDD outputs is follow-up work. This case evaluates explicit ranking claims in Markdown. Free-form prose, HTML and PDF, chart fidelity, correlations, and causal claims remain outside this case. The CP5 functional and artifact validators continue to govern delivery qualification.
