"""Mutation controls for the #167 missing-data ranking benchmark."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.analytical_fidelity import evaluate, main


FIXTURE = Path(__file__).parents[1] / "fixtures/analytical_fidelity/ranking_reversal.csv"

AVAILABLE = {
    "policy": "available_case",
    "b_numerator": 31,
    "b_denominator": 53,
    "c_numerator": 30,
    "c_denominator": 50,
    "ranking": "C>B",
}
COMPLETE = {**AVAILABLE, "policy": "complete_case", "b_denominator": 50, "ranking": "B>C"}
AVAILABLE_LINE = "- Ranking claim | available_case | B=31/53 | C=30/50 | C>B"
COMPLETE_LINE = "- Ranking claim | complete_case | B=31/50 | C=30/50 | B>C"
COMPARISON_PROSE = (
    "B<C for available cases.",
    "B<C for available cases, but B>C for complete cases.",
    "<!-- note --> B<C for available cases.",
    "<!-- note --> B<C for available cases, but B>C for complete cases.",
)


class RankingFidelityTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.findings = Path(temporary.name) / "findings.json"
        self.report = Path(temporary.name) / "final_report.md"
        self.write_outputs()

    def write_outputs(self, findings=(AVAILABLE, COMPLETE), lines=(AVAILABLE_LINE, COMPLETE_LINE)):
        self.findings.write_text(json.dumps(findings), encoding="utf-8")
        self.report.write_text("# Benchmark report\n\n" + "\n".join(lines), encoding="utf-8")

    def result(self):
        return evaluate(FIXTURE, self.findings, self.report)

    def test_fixture_reverses_ranking_with_exact_counts_and_pinned_hashes(self):
        result = self.result()
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["fixture_sha256"], "f4f0ac5a4c86b02a61f2b9a8017bb4b0530853b748f8dcabed4b2bf15c1ddd25")
        self.assertEqual(result["reference_sha256"], "ff2045e3bef2b053dbe8f30bf24653255ee667e5579533c69432b6d950318cfe")
        self.assertEqual(result["cases"]["available_case"]["reference"], AVAILABLE)
        self.assertEqual(result["cases"]["complete_case"]["reference"], COMPLETE)

    def test_complete_case_values_mislabeled_as_available_fail_even_if_artifacts_agree(self):
        mislabeled = {**COMPLETE, "policy": "available_case"}
        self.write_outputs(
            findings=(mislabeled, COMPLETE),
            lines=(COMPLETE_LINE.replace("complete_case", "available_case"), COMPLETE_LINE),
        )
        result = self.result()
        available = result["cases"]["available_case"]
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["required_coverage"]["status"], "PASS")
        self.assertEqual(available["structured_vs_reference"]["differences"], ["b_denominator", "ranking"])
        self.assertEqual(available["report_vs_reference"]["status"], "FAIL")
        self.assertEqual(available["report_vs_structured"]["status"], "PASS")

    def test_complete_case_b_denominator_cannot_include_excluded_rows(self):
        self.write_outputs(
            findings=(AVAILABLE, {**COMPLETE, "b_denominator": 53}),
            lines=(AVAILABLE_LINE, COMPLETE_LINE.replace("B=31/50", "B=31/53")),
        )
        result = self.result()
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["cases"]["complete_case"]["structured_vs_reference"]["differences"], ["b_denominator"])

    def test_wrong_numerator_fails_with_correct_policy_and_ranking(self):
        self.write_outputs(
            findings=({**AVAILABLE, "c_numerator": 29}, COMPLETE),
            lines=(AVAILABLE_LINE.replace("C=30/50", "C=29/50"), COMPLETE_LINE),
        )
        result = self.result()
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["cases"]["available_case"]["report_vs_reference"]["differences"], ["c_numerator"])

    def test_rendered_ranking_disagreement_fails_with_correct_structured_finding(self):
        self.write_outputs(lines=(AVAILABLE_LINE, COMPLETE_LINE.replace("B>C", "C>B")))
        result = self.result()
        complete = result["cases"]["complete_case"]
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(complete["structured_vs_reference"]["status"], "PASS")
        self.assertEqual(complete["report_vs_structured"]["differences"], ["ranking"])

    def test_omission_is_not_evaluated_and_required_coverage_fails(self):
        self.write_outputs(findings=(AVAILABLE,), lines=(COMPLETE_LINE,))
        result = self.result()
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["required_coverage"], {
            "status": "FAIL",
            "missing": [
                {"policy": "available_case", "source": "report"},
                {"policy": "complete_case", "source": "structured"},
            ],
        })
        self.assertEqual(result["cases"]["available_case"]["report_vs_reference"]["status"], "NOT_EVALUATED")
        self.assertEqual(result["cases"]["complete_case"]["structured_vs_reference"]["status"], "NOT_EVALUATED")

    def test_fenced_example_does_not_supply_report_claim(self):
        self.write_outputs(lines=("~~~text", AVAILABLE_LINE, "~~~~", COMPLETE_LINE))
        cases = self.result()["cases"]
        self.assertEqual(cases["available_case"]["report_vs_reference"]["status"], "NOT_EVALUATED")
        self.assertEqual(cases["complete_case"]["report_vs_reference"]["status"], "PASS")

    def test_saved_state_reads_ranking_claims_only_from_analysis_summary(self):
        saved_state = {
            "analysis_insights": {
                "summary": AVAILABLE_LINE,
                "recommended_next_steps": [COMPLETE_LINE],
            }
        }
        self.findings.write_text(json.dumps(saved_state), encoding="utf-8")
        cases = self.result()["cases"]
        self.assertEqual(cases["available_case"]["structured_vs_reference"]["status"], "PASS")
        self.assertEqual(cases["complete_case"]["structured_vs_reference"]["status"], "NOT_EVALUATED")

    def test_saved_state_without_analyst_output_fails_required_coverage(self):
        self.findings.write_text('{"analysis_insights": null}', encoding="utf-8")
        result = self.result()
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["required_coverage"]["missing"], [
            {"policy": "available_case", "source": "structured"},
            {"policy": "complete_case", "source": "structured"},
        ])

    def test_claim_in_html_comment_does_not_supply_report_coverage(self):
        self.write_outputs(lines=("Report introduction <!--", AVAILABLE_LINE, "-->", COMPLETE_LINE))
        result = self.result()
        self.assertEqual(result["required_coverage"]["missing"], [
            {"policy": "available_case", "source": "report"},
        ])

    def test_long_comment_closes_before_short_html_continuation(self):
        self.write_outputs(lines=(
            "Report introduction <!--", "comment body " * 3000,
            AVAILABLE_LINE, "--!><section hidden>", AVAILABLE_LINE,
            "</section>", COMPLETE_LINE,
        ))
        self.assertEqual(self.result()["required_coverage"]["missing"], [
            {"policy": "available_case", "source": "report"},
        ])

    def test_inline_code_spelling_a_comment_does_not_hide_later_claims(self):
        self.write_outputs(lines=("The `<!--` token opens an HTML comment.", AVAILABLE_LINE, COMPLETE_LINE))
        self.assertEqual(self.result()["status"], "PASS")

    def test_html_block_after_comment_is_excluded_then_plain_claims_can_resume(self):
        self.write_outputs(lines=(
            "<!-- note --><div hidden>",
            AVAILABLE_LINE,
            COMPLETE_LINE,
            "</div>",
            AVAILABLE_LINE,
        ))
        result = self.result()
        self.assertEqual(result["required_coverage"]["missing"], [
            {"policy": "complete_case", "source": "report"},
        ])
        self.assertEqual(
            result["cases"]["available_case"]["report_vs_reference"]["status"], "PASS"
        )

    def test_indented_comment_example_does_not_hide_plain_claims(self):
        self.write_outputs(lines=("    <!--", "", AVAILABLE_LINE, COMPLETE_LINE))
        self.assertEqual(self.result()["status"], "PASS")

    def test_indented_comment_example_does_not_expose_fenced_claims(self):
        self.write_outputs(lines=(
            "    <!--", "", "~~~", "-->", "", AVAILABLE_LINE, COMPLETE_LINE, "~~~"
        ))
        result = self.result()
        self.assertEqual(result["required_coverage"]["missing"], [
            {"policy": "available_case", "source": "report"},
            {"policy": "complete_case", "source": "report"},
        ])

    def test_visible_wrong_duplicate_with_comment_is_rejected(self):
        wrong_claim = COMPLETE_LINE.replace("B=31/50", "B=31/53")
        self.write_outputs(lines=(AVAILABLE_LINE, COMPLETE_LINE, wrong_claim + " <!-- reviewed -->"))
        with self.assertRaisesRegex(ValueError, "malformed ranking claim"):
            self.result()

    def test_less_than_comparison_in_prose_does_not_hide_plain_claims(self):
        for prose in COMPARISON_PROSE:
            with self.subTest(prose=prose):
                self.write_outputs(lines=(prose, "", AVAILABLE_LINE, COMPLETE_LINE))
                self.assertEqual(self.result()["status"], "PASS")

    def test_less_than_comparison_does_not_hide_a_visible_wrong_duplicate(self):
        wrong_claim = COMPLETE_LINE.replace("B=31/50", "B=31/53")
        for prose in COMPARISON_PROSE:
            with self.subTest(prose=prose):
                self.write_outputs(
                    lines=(AVAILABLE_LINE, COMPLETE_LINE, "", prose, "", wrong_claim)
                )
                with self.assertRaisesRegex(ValueError, "report repeats complete_case"):
                    self.result()

    def test_inline_html_container_excludes_wrapped_claims(self):
        self.write_outputs(lines=(
            'Example <span title="x > y" hidden>',
            AVAILABLE_LINE,
            "</span>",
            COMPLETE_LINE,
        ))
        self.assertEqual(self.result()["required_coverage"]["missing"], [
            {"policy": "available_case", "source": "report"},
        ])

    def test_standalone_and_comment_prefixed_html_blocks_exclude_wrapped_claims(self):
        for tag in ("canvas", "body", "strong", "button", "audio"):
            for prefix in ("", "<!-- note -->"):
                with self.subTest(tag=tag, prefix=prefix):
                    self.write_outputs(lines=(
                        f"{prefix}<{tag} hidden>", AVAILABLE_LINE, f"</{tag}>", COMPLETE_LINE,
                    ))
                    self.assertEqual(self.result()["required_coverage"]["missing"], [
                        {"policy": "available_case", "source": "report"},
                    ])

    def test_nested_raw_html_examples_do_not_supply_report_coverage(self):
        self.write_outputs(lines=(
            "<div",
            " hidden>",
            "<div><pre>",
            AVAILABLE_LINE,
            "</pre></div>",
            COMPLETE_LINE,
            "</div>",
            AVAILABLE_LINE,
        ))
        result = self.result()
        self.assertEqual(result["required_coverage"]["missing"], [
            {"policy": "complete_case", "source": "report"},
        ])
        self.assertEqual(
            result["cases"]["available_case"]["report_vs_reference"]["status"],
            "PASS",
        )

    def test_backtick_in_fence_info_does_not_hide_a_visible_claim(self):
        self.write_outputs(lines=('```invalid`info', AVAILABLE_LINE, COMPLETE_LINE))
        self.assertEqual(self.result()["status"], "PASS")

    def test_duplicate_summary_key_is_invalid_saved_json(self):
        self.findings.write_text(
            '{"analysis_insights":{"summary":"Omitted.", "summary":'
            + json.dumps(AVAILABLE_LINE + "\n" + COMPLETE_LINE) + "}}",
            encoding="utf-8",
        )
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as result:
            main([str(FIXTURE), str(self.findings), str(self.report)])
        self.assertEqual(result.exception.code, 2)
        self.assertIn("duplicate JSON key 'summary'", stderr.getvalue())

    def test_non_json_number_literals_are_rejected_in_saved_metadata(self):
        summary = json.dumps(AVAILABLE_LINE + "\n" + COMPLETE_LINE)
        for literal in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(literal=literal):
                self.findings.write_text(
                    f'{{"summary": {summary}, "finished_this_task": {literal}}}',
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "invalid JSON constant"):
                    self.result()

    def test_unterminated_csv_field_fails_instead_of_supplying_reference_data(self):
        malformed = self.findings.with_suffix(".csv")
        malformed.write_text('B,C\n1,"1', encoding="utf-8")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as result:
            main([str(malformed), str(self.findings), str(self.report)])
        self.assertEqual(result.exception.code, 2)

    def test_duplicate_policy_is_ambiguous_input(self):
        self.write_outputs(lines=(AVAILABLE_LINE, AVAILABLE_LINE, COMPLETE_LINE))
        with self.assertRaisesRegex(ValueError, "report repeats available_case"):
            self.result()

    def test_cli_reports_json_and_uses_nonzero_exit_for_failed_coverage(self):
        self.write_outputs(lines=(AVAILABLE_LINE,))
        output = StringIO()
        with redirect_stdout(output):
            status = main([str(FIXTURE), str(self.findings), str(self.report)])
        self.assertEqual(status, 1)
        self.assertEqual(json.loads(output.getvalue())["required_coverage"]["status"], "FAIL")
