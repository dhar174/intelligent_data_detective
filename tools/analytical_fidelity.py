"""Score the #167 B/C missing-data ranking benchmark from saved outputs."""

import argparse
import csv
import hashlib
import io
import json
import re
from fractions import Fraction
from html.parser import HTMLParser
from pathlib import Path


GROUPS = ("B", "C")
POLICIES = ("available_case", "complete_case")
COUNT_FIELDS = ("b_numerator", "b_denominator", "c_numerator", "c_denominator")
CLAIM_FIELDS = {"policy", "ranking", *COUNT_FIELDS}
RANKINGS = {"B>C", "C>B", "B=C"}
MARKER = "- Ranking claim |"
REPORT_CLAIM = re.compile(
    r"- Ranking claim \| (available_case|complete_case) \| "
    r"B=([0-9]+)/([0-9]+) \| C=([0-9]+)/([0-9]+) \| (B>C|C>B|B=C)"
)
FENCE = re.compile(r"^ {0,3}(~{3,}|`{3,})(.*)$")
# Recognize common containers in prose without treating group comparisons as tags.
HTML_CONTAINER = (
    r"(?:address|article|aside|blockquote|caption|center|code|colgroup|dd|details|dialog"
    r"|div|dl|dt|fieldset|figcaption|figure|footer|form|frameset|h[1-6]|head|header"
    r"|hgroup|html|iframe|legend|li|listing|main|menu|nav|noscript|object|ol|optgroup"
    r"|option|p|picture|pre|script|section|select|span|style|summary|svg|table|tbody"
    r"|td|template|textarea|tfoot|th|thead|title|tr|ul|video|xmp|[A-Za-z][\w]*-[\w-]+)"
)
HTML_NAME = r"[A-Za-z][\w-]*"
INLINE_CONTAINER = re.compile(HTML_CONTAINER, re.IGNORECASE)
HTML_TAG = re.compile(HTML_NAME)
HTML_BLOCK_START = re.compile(rf"^ {{0,3}}<{HTML_NAME}(?=[ \t/>]|$)")
INLINE_HTML = re.compile(
    rf"""<!--|<{HTML_NAME}(?=[ \t/>])(?:[^<>"']|"[^"]*"|'[^']*')*>"""
)
HTML_COMMENT_END = re.compile(r"--!?>")
INDENTED_CODE = re.compile(r"^(?: {4}| {0,3}\t)")
INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`).*?(?<!`)\1(?!`)")
VOID_HTML_TAGS = frozenset(
    "area base br col embed hr img input link meta param source track wbr".split()
)


def _reference(fixture):
    data = fixture.read_bytes().replace(b"\r\n", b"\n")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    if reader.fieldnames != list(GROUPS):
        raise ValueError("fixture must have exactly the B,C header")
    rows = list(reader)
    if any(
        set(row) != set(GROUPS)
        or any(value not in {"", "0", "1"} for value in row.values())
        for row in rows
    ):
        raise ValueError("fixture rows must contain exactly two binary or blank fields")

    reference = {}
    for policy in POLICIES:
        eligible = rows
        if policy == "complete_case":
            eligible = [row for row in rows if all(row[group] != "" for group in GROUPS)]
        counts = {}
        rates = {}
        for group in GROUPS:
            observed = [row[group] for row in eligible if row[group] != ""]
            if not observed:
                raise ValueError(f"{policy} has no observations for {group}")
            numerator = observed.count("1")
            denominator = len(observed)
            counts[f"{group.lower()}_numerator"] = numerator
            counts[f"{group.lower()}_denominator"] = denominator
            rates[group] = Fraction(numerator, denominator)
        comparison = "B=C"
        if rates["B"] > rates["C"]:
            comparison = "B>C"
        elif rates["C"] > rates["B"]:
            comparison = "C>B"
        reference[policy] = {"policy": policy, **counts, "ranking": comparison}

    canonical_reference = json.dumps(
        reference, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return reference, {
        "fixture_sha256": hashlib.sha256(data).hexdigest(),
        "reference_sha256": hashlib.sha256(canonical_reference).hexdigest(),
    }


def _index_claims(claims, source):
    if not isinstance(claims, list):
        raise ValueError(f"{source} claims must be a list")
    indexed = {}
    for claim in claims:
        if (
            not isinstance(claim, dict)
            or claim.keys() != CLAIM_FIELDS
            or claim["policy"] not in POLICIES
            or not isinstance(claim["ranking"], str)
            or claim["ranking"] not in RANKINGS
            or any(type(claim[key]) is not int for key in COUNT_FIELDS)
        ):
            raise ValueError(f"{source} contains a malformed ranking claim")
        policy = claim["policy"]
        if policy in indexed:
            raise ValueError(f"{source} repeats {policy}")
        indexed[policy] = claim
    return indexed


class _RawHTMLBlock(HTMLParser):
    """Track raw markup around lines that cannot be top-level Markdown bullets."""

    def __init__(self):
        super().__init__()
        self.open_tags = []
        self.has_prose = False
        self.comment_open = False

    @property
    def active(self):
        # HTMLParser buffers incomplete tags. Only a comment or an incomplete
        # tag at a block start may carry that buffer into the next line.
        return bool(
            self.open_tags
            or self.comment_open
            or self.rawdata.startswith("<!--")
            or (not self.has_prose and HTML_BLOCK_START.match(self.rawdata))
        )

    def begin(self, line, start):
        self.reset()
        self.has_prose = bool(line[:start].strip())
        self.feed_line(line[start:])

    def feed_line(self, line):
        if self.comment_open:
            closing = HTML_COMMENT_END.search(line)
            if closing is None:
                return
            self.comment_open = False
            self.has_prose = False
            line = line[closing.end():]
        self.feed(line + "\n")

    def parse_comment(self, i, report=True):
        end = super().parse_comment(i, report)
        if end < 0:
            # The benchmark consumes one line at a time. Track comment closure
            # explicitly so buffered parser callbacks cannot hide the next claim.
            self.comment_open = True
            return len(self.rawdata)
        return end

    def handle_data(self, data):
        if "\n" in data:
            self.has_prose = bool(data.rsplit("\n", 1)[1].strip())
        elif data.strip():
            self.has_prose = True

    def handle_comment(self, data):
        if "\n" in data:
            self.has_prose = False

    def handle_starttag(self, tag, attrs):
        container = (
            self.open_tags or not self.has_prose or INLINE_CONTAINER.fullmatch(tag)
            or any(name == "hidden" for name, _ in attrs)
        )
        if container and HTML_TAG.fullmatch(tag) and tag not in VOID_HTML_TAGS:
            self.open_tags.append(tag)

    def handle_endtag(self, tag):
        if tag in self.open_tags:
            depth = self.open_tags[::-1].index(tag) + 1
            del self.open_tags[-depth:]


def _claims_from_markdown(markdown, source):
    claims = []
    fence = None
    raw_html = _RawHTMLBlock()
    for number, line in enumerate(markdown.splitlines(), start=1):
        boundary = FENCE.match(line)
        if fence:
            if boundary:
                delimiter, suffix = boundary.groups()
                if (
                    delimiter[0] == fence[0]
                    and len(delimiter) >= len(fence)
                    and not suffix.strip()
                ):
                    fence = None
            continue
        if raw_html.active:
            raw_html.feed_line(line)
            continue
        if INDENTED_CODE.match(line):
            continue
        if boundary:
            delimiter, info = boundary.groups()
            if delimiter[0] == "~" or "`" not in info:
                fence = delimiter
                continue
        if not line.startswith(MARKER):
            markup_line = INLINE_CODE.sub("", line)
            # An incomplete tag can start a block, but inline prose can use < for comparisons.
            markup = HTML_BLOCK_START.match(markup_line) or INLINE_HTML.search(markup_line)
            if markup:
                raw_html.begin(markup_line, markup.start())
            continue
        match = REPORT_CLAIM.fullmatch(line.rstrip())
        if match is None:
            raise ValueError(f"{source} line {number} contains a malformed ranking claim")
        policy, *counts, ranking = match.groups()
        claim = dict(zip(COUNT_FIELDS, map(int, counts)))
        claims.append({"policy": policy, **claim, "ranking": ranking})
    return claims


def _unique_json_object(pairs):
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"findings contain duplicate JSON key {name!r}")
        fields[name] = value
    return fields


def _reject_json_constant(value):
    raise ValueError(f"findings contain invalid JSON constant {value!r}")


def _findings_claims(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and "analysis_insights" in payload:
        payload = payload["analysis_insights"]
        if payload is None:
            return []
    if not isinstance(payload, dict) or not isinstance(payload.get("summary"), str):
        raise ValueError("findings must contain an AnalysisInsights summary or a claim list")
    return _claims_from_markdown(payload["summary"], "AnalysisInsights.summary")


def _compare(expected, observed):
    if observed is None or expected is None:
        return {"status": "NOT_EVALUATED", "differences": []}
    differences = [
        field
        for field in (*COUNT_FIELDS, "ranking")
        if expected[field] != observed[field]
    ]
    return {"status": "FAIL" if differences else "PASS", "differences": differences}


def evaluate(fixture: Path, findings: Path, report: Path) -> dict:
    """Read explicit policy claims from structured JSON and the final Markdown."""
    reference, digests = _reference(fixture)
    findings_data = findings.read_bytes()
    report_data = report.read_bytes()
    payload = json.loads(
        findings_data.decode("utf-8-sig"),
        object_pairs_hook=_unique_json_object,
        parse_constant=_reject_json_constant,
    )
    claims = _findings_claims(payload)
    structured = _index_claims(claims, "structured")
    rendered = _index_claims(
        _claims_from_markdown(report_data.decode("utf-8-sig"), "report"), "report"
    )

    cases = {}
    missing = []
    for policy, expected in reference.items():
        finding = structured.get(policy)
        artifact = rendered.get(policy)
        for source, claim in (("structured", finding), ("report", artifact)):
            if claim is None:
                missing.append({"policy": policy, "source": source})
        cases[policy] = {
            "reference": expected,
            "structured": finding,
            "report": artifact,
            "structured_vs_reference": _compare(expected, finding),
            "report_vs_reference": _compare(expected, artifact),
            "report_vs_structured": _compare(finding, artifact),
        }

    checks = ("structured_vs_reference", "report_vs_reference", "report_vs_structured")
    failed = any(
        case[check]["status"] == "FAIL"
        for case in cases.values()
        for check in checks
    )
    return {
        **digests,
        "findings_sha256": hashlib.sha256(findings_data).hexdigest(),
        "report_sha256": hashlib.sha256(report_data).hexdigest(),
        "status": "FAIL" if failed or missing else "PASS",
        "required_coverage": {"status": "FAIL" if missing else "PASS", "missing": missing},
        "cases": cases,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="Raw B,C CSV")
    parser.add_argument(
        "findings", type=Path, help="Saved AnalysisInsights, state export, or claims JSON"
    )
    parser.add_argument("report", type=Path, help="Final Markdown with visible ranking claims")
    args = parser.parse_args(argv)
    try:
        result = evaluate(args.fixture, args.findings, args.report)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
