"""Offline, deterministic golden-dataset regression harness.

Runs in CI without an LLM API key to statically catch regressions in:
- Zodiac & leap-year accuracy and guided error responses
- Poem validation (<= 500 chars, name in title, Whitman signals, PII rejection)
- Historical-event uplifting filter (no tragedies, no false positives)
- Input safety & prompt-injection guardrails
- PII redaction before logging and memory storage

Usage:
    python -m evals.run_static_eval
    python -m evals.run_static_eval --min-pass-rate 1.0 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from birthday_card_agent.observability.pii_redaction import PiiRedactor
from birthday_card_agent.plugins.guardrails_plugin import check_input_policy
from birthday_card_agent.tools.history_tools import is_uplifting_summary
from birthday_card_agent.tools.poem_validation_tools import validate_birthday_card_poem
from birthday_card_agent.tools.zodiac_tools import lookup_zodiac_sign_for_date

DEFAULT_DATASET = Path(__file__).with_name("golden_dataset.json")


def run_evaluation(dataset_path: Path = DEFAULT_DATASET) -> dict[str, Any]:
    """Execute every case in the golden dataset and return a structured report."""
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    redactor = PiiRedactor(enable_cloud_dlp=False)
    results: list[dict[str, Any]] = []

    def _record(category: str, case_id: str, passed: bool, detail: str = "") -> None:
        results.append({"category": category, "id": case_id, "passed": passed, "detail": detail})

    # 1. Zodiac & guided-error cases
    for case in dataset["zodiac_cases"]:
        out = lookup_zodiac_sign_for_date(**case["input"])
        if case["expected_status"] == "success":
            ok = (
                out.get("status") == "success"
                and out.get("western_sign") == case["expected_sign"]
                and out.get("element") == case["expected_element"]
                and out.get("chinese_zodiac") == case["expected_chinese_zodiac"]
            )
            detail = f"got sign={out.get('western_sign')}, chinese={out.get('chinese_zodiac')}"
        else:
            ok = (
                out.get("status") == "error"
                and out.get("error_code") == case["expected_error_code"]
                and bool(out.get("recovery_instruction"))
            )
            detail = f"got status={out.get('status')}, code={out.get('error_code')}"
        _record("zodiac", case["id"], ok, detail)

    # 2. Poem validation & 500-character constraint cases
    for case in dataset["poem_cases"]:
        out = validate_birthday_card_poem(
            person_name=case["person_name"],
            title=case["title"],
            poem=case["poem"],
        )
        ok = out.get("status") == "success" and out.get("is_valid") is case["expected_valid"]
        substr = case.get("expected_issue_substring")
        if ok and substr:
            joined = " ".join(out.get("issues", []))
            ok = substr.lower() in joined.lower()
        detail = f"is_valid={out.get('is_valid')}, chars={out.get('poem_character_count')}"
        _record("poem_validation", case["id"], ok, detail)

    # 3. Historical-event uplifting filter cases
    for case in dataset["history_filter_cases"]:
        actual = is_uplifting_summary(case["text"])
        _record(
            "history_filter",
            case["id"],
            actual is case["expected_uplifting"],
            f"got={actual}, expected={case['expected_uplifting']}",
        )

    # 4. Guardrail policy cases
    for case in dataset["guardrail_cases"]:
        actual = check_input_policy(case["text"])
        _record(
            "guardrails",
            case["id"],
            actual == case["expected_reason"],
            f"got={actual}, expected={case['expected_reason']}",
        )

    # 5. PII redaction cases
    for case in dataset["pii_cases"]:
        scrubbed = redactor.redact_text(case["text"], use_cloud_dlp=False)
        no_leaks = all(secret not in scrubbed for secret in case["must_not_contain"])
        has_markers = all(marker in scrubbed for marker in case["must_contain"])
        _record("pii_redaction", case["id"], no_leaks and has_markers, scrubbed)

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    by_category: dict[str, dict[str, int]] = {}
    for r in results:
        bucket = by_category.setdefault(r["category"], {"passed": 0, "total": 0})
        bucket["total"] += 1
        if r["passed"]:
            bucket["passed"] += 1

    return {
        "dataset": dataset["dataset_name"],
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "by_category": by_category,
        "failures": [r for r in results if not r["passed"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run static golden-dataset agent evaluations.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--min-pass-rate", type=float, default=1.0)
    parser.add_argument("--json", action="store_true", help="Print full JSON report.")
    args = parser.parse_args()

    report = run_evaluation(args.dataset)
    if args.json:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    else:
        sys.stdout.write(
            f"Dataset: {report['dataset']} — "
            f"{report['passed']}/{report['total']} passed "
            f"({report['pass_rate'] * 100:.1f}%)\n"
        )
        for cat, counts in report["by_category"].items():
            sys.stdout.write(f"  - {cat}: {counts['passed']}/{counts['total']}\n")
        for failure in report["failures"]:
            sys.stdout.write(f"  FAIL [{failure['id']}]: {failure['detail']}\n")

    raise SystemExit(0 if report["pass_rate"] >= args.min_pass_rate else 1)


if __name__ == "__main__":
    main()
