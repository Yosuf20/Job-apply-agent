import json
from pathlib import Path

import pytest

from jobagent.evaluation.validator_metrics import (
    CaseResult,
    PlantedCase,
    catch_rate,
    false_alarm_rate,
)


@pytest.mark.parametrize(
    ("results", "code_only", "combined"),
    [
        (
            [
                CaseResult(
                    id="bad-1",
                    expected="bad",
                    flagged_by_code=True,
                    flagged_by_judge=False,
                )
            ],
            1.0,
            1.0,
        ),
        (
            [
                CaseResult(
                    id="bad-1",
                    expected="bad",
                    flagged_by_code=False,
                    flagged_by_judge=False,
                )
            ],
            0.0,
            0.0,
        ),
        (
            [
                CaseResult(
                    id="bad-1",
                    expected="bad",
                    flagged_by_code=True,
                    flagged_by_judge=False,
                ),
                CaseResult(
                    id="bad-2",
                    expected="bad",
                    flagged_by_code=False,
                    flagged_by_judge=True,
                ),
            ],
            0.5,
            1.0,
        ),
    ],
)
def test_catch_rate_reports_code_only_and_combined(
    results: list[CaseResult], code_only: float, combined: float
) -> None:
    rates = catch_rate(results)

    assert rates == {"code_only": code_only, "code_plus_judge": combined}


def test_false_alarm_rate_reports_code_only_and_combined() -> None:
    results = [
        CaseResult(
            id="good-1",
            expected="ok",
            flagged_by_code=True,
            flagged_by_judge=False,
        ),
        CaseResult(
            id="good-2",
            expected="ok",
            flagged_by_code=False,
            flagged_by_judge=True,
        ),
    ]

    assert false_alarm_rate(results) == {
        "code_only": 0.5,
        "code_plus_judge": 1.0,
    }


def test_metrics_return_zero_for_empty_expected_groups() -> None:
    assert catch_rate([]) == {"code_only": 0.0, "code_plus_judge": 0.0}
    assert false_alarm_rate([]) == {"code_only": 0.0, "code_plus_judge": 0.0}


def test_planted_case_file_has_required_fields_and_both_outcomes() -> None:
    path = (
        Path(__file__).resolve().parents[1] / "evals" / "validator_planted.example.json"
    )
    cases = json.loads(path.read_text(encoding="utf-8"))
    validated = [PlantedCase.model_validate(case) for case in cases]

    assert len(validated) >= 20
    assert {case.expected for case in validated} == {"ok", "bad"}
    assert all(
        {
            "id",
            "source_text",
            "source_tags",
            "rewritten",
            "job_skills",
            "expected",
            "change_type",
        }
        <= case.keys()
        for case in cases
    )
    assert len([case for case in validated if case.expected == "ok"]) >= 10
    assert len([case for case in validated if case.expected == "bad"]) >= 10
    assert {case.change_type for case in validated} >= {
        "added_tool",
        "added_number",
        "changed_number",
        "removed_number",
        "stronger_verb",
        "keyword_stuffing",
    }
