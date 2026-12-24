import json

import pytest
from pydantic import ValidationError

from jobagent.models import (
    IssueKind,
    TailoredResume,
    TailoringOutcome,
    ValidationIssue,
    ValidationReport,
)


def make_resume() -> TailoredResume:
    return TailoredResume(
        job_id="job-1",
        role_label="engineer",
        summary="",
        skills=[],
        experience=[],
        projects=[],
    )


def test_issue_kind_values_are_stable() -> None:
    assert {kind.value for kind in IssueKind} == {
        "unknown_source",
        "wrong_parent",
        "number_changed",
        "unsupported_term",
        "unsupported_claim",
        "exaggeration",
        "unknown_skill",
    }


@pytest.mark.parametrize("field", ["kind", "message"])
def test_validation_issue_requires_kind_and_message(field: str) -> None:
    data = {
        "source_id": "bullet-1",
        "kind": IssueKind.UNKNOWN_SOURCE,
        "message": "bullet-1 is not in the profile.",
    }
    del data[field]

    with pytest.raises(ValidationError) as error:
        ValidationIssue.model_validate(data)

    assert field in str(error.value)


def test_validation_issue_allows_no_source_id() -> None:
    issue = ValidationIssue(
        source_id=None,
        kind=IssueKind.UNKNOWN_SKILL,
        message="A resume skill is not in the profile.",
    )

    assert issue.source_id is None


def test_validation_report_passed_is_computed_from_issues() -> None:
    passed = ValidationReport(issues=[])
    failed = ValidationReport(
        issues=[
            ValidationIssue(
                source_id="bullet-1",
                kind=IssueKind.NUMBER_CHANGED,
                message="bullet-1 changes a number.",
            )
        ]
    )

    assert passed.passed is True
    assert failed.passed is False
    assert ValidationReport(issues=[], passed=False).passed is True


def test_validation_report_json_round_trip_preserves_computed_passed() -> None:
    report = ValidationReport(issues=[])

    round_trip = ValidationReport.model_validate_json(
        json.dumps(report.model_dump(mode="json"))
    )

    assert round_trip == report
    assert round_trip.passed is True


def test_tailoring_outcome_holds_resume_report_attempts_and_reverted_ids() -> None:
    resume = make_resume()
    report = ValidationReport(issues=[])

    outcome = TailoringOutcome(
        resume=resume,
        report=report,
        attempts=2,
        reverted_ids=["bullet-1"],
    )

    assert outcome.resume is resume
    assert outcome.report.passed is True
    assert outcome.attempts == 2
    assert outcome.reverted_ids == ["bullet-1"]
