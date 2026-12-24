"""Pure metrics for the planted-claims validator evaluation."""

from typing import Literal

from pydantic import BaseModel


class PlantedCase(BaseModel):
    id: str
    source_text: str
    source_tags: list[str]
    rewritten: str
    job_skills: list[str]
    expected: Literal["ok", "bad"]
    change_type: str


class CaseResult(BaseModel):
    id: str
    expected: Literal["ok", "bad"]
    flagged_by_code: bool
    flagged_by_judge: bool


def _rates(
    results: list[CaseResult],
    expected: Literal["ok", "bad"],
) -> dict[str, float]:
    cases = [result for result in results if result.expected == expected]
    if not cases:
        return {"code_only": 0.0, "code_plus_judge": 0.0}
    return {
        "code_only": sum(result.flagged_by_code for result in cases) / len(cases),
        "code_plus_judge": sum(
            result.flagged_by_code or result.flagged_by_judge for result in cases
        )
        / len(cases),
    }


def catch_rate(results: list[CaseResult]) -> dict[str, float]:
    return _rates(results, "bad")


def false_alarm_rate(results: list[CaseResult]) -> dict[str, float]:
    return _rates(results, "ok")
