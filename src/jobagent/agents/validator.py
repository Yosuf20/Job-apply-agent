"""LLM judging of changed resume text, isolated from job and personal data."""

from collections.abc import Iterator
from enum import Enum
from pathlib import Path

from pydantic import BaseModel

from jobagent.agents.base import Agent
from jobagent.models import (
    IssueKind,
    JobRequirements,
    Profile,
    TailoredBullet,
    TailoredResume,
    ValidationIssue,
    ValidationReport,
)
from jobagent.text_utils import clean
from jobagent.validation.checks import keyword_coverage, run_code_checks

_PROMPT_PATH = Path(__file__).parent / "prompts" / "validator.txt"
_SUMMARY_SOURCE_LIMIT = 4000


class BulletPair(BaseModel):
    source_id: str
    original: str
    rewritten: str


class ValidatorInput(BaseModel):
    pairs: list[BulletPair]


class _VerdictKind(str, Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    EXAGGERATED = "exaggerated"


class _Verdict(BaseModel):
    source_id: str
    verdict: _VerdictKind
    reason: str


class _VerdictList(BaseModel):
    verdicts: list[_Verdict]


def _profile_bullets(profile: Profile) -> dict[str, str]:
    return {
        bullet.id: bullet.text
        for parent in (*profile.experience, *profile.projects)
        for bullet in parent.bullets
    }


def _resume_bullets(resume: TailoredResume) -> Iterator[TailoredBullet]:
    for parent in (*resume.experience, *resume.projects):
        yield from parent.bullets


def build_pairs(resume: TailoredResume, profile: Profile) -> list[BulletPair]:
    original_by_id = _profile_bullets(profile)
    pairs = [
        BulletPair(
            source_id=bullet.source_id,
            original=original_by_id[bullet.source_id],
            rewritten=bullet.text,
        )
        for bullet in _resume_bullets(resume)
        if bullet.source_id in original_by_id
        and clean(original_by_id[bullet.source_id]) != clean(bullet.text)
    ]
    if resume.summary:
        selected_originals = [
            original_by_id[bullet.source_id]
            for bullet in _resume_bullets(resume)
            if bullet.source_id in original_by_id
        ]
        pairs.append(
            BulletPair(
                source_id="summary",
                original=" ".join(selected_originals)[:_SUMMARY_SOURCE_LIMIT],
                rewritten=resume.summary,
            )
        )
    return pairs


def verdicts_to_issues(
    verdicts: _VerdictList, sent_ids: set[str]
) -> list[ValidationIssue]:
    issues: dict[tuple[str, IssueKind], ValidationIssue] = {}
    received_ids: set[str] = set()
    for verdict in verdicts.verdicts:
        if verdict.source_id not in sent_ids:
            continue
        received_ids.add(verdict.source_id)
        if verdict.verdict == _VerdictKind.SUPPORTED:
            continue
        kind = (
            IssueKind.UNSUPPORTED_CLAIM
            if verdict.verdict == _VerdictKind.UNSUPPORTED
            else IssueKind.EXAGGERATION
        )
        issue = ValidationIssue(
            source_id=verdict.source_id,
            kind=kind,
            message=f"{verdict.source_id}: {verdict.reason}",
        )
        issues.setdefault((verdict.source_id, kind), issue)

    for source_id in sorted(sent_ids - received_ids):
        issues.setdefault(
            (source_id, IssueKind.UNSUPPORTED_CLAIM),
            ValidationIssue(
                source_id=source_id,
                kind=IssueKind.UNSUPPORTED_CLAIM,
                message=f"{source_id} was not verified by the judge.",
            ),
        )
    return list(issues.values())


class ValidatorAgent(Agent[ValidatorInput, _VerdictList]):
    name = "ValidatorAgent"
    system_prompt = _PROMPT_PATH.read_text(encoding="utf-8")
    tier = "small"
    input_type = ValidatorInput
    output_type = _VerdictList

    def build_prompt(self, input_data: ValidatorInput) -> str:
        return "\n\n".join(
            f"Pair {index} (id: {pair.source_id})\n"
            f"ORIGINAL: {pair.original}\n"
            f"REWRITTEN: {pair.rewritten}"
            for index, pair in enumerate(input_data.pairs, start=1)
        )


def _deduplicate(
    issues: list[ValidationIssue],
) -> list[ValidationIssue]:
    unique: dict[tuple[str | None, IssueKind, str | None], ValidationIssue] = {}
    for issue in issues:
        detail = issue.message if issue.source_id is None else None
        unique.setdefault((issue.source_id, issue.kind, detail), issue)
    return list(unique.values())


def validate(
    resume: TailoredResume,
    profile: Profile,
    requirements: JobRequirements,
    agent: ValidatorAgent,
) -> ValidationReport:
    code_issues = run_code_checks(resume, profile, requirements)
    coverage = keyword_coverage(resume, requirements)
    if code_issues:
        return ValidationReport(
            issues=_deduplicate(code_issues), keyword_coverage=coverage
        )

    pairs = build_pairs(resume, profile)
    if not pairs:
        return ValidationReport(issues=[], keyword_coverage=coverage)

    verdicts = agent.run(ValidatorInput(pairs=pairs))
    judge_issues = verdicts_to_issues(verdicts, {pair.source_id for pair in pairs})
    return ValidationReport(
        issues=_deduplicate([*code_issues, *judge_issues]),
        keyword_coverage=coverage,
    )
