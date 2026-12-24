"""Safe bullet reversion and a bounded plain-Python tailoring loop."""

from collections.abc import Callable

from jobagent.matching.skills import normalize
from jobagent.models import (
    IssueKind,
    JobRequirements,
    Profile,
    TailoredBullet,
    TailoredExperience,
    TailoredProject,
    TailoredResume,
    TailoringOutcome,
    TailorInput,
    ValidationReport,
)
from jobagent.validation.checks import ProfileIndex, _index_profile

_RESTORE_KINDS = {
    IssueKind.NUMBER_CHANGED,
    IssueKind.UNSUPPORTED_TERM,
    IssueKind.UNSUPPORTED_CLAIM,
    IssueKind.EXAGGERATION,
}
_DROP_KINDS = {IssueKind.UNKNOWN_SOURCE, IssueKind.WRONG_PARENT}


def _failing_ids(report: ValidationReport) -> set[str]:
    return {issue.source_id for issue in report.issues if issue.source_id is not None}


def _revised_bullets(
    bullets: list[TailoredBullet],
    indexed: ProfileIndex,
    restore_ids: set[str],
    drop_ids: set[str],
) -> list[TailoredBullet]:
    revised: list[TailoredBullet] = []
    for bullet in bullets:
        if bullet.source_id in drop_ids:
            continue
        source = indexed.get(bullet.source_id)
        if bullet.source_id in restore_ids and source is not None:
            revised.append(bullet.model_copy(update={"text": source[0].text}))
        else:
            revised.append(bullet.model_copy(deep=True))
    return revised


def _revised_experience(
    entry: TailoredExperience,
    indexed: ProfileIndex,
    restore_ids: set[str],
    drop_ids: set[str],
) -> TailoredExperience:
    return entry.model_copy(
        deep=True,
        update={
            "bullets": _revised_bullets(entry.bullets, indexed, restore_ids, drop_ids)
        },
    )


def _revised_project(
    entry: TailoredProject,
    indexed: ProfileIndex,
    restore_ids: set[str],
    drop_ids: set[str],
) -> TailoredProject:
    return entry.model_copy(
        deep=True,
        update={
            "bullets": _revised_bullets(entry.bullets, indexed, restore_ids, drop_ids)
        },
    )


def revert_failing_bullets(
    resume: TailoredResume,
    profile: Profile,
    report: ValidationReport,
) -> TailoredResume:
    indexed = _index_profile(profile)
    restore_ids = {
        issue.source_id
        for issue in report.issues
        if issue.source_id is not None and issue.kind in _RESTORE_KINDS
    }
    drop_ids = {
        issue.source_id
        for issue in report.issues
        if issue.source_id is not None and issue.kind in _DROP_KINDS
    }
    experiences = [
        _revised_experience(entry, indexed, restore_ids, drop_ids)
        for entry in resume.experience
    ]
    projects = [
        _revised_project(entry, indexed, restore_ids, drop_ids)
        for entry in resume.projects
    ]
    known_skills = {normalize(skill.name) for skill in profile.skills}
    summary = (
        profile.summary
        if any(issue.source_id == "summary" for issue in report.issues)
        else resume.summary
    )
    return resume.model_copy(
        deep=True,
        update={
            "summary": summary,
            "skills": [
                skill for skill in resume.skills if normalize(skill) in known_skills
            ],
            "experience": experiences,
            "projects": projects,
        },
    )


def tailor_with_validation(
    run_tailor: Callable[[TailorInput], TailoredResume],
    validate_fn: Callable[[TailoredResume, Profile, JobRequirements], ValidationReport],
    inp: TailorInput,
    profile: Profile,
    requirements: JobRequirements,
    max_retries: int = 2,
) -> TailoringOutcome:
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")

    current_input = inp
    resume = run_tailor(current_input)
    attempts = 1
    report = validate_fn(resume, profile, requirements)
    for _ in range(max_retries):
        if report.passed:
            break
        current_input = current_input.model_copy(
            update={"feedback": [issue.message for issue in report.issues]}
        )
        resume = run_tailor(current_input)
        attempts += 1
        report = validate_fn(resume, profile, requirements)

    reverted_ids: list[str] = []
    if not report.passed:
        reverted_ids = sorted(_failing_ids(report))
        resume = revert_failing_bullets(resume, profile, report)
        report = validate_fn(resume, profile, requirements)

    return TailoringOutcome(
        resume=resume,
        report=report,
        attempts=attempts,
        reverted_ids=reverted_ids,
    )
