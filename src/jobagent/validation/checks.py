"""Deterministic checks that keep tailored content grounded in the profile."""

from collections.abc import Iterator

from jobagent.matching.skills import contains_phrase, normalize
from jobagent.models import (
    Bullet,
    IssueKind,
    JobRequirements,
    Profile,
    TailoredBullet,
    TailoredResume,
    ValidationIssue,
)
from jobagent.text_utils import numbers

ProfileIndex = dict[str, tuple[Bullet, str, str]]


def _index_profile(profile: Profile) -> ProfileIndex:
    """Index source bullets by id, retaining their source parent."""
    indexed: ProfileIndex = {}
    for experience in profile.experience:
        for bullet in experience.bullets:
            indexed[bullet.id] = (bullet, "experience", experience.company)
    for project in profile.projects:
        for bullet in project.bullets:
            indexed[bullet.id] = (bullet, "project", project.name)
    return indexed


def _resume_bullets(
    resume: TailoredResume,
) -> Iterator[tuple[TailoredBullet, str, str]]:
    for experience in resume.experience:
        for bullet in experience.bullets:
            yield bullet, "experience", experience.company
    for project in resume.projects:
        for bullet in project.bullets:
            yield bullet, "project", project.name


def _check_source_ids(
    resume: TailoredResume, indexed: ProfileIndex
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for bullet, parent_kind, parent_name in _resume_bullets(resume):
        source = indexed.get(bullet.source_id)
        if source is None:
            issues.append(
                ValidationIssue(
                    source_id=bullet.source_id,
                    kind=IssueKind.UNKNOWN_SOURCE,
                    message=f"{bullet.source_id} is not present in the profile.",
                )
            )
        elif (parent_kind, parent_name) != source[1:]:
            issues.append(
                ValidationIssue(
                    source_id=bullet.source_id,
                    kind=IssueKind.WRONG_PARENT,
                    message=f"{bullet.source_id} is under the wrong {parent_kind} parent.",
                )
            )
    return issues


def check_source_ids(resume: TailoredResume, profile: Profile) -> list[ValidationIssue]:
    return _check_source_ids(resume, _index_profile(profile))


def _check_numbers(
    resume: TailoredResume, indexed: ProfileIndex
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for bullet, _, _ in _resume_bullets(resume):
        source = indexed.get(bullet.source_id)
        if source is not None and sorted(numbers(bullet.text)) != sorted(
            numbers(source[0].text)
        ):
            issues.append(
                ValidationIssue(
                    source_id=bullet.source_id,
                    kind=IssueKind.NUMBER_CHANGED,
                    message=f"{bullet.source_id} changes the original numbers.",
                )
            )
    return issues


def check_numbers(resume: TailoredResume, profile: Profile) -> list[ValidationIssue]:
    return _check_numbers(resume, _index_profile(profile))


def _check_unsupported_terms(
    resume: TailoredResume,
    indexed: ProfileIndex,
    requirements: JobRequirements,
) -> list[ValidationIssue]:
    terms = [
        term
        for term in (
            *requirements.must_have_skills,
            *requirements.nice_to_have_skills,
            *requirements.keywords,
        )
        if normalize(term)
    ]
    issues: list[ValidationIssue] = []
    for bullet, _, _ in _resume_bullets(resume):
        source = indexed.get(bullet.source_id)
        if source is None:
            continue
        original = [source[0].text, *source[0].tags]
        unsupported = [
            term
            for term in terms
            if contains_phrase(bullet.text, term)
            and not any(contains_phrase(text, term) for text in original)
        ]
        if unsupported:
            names = ", ".join(dict.fromkeys(unsupported))
            issues.append(
                ValidationIssue(
                    source_id=bullet.source_id,
                    kind=IssueKind.UNSUPPORTED_TERM,
                    message=f"{bullet.source_id} adds unsupported job terms: {names}.",
                )
            )
    return issues


def check_unsupported_terms(
    resume: TailoredResume,
    profile: Profile,
    requirements: JobRequirements,
) -> list[ValidationIssue]:
    return _check_unsupported_terms(resume, _index_profile(profile), requirements)


def _check_skills(resume: TailoredResume, profile: Profile) -> list[ValidationIssue]:
    allowed = {normalize(skill.name) for skill in profile.skills}
    return [
        ValidationIssue(
            source_id=None,
            kind=IssueKind.UNKNOWN_SKILL,
            message=f"Resume skill {skill!r} is not present in the profile skills.",
        )
        for skill in resume.skills
        if normalize(skill) not in allowed
    ]


def check_skills(resume: TailoredResume, profile: Profile) -> list[ValidationIssue]:
    return _check_skills(resume, profile)


def keyword_coverage(resume: TailoredResume, requirements: JobRequirements) -> float:
    required = list(
        dict.fromkeys(
            normalize(skill)
            for skill in requirements.must_have_skills
            if normalize(skill)
        )
    )
    if not required:
        return 1.0

    content = [
        resume.summary,
        *resume.skills,
        *(bullet.text for bullet, _, _ in _resume_bullets(resume)),
    ]
    matched = sum(
        any(contains_phrase(text, skill) for text in content) for skill in required
    )
    return matched / len(required)


def run_code_checks(
    resume: TailoredResume,
    profile: Profile,
    requirements: JobRequirements,
) -> list[ValidationIssue]:
    indexed = _index_profile(profile)
    checks = (
        _check_source_ids(resume, indexed),
        _check_numbers(resume, indexed),
        _check_unsupported_terms(resume, indexed, requirements),
        _check_skills(resume, profile),
    )
    unique: dict[tuple[str | None, IssueKind, str | None], ValidationIssue] = {}
    for issues in checks:
        for issue in issues:
            detail = issue.message if issue.source_id is None else None
            unique.setdefault((issue.source_id, issue.kind, detail), issue)
    return list(unique.values())
