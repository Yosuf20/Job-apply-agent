"""Manually run Tailor with the Validator retry loop on the example profile."""

from __future__ import annotations

from pathlib import Path

from jobagent.agents.tailor import TailorAgent
from jobagent.agents.validator import ValidatorAgent, validate
from jobagent.config import get_settings
from jobagent.llm.client import LLMTransientError, StructuredOutputError, get_client
from jobagent.models import (
    JobRequirements,
    Profile,
    SelectionLimits,
    TailoredExperience,
    TailoredProject,
    TailoredResume,
    TailoringOutcome,
    TailorInput,
    ValidationReport,
    load_profile,
)
from jobagent.validation.loop import tailor_with_validation

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    profile = load_profile(ROOT / "data/profile.example.yaml")
    requirements = _requirements()
    selection = _selection_limits()
    client = get_client(get_settings())
    tailor = TailorAgent(client, selection)
    validator = ValidatorAgent(client)
    validation_history: list[ValidationReport] = []

    def validate_attempt(
        resume: TailoredResume,
        current_profile: Profile,
        current_requirements: JobRequirements,
    ) -> ValidationReport:
        report = validate(resume, current_profile, current_requirements, validator)
        validation_history.append(report)
        return report

    try:
        outcome = tailor_with_validation(
            tailor.run,
            validate_attempt,
            TailorInput(
                profile=profile,
                requirements=requirements,
                job_id="example-job",
                job_description="Senior backend engineering role.",
            ),
            profile,
            requirements,
        )
    except (LLMTransientError, StructuredOutputError) as error:
        print(f"Validation demo failed: {error}")
        return
    _print_outcome(outcome, validation_history, profile)


def _requirements() -> JobRequirements:
    return JobRequirements(
        must_have_skills=["Python", "FastAPI", "PostgreSQL"],
        nice_to_have_skills=["Docker"],
        seniority="senior",
        role_type="backend engineering",
        keywords=["distributed systems", "API"],
    )


def _selection_limits() -> SelectionLimits:
    return SelectionLimits(
        max_bullets_per_experience=4,
        min_bullets_per_experience=1,
        min_bullets_per_project=1,
        max_bullets_per_project=2,
        max_projects=2,
        max_total_bullets=10,
    )


def _print_outcome(
    outcome: TailoringOutcome,
    validation_history: list[ValidationReport],
    profile: Profile,
) -> None:
    print(f"Attempts: {outcome.attempts}")
    for index, report in enumerate(validation_history, start=1):
        label = f"Attempt {index}" if index <= outcome.attempts else "Final validation"
        print(f"{label}:")
        for issue in report.issues:
            print(f"  {issue.kind.value}: {issue.message}")
        if not report.issues:
            print("  passed")
    print(f"Reverted ids: {outcome.reverted_ids}")
    _print_bullets(outcome.resume.experience, profile)
    _print_bullets(outcome.resume.projects, profile)


def _print_bullets(
    entries: list[TailoredExperience] | list[TailoredProject],
    profile: Profile,
) -> None:
    for entry in entries:
        for bullet in entry.bullets:
            original = _source_text(profile, bullet.source_id)
            print(f"{bullet.source_id}: ORIGINAL: {original}")
            print(f"{bullet.source_id}: FINAL: {bullet.text}")


def _source_text(profile: Profile, source_id: str) -> str:
    for parent in (*profile.experience, *profile.projects):
        for bullet in parent.bullets:
            if bullet.id == source_id:
                return bullet.text
    return "[no original source]"


if __name__ == "__main__":
    main()
