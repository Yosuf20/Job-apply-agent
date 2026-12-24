from jobagent.models import (
    Bullet,
    Experience,
    IssueKind,
    JobRequirements,
    Profile,
    Skill,
    TailoredBullet,
    TailoredExperience,
    TailoredResume,
    TailorInput,
    ValidationIssue,
    ValidationReport,
)
from jobagent.validation.loop import revert_failing_bullets, tailor_with_validation


def make_profile() -> Profile:
    return Profile(
        name="Fake Candidate",
        email="fake@example.test",
        phone="555-0102",
        location="Example",
        links=[],
        summary="Original profile summary.",
        skills=[Skill(name="Python")],
        experience=[
            Experience(
                company="Example Co",
                title="Engineer",
                start="2020",
                end=None,
                bullets=[
                    Bullet(id="b1", text="  Original_* 12  "),
                    Bullet(id="b2", text="Unchanged original"),
                ],
            )
        ],
        projects=[],
        education=[],
    )


def make_resume(
    first_text: str = "  Rewritten 12  ",
    second_text: str = "Still tailored",
    summary: str = "Tailored summary",
    skills: list[str] | None = None,
) -> TailoredResume:
    return TailoredResume(
        job_id="job-1",
        role_label="engineer",
        summary=summary,
        skills=skills or ["Python", "Kubernetes"],
        experience=[
            TailoredExperience(
                company="Example Co",
                title="Engineer",
                start="2020",
                end=None,
                bullets=[
                    TailoredBullet(source_id="b1", text=first_text),
                    TailoredBullet(source_id="b2", text=second_text),
                ],
            )
        ],
        projects=[],
    )


def make_requirements() -> JobRequirements:
    return JobRequirements(
        must_have_skills=["Python"],
        nice_to_have_skills=[],
        seniority="mid",
        role_type="engineering",
        keywords=[],
    )


def issue(source_id: str | None, kind: IssueKind) -> ValidationIssue:
    return ValidationIssue(
        source_id=source_id,
        kind=kind,
        message=f"{source_id or 'summary'} needs a correction.",
    )


def report(*issues: ValidationIssue) -> ValidationReport:
    return ValidationReport(issues=list(issues))


def test_revert_restores_claims_drops_unknown_or_misplaced_and_resets_summary() -> None:
    profile = make_profile()
    resume = make_resume(summary="Unsupported summary").model_copy(
        update={
            "experience": [
                TailoredExperience(
                    company="Wrong Company",
                    title="Engineer",
                    start="2020",
                    end=None,
                    bullets=[
                        TailoredBullet(source_id="b1", text="Bad claim"),
                        TailoredBullet(source_id="b2", text="Wrong parent"),
                        TailoredBullet(source_id="unknown", text="Unknown claim"),
                    ],
                )
            ]
        }
    )
    validation = report(
        issue("b1", IssueKind.UNSUPPORTED_TERM),
        issue("b2", IssueKind.WRONG_PARENT),
        issue("unknown", IssueKind.UNKNOWN_SOURCE),
        issue("summary", IssueKind.UNSUPPORTED_CLAIM),
    )

    result = revert_failing_bullets(resume, profile, validation)

    assert result.summary == profile.summary
    assert [
        (bullet.source_id, bullet.text) for bullet in result.experience[0].bullets
    ] == [("b1", "  Original_* 12  ")]


def test_revert_restores_each_claim_issue_kind_and_leaves_untouched_bullet() -> None:
    profile = make_profile()
    resume = make_resume()
    validation = report(
        issue("b1", IssueKind.NUMBER_CHANGED),
        issue("b2", IssueKind.EXAGGERATION),
    )

    result = revert_failing_bullets(resume, profile, validation)

    assert result.experience[0].bullets[0].text == "  Original_* 12  "
    assert result.experience[0].bullets[1].text == "Unchanged original"


def test_revert_restores_unsupported_claim_for_its_source_bullet() -> None:
    result = revert_failing_bullets(
        make_resume(),
        make_profile(),
        report(issue("b1", IssueKind.UNSUPPORTED_CLAIM)),
    )

    assert result.experience[0].bullets[0].text == "  Original_* 12  "


def test_revert_filters_unknown_skills_and_does_not_modify_input() -> None:
    profile = make_profile()
    resume = make_resume()
    before = resume.model_dump()

    result = revert_failing_bullets(
        resume,
        profile,
        report(issue(None, IssueKind.UNKNOWN_SKILL)),
    )

    assert result is not resume
    assert result.skills == ["Python"]
    assert resume.model_dump() == before


def test_passing_first_attempt_calls_tailor_once() -> None:
    resume = make_resume(
        first_text="  Original_* 12  ", second_text="Unchanged original"
    )

    class FakeTailor:
        def __init__(self) -> None:
            self.inputs: list[TailorInput] = []

        def run(self, inp: TailorInput) -> TailoredResume:
            self.inputs.append(inp)
            return resume

    tailor = FakeTailor()
    outcome = tailor_with_validation(
        tailor.run,
        lambda *_: report(),
        TailorInput(
            profile=make_profile(),
            requirements=make_requirements(),
            job_id="job-1",
            job_description="Engineer",
        ),
        make_profile(),
        make_requirements(),
    )

    assert len(tailor.inputs) == 1
    assert outcome.attempts == 1
    assert outcome.report.passed is True


def test_failure_then_pass_retries_with_issue_messages() -> None:
    profile = make_profile()
    bad_resume = make_resume()
    good_resume = make_resume(
        first_text="  Original_* 12  ",
        second_text="Unchanged original",
    )

    class FakeTailor:
        def __init__(self) -> None:
            self.inputs: list[TailorInput] = []

        def run(self, inp: TailorInput) -> TailoredResume:
            self.inputs.append(inp)
            return [bad_resume, good_resume][len(self.inputs) - 1]

    tailor = FakeTailor()

    def validate_fn(resume: TailoredResume, *_: object) -> ValidationReport:
        if resume.experience[0].bullets[0].text == "  Original_* 12  ":
            return report()
        return report(issue("b1", IssueKind.UNSUPPORTED_CLAIM))

    outcome = tailor_with_validation(
        tailor.run,
        validate_fn,
        TailorInput(
            profile=profile,
            requirements=make_requirements(),
            job_id="job-1",
            job_description="Engineer",
        ),
        profile,
        make_requirements(),
    )

    assert len(tailor.inputs) == 2
    assert tailor.inputs[1].feedback == ["b1 needs a correction."]
    assert outcome.resume is good_resume
    assert outcome.attempts == 2
    assert outcome.reverted_ids == []
    assert outcome.report.passed is True


def test_loop_respects_retry_limit_and_reverts_after_last_failure() -> None:
    profile = make_profile()
    bad_resume = make_resume()

    class FakeTailor:
        calls = 0

        def run(self, _: TailorInput) -> TailoredResume:
            self.calls += 1
            return bad_resume

    tailor = FakeTailor()

    def validate_fn(resume: TailoredResume, *_: object) -> ValidationReport:
        if resume.experience[0].bullets[0].text == "  Original_* 12  ":
            return report()
        return report(issue("b1", IssueKind.UNSUPPORTED_CLAIM))

    outcome = tailor_with_validation(
        tailor.run,
        validate_fn,
        TailorInput(
            profile=profile,
            requirements=make_requirements(),
            job_id="job-1",
            job_description="Engineer",
        ),
        profile,
        make_requirements(),
        max_retries=2,
    )

    assert tailor.calls == 3
    assert outcome.attempts == 3
    assert outcome.reverted_ids == ["b1"]
    assert outcome.resume.experience[0].bullets[0].text == "  Original_* 12  "
    assert outcome.report.passed is True


def test_zero_retries_means_one_attempt_then_reversion() -> None:
    profile = make_profile()
    calls = 0

    def run_tailor(_: TailorInput) -> TailoredResume:
        nonlocal calls
        calls += 1
        return make_resume()

    def validate_fn(resume: TailoredResume, *_: object) -> ValidationReport:
        if resume.experience[0].bullets[0].text == "  Original_* 12  ":
            return report()
        return report(issue("b1", IssueKind.NUMBER_CHANGED))

    outcome = tailor_with_validation(
        run_tailor,
        validate_fn,
        TailorInput(
            profile=profile,
            requirements=make_requirements(),
            job_id="job-1",
            job_description="Engineer",
        ),
        profile,
        make_requirements(),
        max_retries=0,
    )

    assert calls == 1
    assert outcome.attempts == 1
    assert outcome.reverted_ids == ["b1"]
    assert outcome.report.passed is True
