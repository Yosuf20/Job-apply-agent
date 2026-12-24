import json

from jobagent.agents.validator import (
    BulletPair,
    ValidatorAgent,
    ValidatorInput,
    build_pairs,
    validate,
    verdicts_to_issues,
)
from jobagent.llm.client import LLMClient
from jobagent.models import (
    Bullet,
    Experience,
    JobRequirements,
    Profile,
    Skill,
    TailoredBullet,
    TailoredExperience,
    TailoredResume,
)
from tests.conftest import FakeProvider


def make_profile() -> Profile:
    return Profile(
        name="Judge Private Name",
        email="judge-private@example.test",
        phone="555-0199",
        location="Private Location",
        links=["https://private.example.test"],
        summary="Profile summary should not be sent",
        skills=[Skill(name="Python")],
        experience=[
            Experience(
                company="Example Co",
                title="Engineer",
                start="2020",
                end=None,
                bullets=[
                    Bullet(id="exp-1", text="Built Python services"),
                    Bullet(id="exp-2", text="Improved API reliability"),
                ],
            )
        ],
        projects=[],
        education=[],
    )


def make_resume(
    first_text: str = "Built Python services",
    second_text: str = "Improved API reliability",
    summary: str = "",
    bullets: list[TailoredBullet] | None = None,
) -> TailoredResume:
    return TailoredResume(
        job_id="job-1",
        role_label="engineer",
        summary=summary,
        skills=["Python"],
        experience=[
            TailoredExperience(
                company="Example Co",
                title="Engineer",
                start="2020",
                end=None,
                bullets=bullets
                or [
                    TailoredBullet(source_id="exp-1", text=first_text),
                    TailoredBullet(source_id="exp-2", text=second_text),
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


def make_agent(
    responses: list[str] | None = None,
) -> tuple[ValidatorAgent, FakeProvider]:
    provider = FakeProvider(responses=responses)
    client = LLMClient(
        provider=provider,
        model_small="test-small",
        model_strong="test-strong",
        sleep_fn=lambda _: None,
    )
    return ValidatorAgent(client=client), provider


def verdict_json(
    source_id: str = "exp-1",
    verdict: str = "supported",
    reason: str = "The rewrite preserves the original facts.",
) -> str:
    return json.dumps(
        {"verdicts": [{"source_id": source_id, "verdict": verdict, "reason": reason}]}
    )


def test_build_pairs_omits_unchanged_bullets_and_adds_summary_pair() -> None:
    profile = make_profile()
    resume = make_resume(
        first_text="Built Python services reliably",
        summary="An engineer who built Python services.",
    )

    pairs = build_pairs(resume, profile)

    assert pairs == [
        BulletPair(
            source_id="exp-1",
            original="Built Python services",
            rewritten="Built Python services reliably",
        ),
        BulletPair(
            source_id="summary",
            original="Built Python services Improved API reliability",
            rewritten="An engineer who built Python services.",
        ),
    ]


def test_build_pairs_ignores_spacing_only_bullet_changes() -> None:
    profile = make_profile()
    resume = make_resume(first_text="  Built   Python services  ", summary="")

    pairs = build_pairs(resume, profile)

    assert pairs == []


def test_build_pairs_adds_summary_pair_only_when_summary_is_nonempty() -> None:
    pairs = build_pairs(make_resume(summary=""), make_profile())

    assert pairs == []


def test_supported_verdict_creates_no_issue() -> None:
    agent, _ = make_agent()
    verdicts = agent.output_type.model_validate_json(verdict_json())

    assert verdicts_to_issues(verdicts, {"exp-1"}) == []


def test_unsupported_and_exaggerated_verdicts_map_to_issue_kinds() -> None:
    agent, _ = make_agent()
    verdicts = agent.output_type.model_validate(
        {
            "verdicts": [
                {
                    "source_id": "exp-1",
                    "verdict": "unsupported",
                    "reason": "The tool is not in the original.",
                },
                {
                    "source_id": "exp-2",
                    "verdict": "exaggerated",
                    "reason": "The rewrite overstates the role.",
                },
            ]
        }
    )

    issues = verdicts_to_issues(verdicts, {"exp-1", "exp-2"})

    assert [(issue.source_id, issue.kind.value) for issue in issues] == [
        ("exp-1", "unsupported_claim"),
        ("exp-2", "exaggeration"),
    ]
    assert all(issue.source_id in issue.message for issue in issues)


def test_verdict_for_an_unsent_id_is_ignored() -> None:
    agent, _ = make_agent()
    verdicts = agent.output_type.model_validate(
        {
            "verdicts": [
                {
                    "source_id": "exp-1",
                    "verdict": "supported",
                    "reason": "The rewrite preserves the original facts.",
                },
                {
                    "source_id": "not-sent",
                    "verdict": "unsupported",
                    "reason": "This id was not sent.",
                },
            ]
        }
    )

    assert verdicts_to_issues(verdicts, {"exp-1"}) == []


def test_sent_id_without_a_verdict_is_flagged_as_not_verified() -> None:
    agent, _ = make_agent()
    verdicts = agent.output_type.model_validate({"verdicts": []})

    issues = verdicts_to_issues(verdicts, {"exp-1"})

    assert len(issues) == 1
    assert issues[0].source_id == "exp-1"
    assert issues[0].kind.value == "unsupported_claim"
    assert "not verified" in issues[0].message.lower()


def test_judge_prompt_contains_only_pairs_not_personal_data_or_job_description() -> (
    None
):
    agent, provider = make_agent([verdict_json()])
    pair = BulletPair(
        source_id="exp-1",
        original="Built Python services",
        rewritten="Built Python services reliably",
    )
    agent.run(ValidatorInput(pairs=[pair]))

    prompt = provider.calls[0]["prompt"]
    assert "Built Python services" in prompt
    assert "Judge Private Name" not in prompt
    assert "judge-private@example.test" not in prompt
    assert "555-0199" not in prompt
    assert "Private Location" not in prompt
    assert "https://private.example.test" not in prompt
    assert "SECRET_JOB_DESCRIPTION" not in prompt


def test_invalid_judge_json_triggers_one_repair_retry() -> None:
    agent, provider = make_agent(["not json", verdict_json()])

    result = agent.run(
        ValidatorInput(
            pairs=[
                BulletPair(
                    source_id="exp-1",
                    original="Built Python services",
                    rewritten="Built Python services reliably",
                )
            ]
        )
    )

    assert result.verdicts[0].source_id == "exp-1"
    assert len(provider.calls) == 2


def test_clean_resume_passes_and_reports_keyword_coverage() -> None:
    agent, provider = make_agent()

    report = validate(make_resume(), make_profile(), make_requirements(), agent)

    assert report.passed is True
    assert report.keyword_coverage == 1.0
    assert provider.calls == []


def test_code_check_failure_is_reported_without_calling_judge() -> None:
    agent, provider = make_agent()
    resume = make_resume(first_text="Built Python services for 99 customers")

    report = validate(resume, make_profile(), make_requirements(), agent)

    assert any(issue.kind.value == "number_changed" for issue in report.issues)
    assert provider.calls == []


def test_no_changed_pairs_skips_judge() -> None:
    agent, provider = make_agent()
    resume = make_resume(summary="")

    report = validate(resume, make_profile(), make_requirements(), agent)

    assert report.passed is True
    assert provider.calls == []


def test_judge_issue_is_added_to_validation_report() -> None:
    agent, provider = make_agent(
        [
            verdict_json(
                verdict="unsupported",
                reason="The rewrite adds a claim.",
            )
        ]
    )
    resume = make_resume(first_text="Built Python services reliably", summary="")

    report = validate(resume, make_profile(), make_requirements(), agent)

    assert [(issue.source_id, issue.kind.value) for issue in report.issues] == [
        ("exp-1", "unsupported_claim")
    ]
    assert len(provider.calls) == 1


def test_validate_deduplicates_same_bullet_and_issue_kind() -> None:
    agent, provider = make_agent()
    resume = make_resume(
        bullets=[
            TailoredBullet(
                source_id="exp-1",
                text="Built Kubernetes services",
            ),
            TailoredBullet(
                source_id="exp-1",
                text="Built Kubernetes services",
            ),
        ],
        summary="",
    )
    profile = make_profile()
    profile.experience[0].bullets[0].text = "Built Python services"

    report = validate(
        resume,
        profile,
        JobRequirements(
            must_have_skills=[],
            nice_to_have_skills=[],
            seniority="mid",
            role_type="engineering",
            keywords=["Kubernetes"],
        ),
        agent,
    )

    matching = [
        issue
        for issue in report.issues
        if issue.source_id == "exp-1" and issue.kind.value == "unsupported_term"
    ]
    assert len(matching) == 1
    assert provider.calls == []
