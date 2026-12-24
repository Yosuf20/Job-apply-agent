import json

import pytest

from jobagent.agents.tailor import TailorAgent
from jobagent.llm.client import LLMClient, StructuredOutputError
from jobagent.models import (
    Bullet,
    Experience,
    JobRequirements,
    Profile,
    Project,
    SelectionLimits,
    Skill,
    TailorInput,
    TailoredResume,
)
from tests.conftest import FakeProvider


JOB_TITLE = "Senior Platform Engineer"
JOB_ID = "job-123"
EXPERIENCE_BULLETS = [
    Bullet(id="exp-1", text="Built Python services serving 12,000 users"),
    Bullet(id="exp-2", text="Created reliable APIs using Docker"),
]
PROJECT_BULLETS = [
    Bullet(id="project-1", text="Automated deployment with Python"),
]


def make_profile() -> Profile:
    return Profile(
        name="Private Candidate",
        email="private@example.test",
        phone="555-0100",
        location="Private City",
        links=["https://private.example.test"],
        summary="Private profile summary",
        skills=[
            Skill(name="Git"),
            Skill(name="Rust"),
            Skill(name="Docker"),
            Skill(name="Python"),
        ],
        experience=[
            Experience(
                company="Example Co",
                title="Software Engineer",
                start="2020",
                end="2024",
                bullets=[bullet.model_copy(deep=True) for bullet in EXPERIENCE_BULLETS],
            )
        ],
        projects=[
            Project(
                name="Deployment Tool",
                description="A deployment automation project",
                tech=["Python", "Docker"],
                bullets=[bullet.model_copy(deep=True) for bullet in PROJECT_BULLETS],
            )
        ],
        education=[],
    )


def make_input(profile: Profile | None = None) -> TailorInput:
    return TailorInput(
        profile=profile or make_profile(),
        requirements=JobRequirements(
            must_have_skills=["Python", "Docker"],
            nice_to_have_skills=["Git"],
            seniority="senior",
            role_type="platform engineering",
            keywords=["services"],
        ),
        job_id=JOB_ID,
        job_description=f"{JOB_TITLE}: build Python and Docker services.",
        feedback=[],
    )


def make_limits() -> SelectionLimits:
    return SelectionLimits(
        max_bullets_per_experience=2,
        min_bullets_per_experience=1,
        min_bullets_per_project=1,
        max_bullets_per_project=2,
        max_projects=1,
        max_total_bullets=10,
    )


def output_json(
    rewritten: dict[str, str] | None = None,
    extra_bullets: list[dict[str, str]] | None = None,
) -> str:
    rewritten = rewritten or {}
    bullets = [
        {
            "source_id": bullet.id,
            "text": rewritten.get(bullet.id, bullet.text),
        }
        for bullet in [*EXPERIENCE_BULLETS, *PROJECT_BULLETS]
    ]
    bullets.extend(extra_bullets or [])
    return json.dumps(
        {
            "summary": "Engineer building Python services and deployment tools.",
            "bullets": bullets,
        }
    )


def make_agent(responses: list[str]) -> tuple[TailorAgent, FakeProvider]:
    provider = FakeProvider(responses=responses)
    client = LLMClient(
        provider=provider,
        model_small="test-small",
        model_strong="test-strong",
        sleep_fn=lambda _: None,
    )
    return TailorAgent(client=client, selection=make_limits()), provider


def test_valid_reply_returns_complete_tailored_resume_with_job_id() -> None:
    agent, _ = make_agent([output_json()])

    result = agent.run(make_input())

    assert isinstance(result, TailoredResume)
    assert result.job_id == JOB_ID
    assert result.role_label == "platform engineering"
    assert result.summary == "Engineer building Python services and deployment tools."
    assert result.skills == ["Git", "Docker", "Python", "Rust"]
    assert [bullet.source_id for bullet in result.experience[0].bullets] == [
        "exp-1",
        "exp-2",
    ]
    assert [bullet.source_id for bullet in result.projects[0].bullets] == [
        "project-1"
    ]


def test_agent_requests_strong_tier() -> None:
    agent, provider = make_agent([output_json()])

    agent.run(make_input())

    assert provider.calls[0]["model"] == "test-strong"


def test_prompt_contains_job_title_and_selected_bullet_ids() -> None:
    agent, provider = make_agent([output_json()])

    agent.run(make_input())

    prompt = provider.calls[0]["prompt"]
    assert JOB_TITLE in prompt
    for bullet_id in ("exp-1", "exp-2", "project-1"):
        assert bullet_id in prompt


def test_prompt_excludes_profile_contact_details() -> None:
    agent, provider = make_agent([output_json()])

    agent.run(make_input())

    prompt = provider.calls[0]["prompt"]
    for private_value in (
        "Private Candidate",
        "private@example.test",
        "555-0100",
        "Private City",
        "https://private.example.test",
    ):
        assert private_value not in prompt


def test_reply_with_invented_source_id_does_not_add_a_result_bullet() -> None:
    agent, _ = make_agent(
        [
            output_json(
                extra_bullets=[
                    {"source_id": "invented-id", "text": "Invented accomplishment"}
                ]
            )
        ]
    )

    result = agent.run(make_input())

    result_ids = [
        bullet.source_id
        for experience in result.experience
        for bullet in experience.bullets
    ] + [
        bullet.source_id
        for project in result.projects
        for bullet in project.bullets
    ]
    assert "invented-id" not in result_ids


def test_rewrite_that_changes_a_number_falls_back_to_original_text() -> None:
    original = EXPERIENCE_BULLETS[0].text
    agent, _ = make_agent(
        [output_json(rewritten={"exp-1": "Built Python services serving 15,000 users"})]
    )

    result = agent.run(make_input())

    assert result.experience[0].bullets[0].text == original


def test_bullet_missing_from_reply_keeps_its_original_text() -> None:
    response = json.dumps(
        {
            "summary": "Engineer building Python services.",
            "bullets": [{"source_id": "exp-1", "text": "Built Python services."}],
        }
    )
    agent, _ = make_agent([response])

    result = agent.run(make_input())

    assert result.experience[0].bullets[1].text == EXPERIENCE_BULLETS[1].text
    assert result.projects[0].bullets[0].text == PROJECT_BULLETS[0].text


def test_invalid_json_then_valid_json_succeeds_after_one_retry() -> None:
    agent, provider = make_agent(["not json", output_json()])

    result = agent.run(make_input())

    assert isinstance(result, TailoredResume)
    assert len(provider.calls) == 2
    assert "Your previous response failed validation" in provider.calls[1]["prompt"]


def test_invalid_json_twice_raises_structured_output_error() -> None:
    agent, provider = make_agent(["not json", "still not json"])

    with pytest.raises(StructuredOutputError):
        agent.run(make_input())

    assert len(provider.calls) == 2


def test_run_does_not_modify_input_profile() -> None:
    profile = make_profile()
    before = profile.model_dump()
    agent, _ = make_agent([output_json()])

    agent.run(make_input(profile))

    assert profile.model_dump() == before


def test_logs_do_not_contain_bullet_text(caplog: pytest.LogCaptureFixture) -> None:
    agent, _ = make_agent([output_json()])
    bullet_texts = [bullet.text for bullet in [*EXPERIENCE_BULLETS, *PROJECT_BULLETS]]

    with caplog.at_level("INFO"):
        agent.run(make_input())

    for text in bullet_texts:
        assert text not in caplog.text
