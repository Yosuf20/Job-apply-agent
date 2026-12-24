import pytest

from jobagent.models import (
    Bullet,
    Experience,
    JobRequirements,
    Profile,
    Project,
    Skill,
    TailoredBullet,
    TailoredExperience,
    TailoredProject,
    TailoredResume,
)
from jobagent.validation.checks import (
    _index_profile,
    check_numbers,
    check_skills,
    check_source_ids,
    check_unsupported_terms,
    keyword_coverage,
    run_code_checks,
)


def make_profile() -> Profile:
    return Profile(
        name="Fake Person",
        email="fake@example.test",
        phone="555-0101",
        location="Example City",
        links=["https://example.test"],
        summary="Original profile summary",
        skills=[Skill(name="Python"), Skill(name="Docker")],
        experience=[
            Experience(
                company="Acme",
                title="Engineer",
                start="2020",
                end="2022",
                bullets=[
                    Bullet(
                        id="exp-1",
                        text="Built Python services for 12 customers",
                        tags=["API"],
                    )
                ],
            ),
            Experience(
                company="Beta",
                title="Developer",
                start="2018",
                end="2020",
                bullets=[Bullet(id="exp-2", text="Migrated a database in 2020")],
            ),
        ],
        projects=[
            Project(
                name="Toolbox",
                description="Deployment helpers",
                tech=["Python"],
                bullets=[
                    Bullet(
                        id="project-1",
                        text="Automated releases",
                        tags=["CI/CD"],
                    )
                ],
            )
        ],
        education=[],
    )


def make_requirements(
    must: list[str] | None = None,
    nice: list[str] | None = None,
    keywords: list[str] | None = None,
) -> JobRequirements:
    return JobRequirements(
        must_have_skills=must or [],
        nice_to_have_skills=nice or [],
        seniority="mid",
        role_type="engineering",
        keywords=keywords or [],
    )


def make_resume(
    exp_text: str = "Built Python services for 12 customers",
    project_text: str = "Automated releases",
    skills: list[str] | None = None,
    summary: str = "",
) -> TailoredResume:
    return TailoredResume(
        job_id="job-1",
        role_label="engineering",
        summary=summary,
        skills=["Python"] if skills is None else skills,
        experience=[
            TailoredExperience(
                company="Acme",
                title="Engineer",
                start="2020",
                end="2022",
                bullets=[TailoredBullet(source_id="exp-1", text=exp_text)],
            )
        ],
        projects=[
            TailoredProject(
                name="Toolbox",
                tech=["Python"],
                bullets=[TailoredBullet(source_id="project-1", text=project_text)],
            )
        ],
    )


def test_index_profile_maps_bullet_ids_to_original_and_parent() -> None:
    indexed = _index_profile(make_profile())

    assert indexed["exp-1"][0].text == "Built Python services for 12 customers"
    assert indexed["exp-1"][1:] == ("experience", "Acme")
    assert indexed["project-1"][0].text == "Automated releases"
    assert indexed["project-1"][1:] == ("project", "Toolbox")
    assert "unknown" not in indexed


def test_correct_source_ids_and_parents_have_no_issues() -> None:
    issues = check_source_ids(make_resume(), make_profile())

    assert issues == []


def test_unknown_source_id_is_flagged() -> None:
    resume = make_resume().model_copy(
        update={
            "experience": [
                TailoredExperience(
                    company="Acme",
                    title="Engineer",
                    start="2020",
                    end="2022",
                    bullets=[TailoredBullet(source_id="unknown", text="Claim")],
                )
            ]
        }
    )

    issues = check_source_ids(resume, make_profile())

    assert [(issue.source_id, issue.kind.value) for issue in issues] == [
        ("unknown", "unknown_source")
    ]


@pytest.mark.parametrize(
    ("parent_kind", "expected_parent"),
    [("experience", "wrong_parent"), ("project", "wrong_parent")],
)
def test_bullet_under_another_parent_is_flagged(
    parent_kind: str, expected_parent: str
) -> None:
    resume = make_resume()
    if parent_kind == "experience":
        resume = resume.model_copy(
            update={
                "experience": [
                    TailoredExperience(
                        company="Other Co",
                        title="Engineer",
                        start="2020",
                        end="2022",
                        bullets=[TailoredBullet(source_id="exp-1", text="Claim")],
                    )
                ]
            }
        )
    else:
        resume = resume.model_copy(
            update={
                "projects": [
                    TailoredProject(
                        name="Other Project",
                        tech=[],
                        bullets=[TailoredBullet(source_id="project-1", text="Claim")],
                    )
                ]
            }
        )

    issues = check_source_ids(resume, make_profile())

    assert len(issues) == 1
    assert issues[0].kind.value == expected_parent


def test_several_source_problems_produce_one_issue_each() -> None:
    resume = make_resume().model_copy(
        update={
            "experience": [
                TailoredExperience(
                    company="Other Co",
                    title="Engineer",
                    start="2020",
                    end="2022",
                    bullets=[
                        TailoredBullet(source_id="exp-1", text="Moved"),
                        TailoredBullet(source_id="unknown", text="Invented"),
                    ],
                )
            ]
        }
    )

    issues = check_source_ids(resume, make_profile())

    assert [(issue.source_id, issue.kind.value) for issue in issues] == [
        ("exp-1", "wrong_parent"),
        ("unknown", "unknown_source"),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Built Python services for 13 customers",
        "Built Python services for 12 customers and 3 teams",
        "Built Python services for customers",
    ],
)
def test_added_changed_or_removed_numbers_are_flagged(text: str) -> None:
    issues = check_numbers(make_resume(exp_text=text), make_profile())

    assert [(issue.source_id, issue.kind.value) for issue in issues] == [
        ("exp-1", "number_changed")
    ]


def test_identical_numbers_in_a_different_order_pass() -> None:
    profile = make_profile()
    profile.experience[0].bullets[0].text = "Served 12 customers with 3 services"
    resume = make_resume(exp_text="Served 3 services for 12 customers")

    assert check_numbers(resume, profile) == []


def test_bullet_with_no_numbers_passes_number_check() -> None:
    profile = make_profile()
    profile.experience[0].bullets[0].text = "Built reliable services"
    resume = make_resume(exp_text="Built reliable services")

    assert check_numbers(resume, profile) == []


def test_job_skill_added_only_in_rewrite_is_an_unsupported_term() -> None:
    resume = make_resume(exp_text="Built Python services using Kubernetes")

    issues = check_unsupported_terms(
        resume, make_profile(), make_requirements(must=["Kubernetes"])
    )

    assert [(issue.source_id, issue.kind.value) for issue in issues] == [
        ("exp-1", "unsupported_term")
    ]


@pytest.mark.parametrize(
    ("original_text", "original_tags", "term"),
    [
        ("Built Python services", [], "Python"),
        ("Built services", ["Kubernetes"], "Kubernetes"),
    ],
)
def test_term_in_original_text_or_tags_is_supported(
    original_text: str, original_tags: list[str], term: str
) -> None:
    profile = make_profile()
    profile.experience[0].bullets[0].text = original_text
    profile.experience[0].bullets[0].tags = original_tags

    issues = check_unsupported_terms(
        make_resume(exp_text=f"{original_text} {term}"),
        profile,
        make_requirements(must=[term]),
    )

    assert issues == []


def test_unsupported_term_check_uses_whole_words() -> None:
    profile = make_profile()
    profile.experience[0].bullets[0].text = "Built a JavaScript application"
    resume = make_resume(exp_text="Built a JavaScript application")

    assert (
        check_unsupported_terms(resume, profile, make_requirements(must=["Java"])) == []
    )
    profile.experience[0].bullets[0].text = "Built a Java application"
    resume = make_resume(exp_text="Built a Java application with JavaScript")
    issues = check_unsupported_terms(
        resume, profile, make_requirements(must=["JavaScript"])
    )
    assert [issue.kind.value for issue in issues] == ["unsupported_term"]


def test_unchanged_rewrite_does_not_flag_an_existing_job_term() -> None:
    profile = make_profile()
    profile.experience[0].bullets[0].text = "Built Kubernetes services"
    resume = make_resume(exp_text="Built Kubernetes services")

    assert (
        check_unsupported_terms(
            resume, profile, make_requirements(keywords=["Kubernetes"])
        )
        == []
    )


def test_blank_job_skill_names_are_ignored() -> None:
    assert (
        check_unsupported_terms(
            make_resume(),
            make_profile(),
            make_requirements(must=["", "   "]),
        )
        == []
    )


def test_unknown_resume_skill_is_flagged() -> None:
    issues = check_skills(make_resume(skills=["Kubernetes"]), make_profile())

    assert [(issue.source_id, issue.kind.value) for issue in issues] == [
        (None, "unknown_skill")
    ]


def test_known_resume_skill_passes_case_insensitively() -> None:
    assert check_skills(make_resume(skills=["pYtHoN"]), make_profile()) == []


@pytest.mark.parametrize(
    ("summary", "skills", "exp_text", "expected"),
    [
        ("", ["Python", "Docker"], "", 1.0),
        ("", ["Python"], "", 0.5),
        ("", [], "", 0.0),
        ("", [], "", 1.0),
        ("", [], "Uses Python in production", 0.5),
        ("Docker specialist", [], "", 0.5),
    ],
)
def test_keyword_coverage(
    summary: str,
    skills: list[str],
    exp_text: str,
    expected: float,
) -> None:
    requirements = make_requirements(
        must=[]
        if expected == 1.0 and not summary and not skills and not exp_text
        else ["Python", "Docker"]
    )

    assert (
        keyword_coverage(
            make_resume(summary=summary, skills=skills, exp_text=exp_text),
            requirements,
        )
        == expected
    )


def test_code_checks_join_issues_from_the_individual_checks() -> None:
    resume = make_resume(
        exp_text="Built Python services using Kubernetes for 13 customers",
        skills=["Kubernetes"],
    )

    issues = run_code_checks(
        resume,
        make_profile(),
        make_requirements(must=["Kubernetes"]),
    )

    assert {issue.kind.value for issue in issues} == {
        "number_changed",
        "unsupported_term",
        "unknown_skill",
    }


def test_code_checks_preserve_distinct_unknown_skill_issues() -> None:
    issues = run_code_checks(
        make_resume(skills=["Kubernetes", "Terraform"]),
        make_profile(),
        make_requirements(),
    )

    unknown_skills = [issue for issue in issues if issue.kind.value == "unknown_skill"]
    assert len(unknown_skills) == 2
