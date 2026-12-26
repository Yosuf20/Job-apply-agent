import pytest

from jobagent.models import (
    Experience,
    FitResult,
    ParseCheckResult,
    Profile,
    RenderOptions,
    TailoredBullet,
    TailoredExperience,
    TailoredResume,
)
from jobagent.rendering.checks import (
    check_parseable,
    extract_text,
    fit_to_one_page,
    page_count,
)
from jobagent.rendering.render import html_to_pdf


def make_check_resume(
    bullet_count: int = 1,
    *,
    summary: str = "",
    skills: list[str] | None = None,
) -> tuple[TailoredResume, Profile]:
    bullets = [
        TailoredBullet(
            source_id=f"source-{index}",
            text=f"Alpha source bullet number {index} with details",
        )
        for index in range(bullet_count)
    ]
    resume = TailoredResume(
        job_id="job-1",
        role_label="Engineer",
        summary=summary,
        skills=skills or [],
        experience=[
            TailoredExperience(
                company="Example Co",
                title="Engineer",
                start="2020",
                bullets=bullets,
            )
        ],
        projects=[],
    )
    profile = Profile(
        name="Alex Example",
        email="alex@example.test",
        phone="555-0100",
        location="Example City",
        summary="Profile summary.",
        experience=[
            Experience(
                company="Example Co",
                title="Engineer",
                start="2020",
                bullets=[
                    {
                        "id": f"source-{index}",
                        "text": f"Alpha source bullet number {index} with details",
                    }
                    for index in range(bullet_count)
                ],
            )
        ],
    )
    return resume, profile


def parseable_text(resume: TailoredResume, profile: Profile) -> str:
    parts = [
        profile.name,
        profile.email,
        "Summary" if resume.summary else "",
        "Skills" if resume.skills else "",
        "Experience",
    ]
    parts.extend(bullet.text for entry in resume.experience for bullet in entry.bullets)
    return "\n".join(part for part in parts if part)


def test_check_parseable_accepts_case_and_whitespace_variations() -> None:
    resume, profile = make_check_resume(summary="Summary text", skills=["Python"])
    text = (
        "a l e x   e x a m p l e\n"
        "ALEX@EXAMPLE.TEST\n"
        "   sUmMaRy  \n"
        "  sKiLls   \n"
        " eXpeRience \n"
        "Alpha source bullet number 0 with details"
    )

    result = check_parseable(text, resume, profile)

    assert result.ok
    assert result.problems == []


def test_check_parseable_reports_missing_name() -> None:
    resume, profile = make_check_resume()
    text = parseable_text(resume, profile).replace(profile.name, "")

    result = check_parseable(text, resume, profile)

    assert "The profile name is missing from extracted text." in result.problems


def test_check_parseable_reports_missing_email() -> None:
    resume, profile = make_check_resume()
    text = parseable_text(resume, profile).replace(profile.email, "")

    result = check_parseable(text, resume, profile)

    assert "The profile email is missing from extracted text." in result.problems


def test_check_parseable_compares_headings_in_order() -> None:
    resume, profile = make_check_resume(summary="Summary text", skills=["Python"])
    text = (
        f"{profile.name}\n{profile.email}\n"
        "Experience\nSkills\nSummary\nAlpha source bullet number 0 with details"
    )

    result = check_parseable(text, resume, profile)

    assert "Section headings are missing or out of order." in result.problems


def test_check_parseable_reports_replacement_character() -> None:
    resume, profile = make_check_resume()
    text = parseable_text(resume, profile) + "\n\ufffd"

    result = check_parseable(text, resume, profile)

    assert "Extracted text is garbled or missing resume bullets." in result.problems


def test_check_parseable_allows_exactly_ninety_percent_bullet_coverage() -> None:
    resume, profile = make_check_resume(bullet_count=10)
    text = parseable_text(resume, profile)
    text = text.replace(
        "Alpha source bullet number 9 with details",
        "",
    )

    result = check_parseable(text, resume, profile)

    assert result.ok


def test_check_parseable_reports_bullet_coverage_below_ninety_percent() -> None:
    resume, profile = make_check_resume(bullet_count=10)
    text = parseable_text(resume, profile)
    for index in (8, 9):
        text = text.replace(f"Alpha source bullet number {index} with details", "")

    result = check_parseable(text, resume, profile)

    assert "Extracted text is garbled or missing resume bullets." in result.problems


def test_check_parseable_reports_no_extractable_text() -> None:
    resume, profile = make_check_resume()

    result = check_parseable("", resume, profile)

    assert "No extractable text was found." in result.problems


def test_parse_check_result_ok_reflects_problems() -> None:
    assert ParseCheckResult().ok
    assert not ParseCheckResult(problems=["Missing email"]).ok


def make_fit_resume() -> TailoredResume:
    return TailoredResume(
        job_id="job-fit",
        role_label="Engineer",
        summary="Summary",
        skills=["Python"],
        experience=[
            TailoredExperience(
                company="Example Co",
                title="Engineer",
                start="2020",
                bullets=[
                    TailoredBullet(source_id=f"e{index}", text=f"Experience {index}")
                    for index in range(1, 4)
                ],
            )
        ],
        projects=[
            {
                "name": "Example Project",
                "tech": ["Python"],
                "bullets": [
                    {"source_id": "p1", "text": "Project 1"},
                    {"source_id": "p2", "text": "Project 2"},
                ],
            }
        ],
    )


def bullet_count(resume: TailoredResume) -> int:
    return sum(len(entry.bullets) for entry in resume.experience) + sum(
        len(project.bullets) for project in resume.projects
    )


def test_fit_to_one_page_does_not_trim_when_first_render_fits() -> None:
    resume = make_fit_resume()
    original = resume.model_dump()
    calls: list[int] = []

    trimmed, result = fit_to_one_page(
        resume,
        {},
        lambda current: calls.append(bullet_count(current)) or 1,
    )

    assert result == FitResult(page_count=1, fits=True)
    assert trimmed.model_dump() == original
    assert calls == [5]


def test_fit_to_one_page_removes_one_lowest_scoring_bullet_per_pass() -> None:
    resume = make_fit_resume()
    calls: list[int] = []

    trimmed, result = fit_to_one_page(
        resume,
        {"e1": 3.0, "e2": 0.0, "e3": 2.0, "p1": 4.0, "p2": 5.0},
        lambda current: (
            calls.append(bullet_count(current))
            or (2 if bullet_count(current) > 2 else 1)
        ),
    )

    assert result.removed_ids == ["e2", "e3", "p1"]
    assert calls == [5, 4, 3, 2]
    assert bullet_count(trimmed) == 2


def test_fit_to_one_page_breaks_ties_by_removing_later_bullets_first() -> None:
    resume = make_fit_resume()
    trimmed, result = fit_to_one_page(
        resume,
        {"e1": 1.0, "e2": 1.0, "e3": 1.0, "p1": 1.0, "p2": 1.0},
        lambda current: 2 if bullet_count(current) > 2 else 1,
    )

    assert result.removed_ids == ["p2", "e3", "e2"]
    assert bullet_count(trimmed) == 2


def test_fit_to_one_page_treats_missing_scores_as_lowest() -> None:
    resume = make_fit_resume()
    trimmed, result = fit_to_one_page(
        resume,
        {"e1": 0.0, "e2": 0.0, "e3": 0.0, "p1": 0.0},
        lambda current: 2 if bullet_count(current) > 4 else 1,
    )

    assert result.removed_ids == ["p2"]
    assert bullet_count(trimmed) == 4


def test_fit_to_one_page_preserves_last_bullet_and_reports_no_fit() -> None:
    source = make_fit_resume()
    resume = source.model_copy(
        update={
            "experience": [
                source.experience[0].model_copy(
                    update={
                        "bullets": [
                            TailoredBullet(source_id="only-e", text="Only experience")
                        ]
                    }
                )
            ],
            "projects": [
                source.projects[0].model_copy(
                    update={
                        "bullets": [
                            TailoredBullet(source_id="only-p", text="Only project")
                        ]
                    }
                )
            ],
        }
    )
    original = resume.model_dump()
    calls = 0

    def always_two_pages(_: TailoredResume) -> int:
        nonlocal calls
        calls += 1
        return 2

    trimmed, result = fit_to_one_page(resume, {}, always_two_pages)

    assert result == FitResult(page_count=2, fits=False)
    assert result.removed_ids == []
    assert trimmed.model_dump() == original
    assert calls == 1


@pytest.mark.browser
def test_pdf_page_count_and_text_extraction_for_one_page(tmp_path) -> None:
    pdf_path = tmp_path / "one.pdf"
    html_to_pdf(
        "<html><body><h1>ONE_PAGE_TEXT</h1></body></html>",
        pdf_path,
        RenderOptions(),
    )

    assert page_count(pdf_path) == 1
    assert "ONE_PAGE_TEXT" in extract_text(pdf_path)


@pytest.mark.browser
def test_pdf_page_count_and_text_extraction_for_two_pages(tmp_path) -> None:
    pdf_path = tmp_path / "two.pdf"
    html = (
        "<html><body>"
        "<div style='break-after: page'>FIRST_PAGE_TEXT</div>"
        "<div>SECOND_PAGE_TEXT</div>"
        "</body></html>"
    )
    html_to_pdf(html, pdf_path, RenderOptions())

    assert page_count(pdf_path) == 2
    text = extract_text(pdf_path)
    assert "FIRST_PAGE_TEXT" in text
    assert "SECOND_PAGE_TEXT" in text


@pytest.mark.browser
def test_pdf_helpers_raise_for_missing_file(tmp_path) -> None:
    missing = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        page_count(missing)
    with pytest.raises(FileNotFoundError):
        extract_text(missing)
