"""Manually render, fit, and parse-check a resume from the example profile."""

from __future__ import annotations

from datetime import date
from functools import partial
from pathlib import Path

from jobagent.models import (
    JobRequirements,
    Profile,
    RenderOptions,
    SelectedExperience,
    SelectedProject,
    Selection,
    SelectionLimits,
    TailoredBullet,
    TailoredExperience,
    TailoredProject,
    TailoredResume,
    load_profile,
)
from jobagent.rendering.checks import (
    check_parseable,
    extract_text,
    fit_to_one_page,
)
from jobagent.rendering.render import (
    html_to_pdf,
    pdf_filename,
    render_and_count,
    render_html,
)
from jobagent.tailoring.selector import select_content

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "output"


def main() -> None:
    profile = load_profile(ROOT / "data" / "profile.example.yaml")
    requirements = _requirements()
    selection = select_content(profile, requirements, _selection_limits())
    scores = {bullet.source_id: bullet.score for bullet in selection.bullet_to_list()}
    resume = _example_resume(profile, selection)
    options = RenderOptions()
    render_pages = partial(
        render_and_count,
        profile=profile,
        options=options,
        tmp_dir=OUTPUT_DIR,
    )
    trimmed, fit_result = fit_to_one_page(resume, scores, render_pages)
    html = render_html(trimmed, profile, options)
    output = OUTPUT_DIR / pdf_filename(
        "Example Co",
        trimmed.role_label,
        date.today(),
        trimmed.job_id,
    )
    html_to_pdf(html, output, options)
    parse_result = check_parseable(extract_text(output), trimmed, profile)
    print(f"Fits one page: {fit_result.fits} ({fit_result.page_count} pages)")
    print(f"Removed bullet ids: {fit_result.removed_ids}")
    print(f"Parse check: {parse_result.ok}; problems: {parse_result.problems}")
    print(f"PDF: {output}")


def _requirements() -> JobRequirements:
    return JobRequirements(
        must_have_skills=["Python", "FastAPI", "PostgreSQL"],
        nice_to_have_skills=["LangGraph", "Docker"],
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


def _example_resume(profile: Profile, selection: Selection) -> TailoredResume:
    experience = [_example_experience(entry) for entry in selection.selected_experience]
    projects = [_example_project(entry) for entry in selection.selected_projects]
    return TailoredResume(
        job_id="render-demo",
        role_label="Backend Engineer",
        summary=profile.summary,
        skills=[skill.name for skill in profile.skills[:6]],
        experience=experience,
        projects=projects,
    )


def _example_experience(entry: SelectedExperience) -> TailoredExperience:
    return TailoredExperience(
        company=entry.company,
        title=entry.title,
        start=entry.start,
        end=entry.end,
        bullets=[
            TailoredBullet(source_id=bullet.source_id, text=bullet.text)
            for bullet in entry.bullets
        ],
    )


def _example_project(entry: SelectedProject) -> TailoredProject:
    return TailoredProject(
        name=entry.name,
        tech=entry.tech,
        bullets=[
            TailoredBullet(source_id=bullet.source_id, text=bullet.text)
            for bullet in entry.bullets
        ],
    )


if __name__ == "__main__":
    main()
