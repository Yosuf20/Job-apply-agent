"""PDF text checks and one-page trimming without changing font size."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pypdf import PdfReader

from jobagent.matching.skills import normalize
from jobagent.models import (
    FitResult,
    ParseCheckResult,
    Profile,
    TailoredBullet,
    TailoredExperience,
    TailoredProject,
    TailoredResume,
)

_SECTION_HEADINGS = ("Summary", "Skills", "Experience", "Projects", "Education")
_Section = Literal["experience", "projects"]
_Candidate = tuple[_Section, int, int, str, float, int]


def page_count(pdf_path: Path | str) -> int:
    return len(PdfReader(str(pdf_path)).pages)


def extract_text(pdf_path: Path | str) -> str:
    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _headings_in_order(text: str) -> list[str]:
    heading_names = {heading.casefold(): heading for heading in _SECTION_HEADINGS}
    found = []
    for line in text.splitlines():
        normalized = " ".join(line.split()).casefold()
        if normalized in heading_names:
            found.append(heading_names[normalized])
    return found


def _expected_headings(resume: TailoredResume, profile: Profile) -> list[str]:
    present = {
        "Summary": bool(resume.summary.strip()),
        "Skills": bool(resume.skills),
        "Experience": bool(resume.experience),
        "Projects": bool(resume.projects),
        "Education": bool(profile.education),
    }
    return [heading for heading in _SECTION_HEADINGS if present[heading]]


def _resume_bullets(resume: TailoredResume) -> list[TailoredBullet]:
    return [
        bullet
        for entry in (*resume.experience, *resume.projects)
        for bullet in entry.bullets
    ]


def _bullet_coverage(text: str, resume: TailoredResume) -> float:
    normalized_text = f" {normalize(text)} "
    prefixes = [
        normalize(" ".join(bullet.text.split()[:6]))
        for bullet in _resume_bullets(resume)
    ]
    prefixes = [prefix for prefix in prefixes if prefix]
    if not prefixes:
        return 1.0
    found = sum(f" {prefix} " in normalized_text for prefix in prefixes)
    return found / len(prefixes)


def check_parseable(
    text: str,
    resume: TailoredResume,
    profile: Profile,
) -> ParseCheckResult:
    problems: list[str] = []
    collapsed_text = " ".join(text.split()).casefold()
    if not text.strip():
        problems.append("No extractable text was found.")

    expected_name = "".join(profile.name.split()).casefold()
    actual_name = "".join(text.split()).casefold()
    if expected_name and expected_name not in actual_name:
        problems.append("The profile name is missing from extracted text.")

    expected_email = " ".join(profile.email.split()).casefold()
    if expected_email and expected_email not in collapsed_text:
        problems.append("The profile email is missing from extracted text.")

    if _headings_in_order(text) != _expected_headings(resume, profile):
        problems.append("Section headings are missing or out of order.")

    if "\ufffd" in text or _bullet_coverage(text, resume) < 0.9:
        problems.append("Extracted text is garbled or missing resume bullets.")
    return ParseCheckResult(problems=problems)


def _lowest_scoring_bullet(
    resume: TailoredResume,
    scores: dict[str, float],
) -> _Candidate | None:
    candidates: list[_Candidate] = []
    order = 0
    sections: tuple[
        tuple[_Section, Sequence[TailoredExperience | TailoredProject]], ...
    ] = (
        ("experience", resume.experience),
        ("projects", resume.projects),
    )
    for section, entries in sections:
        for parent_index, entry in enumerate(entries):
            if len(entry.bullets) > 1:
                for bullet_index, bullet in enumerate(entry.bullets):
                    candidates.append(
                        (
                            section,
                            parent_index,
                            bullet_index,
                            bullet.source_id,
                            scores.get(bullet.source_id, float("-inf")),
                            order,
                        )
                    )
                    order += 1
            else:
                order += len(entry.bullets)
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item[4], -item[5]))


def _remove_bullet(
    resume: TailoredResume,
    candidate: _Candidate,
) -> TailoredResume:
    section, parent_index, bullet_index, _, _, _ = candidate
    trimmed = resume.model_copy(deep=True)
    entries = trimmed.experience if section == "experience" else trimmed.projects
    entries[parent_index].bullets.pop(bullet_index)
    return trimmed


def fit_to_one_page(
    resume: TailoredResume,
    scores: dict[str, float],
    render_pages: Callable[[TailoredResume], int],
) -> tuple[TailoredResume, FitResult]:
    trimmed = resume.model_copy(deep=True)
    pages = render_pages(trimmed)
    removed_ids: list[str] = []
    while pages > 1:
        candidate = _lowest_scoring_bullet(trimmed, scores)
        if candidate is None:
            break
        removed_ids.append(candidate[3])
        trimmed = _remove_bullet(trimmed, candidate)
        pages = render_pages(trimmed)
    return trimmed, FitResult(
        page_count=pages,
        removed_ids=removed_ids,
        fits=pages <= 1,
    )
