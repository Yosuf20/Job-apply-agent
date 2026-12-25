"""Render a tailored resume as a text-based, single-column PDF."""

from __future__ import annotations

import hashlib
import re
import tempfile
import unicodedata
from datetime import date as Date
from datetime import datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from playwright.sync_api import sync_playwright

from jobagent.models import Profile, RenderOptions, TailoredResume

_TEMPLATE_DIR = Path(__file__).parent / "templates"
_CSS_PATH = _TEMPLATE_DIR / "resume.css"
_ENVIRONMENT = Environment(
    loader=FileSystemLoader(_TEMPLATE_DIR),
    autoescape=True,
)


def _format_date(start_or_end: str | None) -> str:
    if start_or_end is None or not start_or_end.strip():
        return "Present"
    try:
        parsed = datetime.strptime(start_or_end, "%Y-%m")
    except ValueError:
        return start_or_end
    return parsed.strftime("%b %Y")


def slugify(value: str) -> str:
    ascii_value = (
        unicodedata.normalize("NFKD", value)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_value).strip("-")
    return slug or "resume"


def pdf_filename(company: str, title: str, date: Date | str, job_id: str) -> str:
    date_text = date.isoformat() if isinstance(date, Date) else date
    suffix_slug = slugify(job_id)[:20]
    job_hash = hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:12]
    suffix = f"{suffix_slug}-{job_hash}"
    prefix = "-".join(slugify(part) for part in (company, title, date_text))
    max_stem_length = 116
    prefix = prefix[: max_stem_length - len(suffix) - 1].rstrip("-")
    stem = f"{prefix}-{suffix}" if prefix else suffix
    return f"{stem}.pdf"


def render_html(
    resume: TailoredResume,
    profile: Profile,
    options: RenderOptions,
) -> str:
    template = _ENVIRONMENT.get_template("resume.html.j2")
    return template.render(
        resume=resume,
        profile=profile,
        options=options,
        css=_CSS_PATH.read_text(encoding="utf-8"),
        format_date=_format_date,
    )


def html_to_pdf(
    html: str,
    out_path: Path,
    options: RenderOptions,
) -> None:
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    margins = {
        "top": f"{options.margin_top_mm}mm",
        "bottom": f"{options.margin_bottom_mm}mm",
        "left": f"{options.margin_left_mm}mm",
        "right": f"{options.margin_right_mm}mm",
    }
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_page()
            page.set_content(html, wait_until="load")
            page.pdf(
                path=str(output),
                format=options.page_size,
                margin=margins,
                print_background=True,
            )
        finally:
            browser.close()


def render_and_count(
    resume: TailoredResume,
    profile: Profile,
    options: RenderOptions,
    tmp_dir: Path,
) -> int:
    from jobagent.rendering.checks import page_count

    work_root = Path(tmp_dir)
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="resume-fit-", dir=work_root) as temp:
        pdf_path = Path(temp) / "resume.pdf"
        html_to_pdf(render_html(resume, profile, options), pdf_path, options)
        return page_count(pdf_path)
