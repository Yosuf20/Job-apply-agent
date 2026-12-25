"""Persist only rendered resumes that passed page-fit and parse checks."""

from pathlib import Path

from jobagent.models import FitResult, ParseCheckResult
from jobagent.tracking.repository import TrackerRepository


def save_resume_if_valid(
    repository: TrackerRepository,
    job_id: str,
    pdf_path: Path,
    fit_result: FitResult,
    parse_result: ParseCheckResult,
) -> bool:
    if not fit_result.fits or not parse_result.ok:
        return False
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"Rendered resume PDF does not exist: {path}")
    repository.save_tailored_resume(job_id, str(path.resolve()))
    return True
