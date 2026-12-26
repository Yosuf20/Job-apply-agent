import subprocess
from pathlib import Path

import pytest

from jobagent.models import FitResult, ParseCheckResult
from jobagent.rendering.save import save_resume_if_valid


class FakeRepository:
    def __init__(self) -> None:
        self.resume_path: str | None = None
        self.status = "discovered"
        self.save_calls = 0

    def save_tailored_resume(self, job_id: str, resume_path: str) -> None:
        assert job_id == "job-1"
        self.resume_path = resume_path
        self.status = "tailored"
        self.save_calls += 1


def test_save_resume_if_valid_persists_path_and_tailored_status(tmp_path) -> None:
    pdf_path = tmp_path / "resume.pdf"
    pdf_path.write_bytes(b"%PDF-fake")
    repository = FakeRepository()

    saved = save_resume_if_valid(
        repository,
        "job-1",
        pdf_path,
        FitResult(page_count=1, fits=True),
        ParseCheckResult(),
    )

    assert saved
    assert repository.resume_path == str(pdf_path.resolve())
    assert repository.status == "tailored"
    assert repository.save_calls == 1


@pytest.mark.parametrize(
    ("fit_result", "parse_result"),
    [
        (FitResult(page_count=2, fits=False), ParseCheckResult()),
        (
            FitResult(page_count=1, fits=True),
            ParseCheckResult(problems=["Missing name"]),
        ),
    ],
)
def test_save_resume_if_invalid_leaves_tracker_unchanged(
    tmp_path, fit_result: FitResult, parse_result: ParseCheckResult
) -> None:
    pdf_path = tmp_path / "resume.pdf"
    pdf_path.write_bytes(b"%PDF-fake")
    repository = FakeRepository()

    saved = save_resume_if_valid(
        repository,
        "job-1",
        pdf_path,
        fit_result,
        parse_result,
    )

    assert not saved
    assert repository.resume_path is None
    assert repository.status == "discovered"
    assert repository.save_calls == 0


def test_save_resume_if_valid_requires_pdf_to_exist(tmp_path) -> None:
    repository = FakeRepository()

    with pytest.raises(FileNotFoundError, match="Rendered resume PDF does not exist"):
        save_resume_if_valid(
            repository,
            "job-1",
            tmp_path / "missing.pdf",
            FitResult(page_count=1, fits=True),
            ParseCheckResult(),
        )

    assert repository.resume_path is None
    assert repository.status == "discovered"
    assert repository.save_calls == 0


def test_data_output_is_gitignored() -> None:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["git", "check-ignore", "-q", "data/output/example.pdf"],
        cwd=root,
        check=False,
    )

    assert result.returncode == 0
