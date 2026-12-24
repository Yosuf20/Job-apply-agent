"""Manually evaluate code checks and the validator judge on planted cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from jobagent.agents.validator import (
    ValidatorAgent,
    ValidatorInput,
    build_pairs,
    verdicts_to_issues,
)
from jobagent.config import Settings, get_settings
from jobagent.evaluation.validator_metrics import (
    CaseResult,
    PlantedCase,
    catch_rate,
    false_alarm_rate,
)
from jobagent.llm.client import LLMTransientError, StructuredOutputError, get_client
from jobagent.models import (
    Bullet,
    Experience,
    JobRequirements,
    Profile,
    TailoredBullet,
    TailoredExperience,
    TailoredResume,
)
from jobagent.validation.checks import run_code_checks

ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "src/jobagent/agents/prompts/validator.txt"


def main() -> None:
    args = _parse_args()
    cases = _load_cases(args.cases)
    settings = get_settings()
    client = get_client(settings)
    agent = ValidatorAgent(client)
    results, details = _run_cases(cases, agent, args.delay)
    aggregate = _aggregate(results)
    _print_aggregate(aggregate)
    _save_results(_resolve(args.out), settings, details, aggregate)


def _load_cases(path: str) -> list[PlantedCase]:
    raw_cases = json.loads(_resolve(path).read_text(encoding="utf-8"))
    return [PlantedCase.model_validate(item) for item in raw_cases]


def _run_cases(
    cases: list[PlantedCase], agent: ValidatorAgent, delay: float
) -> tuple[list[CaseResult], list[dict[str, object]]]:
    results: list[CaseResult] = []
    details: list[dict[str, object]] = []
    for index, case in enumerate(cases):
        result, error = _evaluate_case(case, agent)
        results.append(result)
        details.append(
            {
                **result.model_dump(),
                "status": "failed" if error else "ok",
                "error": error,
            }
        )
        _print_case(case.id, result, error)
        if index < len(cases) - 1:
            time.sleep(delay)
    return results, details


def _aggregate(results: list[CaseResult]) -> dict[str, dict[str, float]]:
    return {
        "catch_rate": catch_rate(results),
        "false_alarm_rate": false_alarm_rate(results),
    }


def _print_case(case_id: str, result: CaseResult, error: str | None) -> None:
    status = f" FAILED - {error}" if error else ""
    print(
        f"{case_id}: code={result.flagged_by_code} "
        f"judge={result.flagged_by_judge}{status}"
    )


def _print_aggregate(aggregate: dict[str, dict[str, float]]) -> None:
    print(f"Catch rate: {aggregate['catch_rate']}")
    print(f"False-alarm rate: {aggregate['false_alarm_rate']}")


def _save_results(
    output: Path,
    settings: Settings,
    details: list[dict[str, object]],
    aggregate: dict[str, dict[str, float]],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "provider": settings.llm_provider,
                "models": {
                    "small": settings.model_small,
                    "strong": settings.model_strong,
                },
                "validator_prompt_sha256": _prompt_hash(),
                "results": details,
                "aggregate": aggregate,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _case_profile(case: PlantedCase) -> Profile:
    return Profile(
        name="Synthetic Candidate",
        email="synthetic@example.test",
        phone="555-0100",
        location="Example",
        links=[],
        summary="Synthetic profile.",
        skills=[],
        experience=[
            Experience(
                company="Synthetic Company",
                title="Engineer",
                start="2020",
                end=None,
                bullets=[
                    Bullet(
                        id=case.id,
                        text=case.source_text,
                        tags=case.source_tags,
                    )
                ],
            )
        ],
        projects=[],
        education=[],
    )


def _case_requirements(case: PlantedCase) -> JobRequirements:
    return JobRequirements(
        must_have_skills=case.job_skills,
        nice_to_have_skills=[],
        seniority="mid",
        role_type="engineering",
        keywords=[],
    )


def _case_resume(case: PlantedCase) -> TailoredResume:
    return TailoredResume(
        job_id="planted-case",
        role_label="engineering",
        summary="",
        skills=[],
        experience=[
            TailoredExperience(
                company="Synthetic Company",
                title="Engineer",
                start="2020",
                end=None,
                bullets=[TailoredBullet(source_id=case.id, text=case.rewritten)],
            )
        ],
        projects=[],
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="evals/validator_planted.example.json")
    parser.add_argument("--delay", type=float, default=3.0)
    parser.add_argument(
        "--out",
        default=(
            f"evals/results/validator_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        ),
    )
    return parser.parse_args()


def _evaluate_case(
    case: PlantedCase, agent: ValidatorAgent
) -> tuple[CaseResult, str | None]:
    profile = _case_profile(case)
    requirements = _case_requirements(case)
    resume = _case_resume(case)
    code_issues = run_code_checks(resume, profile, requirements)
    result = CaseResult(
        id=case.id,
        expected=case.expected,
        flagged_by_code=bool(code_issues),
        flagged_by_judge=False,
    )
    if code_issues:
        return result, None

    pairs = build_pairs(resume, profile)
    if not pairs:
        return result, None
    try:
        verdicts = agent.run(ValidatorInput(pairs=pairs))
    except (LLMTransientError, StructuredOutputError) as error:
        return result, str(error)
    result = result.model_copy(
        update={
            "flagged_by_judge": bool(
                verdicts_to_issues(verdicts, {pair.source_id for pair in pairs})
            )
        }
    )
    return result, None


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _prompt_hash() -> str:
    return hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
