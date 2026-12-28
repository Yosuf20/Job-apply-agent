from jobagent.config import get_settings
from jobagent.discovery.service import discover, load_sources
from jobagent.tracking.repository import TrackerRepository 
from jobagent.agents.extractor import ExtractorAgent
from jobagent.agents.matcher import MatcherAgent
from jobagent.agents.tailor import TailorAgent
from jobagent.agents.validator import ValidatorAgent, validate, ValidationReport
from jobagent.validation.loop import tailor_with_validation
from jobagent.tracking.hashing import file_sha256, text_sha256
from jobagent.llm.client import get_client, LLMError, LLMNonTransientError
from jobagent.models import(
    MatchInput, 
    TailoredResume, 
    load_profile, 
    TailorInput, 
    JobRequirements, 
    Profile, 
    RenderOptions,
    SelectionLimits,
) 
from pathlib import Path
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
from datetime import date
from functools import partial




repository = TrackerRepository()

def discover_and_store(settings):
    config = load_sources(settings.sources_path)
    results = discover(config)
    exist = 0
    new  = 0
    for job in results.jobs:
        if repository.upsert_job(job):
            new += 1
        else:
            exist += 1

    return (new, exist)

def extract_pending(limit: int):
    client = get_settings()
    extractor = ExtractorAgent(get_client(client))
    need_requirement = repository.jobs_needing_extraction()
    need_requirement = need_requirement[:limit]

    success_extract = 0

    for job in need_requirement:
        try:
            req = extractor.run(job)
            repository.save_requirements(
                job.id,
                req,
                text_sha256(extractor.build_prompt(job)),
                client.model_small
            )
            success_extract += 1
        except (LLMError, ValueError) as e:
            print(f"Extraction failed for {job.id}: {e}")

    return success_extract
    

def match_pending(profile, limit: int):
    client = get_settings()
    matcher = MatcherAgent(get_client(client))
    profile_path = Path(client.profile_path)

    profile_hash = file_sha256(profile_path)
    matching = repository.jobs_needing_match(profile_hash)
    if limit < 1:
        raise ValueError("limit must be at least 1")
    matching = matching[:limit]

    for job in matching:
        try:
            if repository.get_requirements(job.id) is None:
                continue
            else:
                req = repository.get_requirements(job.id)
                match = matcher.run(
                    MatchInput(
                        profile=profile,
                        requirements = req,
                        job_id=job.id,
                        job_title=job.title
                    )
                )
                repository.save_match(
                    result=match,
                    profile_hash=profile_hash,
                    prompt_hash=text_sha256(matcher.build_prompt(job)),
                    model_name=client.model_small
                )
        except (LLMError, ValueError) as e:
            print(f"Match Failed for {job.id}: {e}")

    return len(matching)


def tailor_job(job_id) -> TailoredResume:
    limits = SelectionLimits(
        max_bullets_per_experience=4,
        min_bullets_per_experience=1,
        min_bullets_per_project=1,
        max_bullets_per_project=2,
        max_projects=2,
        max_total_bullets=10,
    )

    client = get_settings()
    profile = load_profile(client.profile_path)
    req = repository.get_requirements(job_id)
    tailor = TailorAgent(client, limits)
    validator = ValidatorAgent(client)

    
    def validate_function(
        resume: TailoredResume,
        profile: Profile,
        requirements: JobRequirements,
    ) -> ValidationReport:
        report = validate(resume, profile, requirements, validator)
        return report

    try:
        tailor_outcome = tailor_with_validation(
            run_tailor=tailor.run,
            validate_fn=validate_function,
            inp=TailorInput(
                profile=profile,
                requirements=req,
                job_id=job_id,
                job_description=repository.get_job(job_id).description
            ),
            profile=profile,
            requirements=req,
        )
    except (LLMNonTransientError, ValueError) as e:
        print(f"Validation demo failed: {e}")

    return tailor_outcome.resume

def render_job(job_id):
    
    tailored_resume = tailor_job(job_id)
    client = get_settings()
    profile = load_profile(client.profile_path)
    score = tailored_resume.score
    Job = repository.get_job(job_id)

    OUTPUT_DIR = client.output_dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    options = RenderOptions()
    pages = partial(
        render_and_count,
        profile=profile,
        options=options,
        tmp_dir=OUTPUT_DIR
        )

    trimmed_resume, result = fit_to_one_page(resume=tailored_resume, scores=score, render_pages=pages)

    html = render_html(trimmed_resume, profile=profile, options=options)
    output = OUTPUT_DIR / pdf_filename(
            Job.company,
            trimmed_resume.role_label,
            date.today(),
            trimmed_resume.job_id,
        )
    html_to_pdf(html, output, options)
    print(f"Fits one page: {result.fits} ({result.page_count} pages)")

    return output


