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
from jobagent.models import MatchInput, TailoredResume, load_profile, TailorInput, JobRequirements, Profile
from pathlib import Path
from jobagent.rendering.checks import (
    check_parseable,
    extract_text,
    fit_to_one_page,
)

repository = TrackerRepository()

def discover_and_store(settings : Settings):
    config = load_sources(settings.sources_path)
    results = discover(config)
    exist = 0
    new  = 0
    for job in results.jobs:
        if repository.upsert_job(job):
            new += 1
        else:
            exist += 1

    results (new, exist)

def extract_pending(limits: Limits):
    client = get_settings()
    extractor = ExtractorAgent(get_client(client))
    need_requirement= repository.jobs_needing_extraction()

    for job in need_requirement:
        try:
            req = extractor.run(job)
            repository.save_requirements(
                job.id,
                req,
                text_sha256(extractor.build_prompt(job)),
                client.model_small
            )
        except (LLMError, ValueError) as e:
            print(f"Extraction failed for {job.id}: {e}")

    return len(need_requirement)
    

def match_pending(profile, limit):
    client = get_settings()
    matcher = MatcherAgent(get_client(client))
    extractor = ExtractorAgent(get_client(client))
    profile_path = Path(client.profile_path)

    profile_hash = file_sha256(profile_path)
    matching = repository.jobs_needing_match(profile_hash)

    for job in matching:
        try:
            req = extractor.run(job)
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
    client = get_settings()
    profile = load_profile(client.profile_path)
    req = repository.get_requirements(job_id)
    tailor = TailorAgent(client, limits)
    validator = ValidatorAgent(client)
    
    tailor_resume = tailor.run(
        TailorInput(
            profile=profile,
            requirements=req,
            job_id=job_id,
            job_description=,
            feedback=[]
        )
    )
    def validate_function(
        resume: TailoredResume,
        profile: Profile,
        requirements: JobRequirements,
    ) -> ValidationReport:
        report = validate(tailor_resume, profile, req, validator)
        return report

    try:
        tailor_outcome = tailor_with_validation(
            run_tailor=tailor.run,
            validate_fn=validate_function,
            inp=TailorInput(
                profile=profile,
                requirements=req,
                job_id=job_id,
                job_description=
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
