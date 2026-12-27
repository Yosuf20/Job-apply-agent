from jobagent.config import get_settings
from jobagent.discovery.service import discover, load_sources
from jobagent.tracking.repository import TrackerRepository 
from jobagent.agents.extractor import ExtractorAgent
from jobagent.tracking.hashing import file_sha256, text_sha256
from jobagent.llm.client import get_client

def discover_and_store(settings : Settings):
    config = load_sources(settings.sources_path)
    results = discover(config)
    TR = TrackerRepository()
    exist = 0
    new  = 0
    for job in results.jobs:
        if TR.upsert_job(job):
            new += 1
        else:
            exist += 1

    results (new, exist)

def extract_pending(limits: Limits):
    TR = TrackerRepository()
    setting = get_settings
    extractor = ExtractorAgent(get_client(setting))
    need_requirement= TR.jobs_needing_extraction()

    for job in need_requirement:
        try:
            req = extractor.run(job)
            TR.save_requirements(
                job.id,
                req,
                text_sha256(extractor.build_prompt(job)),
                setting.model_small
            )
        except (LLMError, ValueError) as e:
            print(f"Extraction failed for {job.id}: {e}")

    return len(need_requirement)
    

def match_pending():
    pass

def tailor_job():
    pass

def render_job():
    pass