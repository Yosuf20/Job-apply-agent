from jobagent.config import get_settings
from jobagent.discovery.service import discover, load_sources
from jobagent.llm.client import LLMTransientError, StructuredOutputError, get_client
from jobagent.models import load_profile, SelectionLimits, TailorInput
from jobagent.agents.extractor import ExtractorAgent
from jobagent.agents.tailor import TailorAgent


def main():
    settings =  get_settings()
    profile = load_profile(settings.profile_path)
    result = discover(load_sources(settings.sources_path))
    client = get_client(settings)
    extractor = ExtractorAgent(client)
    limits = SelectionLimits(
                        max_bullets_per_experience = 4,
                        min_bullets_per_experience = 2,
                        min_bullets_per_project = 1,
                        max_bullets_per_project = 4,
                        max_projects = 3,
                        max_total_bullets = 10
                    )
    tailor = TailorAgent(client,limits)
    for job in result.jobs[:3]:
        try:
            requirements = extractor.run(job)           

            Resume = tailor.run(
                TailorInput(
                    profile=profile,
                    requirements=requirements,
                    job_id=job.id,
                    job_description=job.description,
                    feedback=[],
                )
            )
        except (LLMTransientError, StructuredOutputError) as error:
                    print(f"{job.title}: FAILED - {error}")
                    continue

        print("Summary of Resume:", Resume.summary)
        print("Experience of Tailored Resume:", Resume.experience)
        print("Project of Tailored Resume:", Resume.projects)

if __name__ == "__main__":
    main()