from jobagent.agents.tailor import merge
from jobagent.tailoring.selector import select_content
from jobagent.config import get_settings
from jobagent.discovery.service import discover, load_sources
from jobagent.llm.client import LLMTransientError, StructuredOutputError, get_client
from jobagent.models import MatchInput, load_profile, SelectionLimits
from jobagent.agents.extractor import ExtractorAgent
from jobagent.agents.matcher import MatcherAgent

def main():
    settings =  get_settings()
    profile = load_profile()
    result = discover(load_sources(settings.sources_path))
    client = get_client(settings)
    extractor = ExtractorAgent(client)
    matcher = MatcherAgent(client)

    for job in result.job[:3]:
        try:
            requirements = extractor.run(job)
            match = matcher.run(
                MatchInput(
                    profile=profile,
                    requirements=requirements,
                    job_id=job.id,
                    job_title=job.title,
                )
            )
            limits = SelectionLimits(
                    max_bullets_per_experience = 4,
                    min_bullets_per_experience = 2,
                    min_bullets_per_project = 1,
                    max_bullets_per_project = 4,
                    max_projects = 3,
                    max_total_bullets = 10
                )

            selected_content = select_content(
                profile=profile,
                req=requirements,
                limits=limits
            )

            Resume = merge(selected_content, job_id=job.id, role_label=job.title, skills=profile.skills,)
        except (LLMTransientError, StructuredOutputError) as error:
                    print(f"{job.title}: FAILED - {error}")
                    continue

        print("Summary of Resume:", Resume.summary)
        print("Experience of Tailored Resume:", Resume.experience)
        print("Project of Tailored Resume:", Resume.projects)

if __name__ == "__main__":
    main()