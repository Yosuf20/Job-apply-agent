from jobagent.models import SelectionLimits
from jobagent.agents.tailor import merge

limits = SelectionLimits(
        max_bullets_per_experience = 4,
        min_bullets_per_experience = 2,
        min_bullets_per_project = 1,
        max_bullets_per_project = 4,
        max_projects = 3,
        max_total_bullets = 10
        )

def _test_for_merge():
    tailored_resume = merge(limits, )
