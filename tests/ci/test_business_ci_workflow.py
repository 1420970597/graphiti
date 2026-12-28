"""Regression coverage for the business CI container jobs.

Business CI used to build only the development image, so a production
``server/Dockerfile.business`` or ``frontend/Dockerfile`` runtime image could
break while the workflow stayed green (issue #431). These checks read the
workflow definition and require a build-only build of both production images
plus the real-IP web proxy smoke.
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / '.github' / 'workflows' / 'business-ci.yml'


def load_workflow() -> dict:
    return yaml.load(WORKFLOW_PATH.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)


def run_scripts() -> str:
    return '\n'.join(
        step.get('run', '') for job in load_workflow()['jobs'].values() for step in job['steps']
    )


def docker_builds(script: str) -> list[str]:
    """Return each docker build invocation as one normalized line."""
    joined = script.replace('\\\n', ' ')
    builds = []
    for line in joined.splitlines():
        normalized = ' '.join(line.split())
        if 'docker build' in normalized:
            builds.append(normalized)
    return builds


def test_business_ci_builds_both_production_images_without_pushing() -> None:
    script = run_scripts()
    builds = docker_builds(script)

    assert any('--file server/Dockerfile.business' in build for build in builds), (
        'business CI must build the production backend image'
    )
    assert any(
        '--file frontend/Dockerfile' in build and '--target' not in build for build in builds
    ), 'business CI must build the final web runtime image, not only the build stage'
    assert all('--push' not in build for build in builds)
    assert 'docker push' not in script


def test_business_ci_runs_the_real_ip_smoke() -> None:
    assert 'bash scripts/check_business_real_ip_smoke.sh' in run_scripts()
