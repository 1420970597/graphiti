from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / '.github' / 'workflows'
BUSINESS_BASE_BRANCH = 'codex/business-container-guidance'
WORKFLOWS = (
    WORKFLOWS_DIR / 'issue-intake.yml',
    WORKFLOWS_DIR / 'business-pr-intake.yml',
)
BUSINESS_CLA_WORKFLOW = WORKFLOWS_DIR / 'business-cla.yml'


@pytest.mark.parametrize('path', WORKFLOWS)
def test_intake_workflow_is_a_single_deterministic_job(path: Path):
    document = yaml.load(path.read_text(), Loader=yaml.BaseLoader)

    assert document['permissions'] == {}
    assert set(document['jobs']) == {'intake'}
    intake = document['jobs']['intake']
    assert 'env' not in intake

    # The decider and the apply step both use only the workflow token; no model
    # key or third-party dependency is involved anywhere in the file.
    run_steps = [step for step in intake['steps'] if 'run' in step]
    assert len(run_steps) == 2
    assert any('decide.py' in step['run'] for step in run_steps)
    assert any('apply.py' in step['run'] and '--write' in step['run'] for step in run_steps)
    for step in run_steps:
        assert set(step['env']) == {'GITHUB_TOKEN'}


@pytest.mark.parametrize('path', WORKFLOWS)
def test_intake_workflow_needs_no_llm_secret_or_pip_install(path: Path):
    text = path.read_text()

    assert 'INTAKE_API_KEY' not in text
    assert 'INTAKE_MODEL' not in text
    assert 'INTAKE_BASE_URL' not in text
    assert 'secrets.' not in text
    assert 'pip install' not in text


@pytest.mark.parametrize('path', WORKFLOWS)
def test_intake_workflow_only_interpolates_trusted_metadata(path: Path):
    text = path.read_text()

    assert 'github.event.issue.body' not in text
    assert 'github.event.issue.title' not in text
    assert 'github.event.pull_request.body' not in text
    assert 'github.event.pull_request.title' not in text


@pytest.mark.parametrize('path', WORKFLOWS)
def test_intake_workflow_actions_are_pinned_to_full_shas(path: Path):
    action_uses = re.findall(r'^\s*uses:\s*([^#\s]+)', path.read_text(), flags=re.MULTILINE)

    assert action_uses
    assert all(re.fullmatch(r'[^@]+@[0-9a-f]{40}', action) for action in action_uses)


def test_issue_intake_permissions_and_triggers():
    document = yaml.load(WORKFLOWS[0].read_text(), Loader=yaml.BaseLoader)

    assert set(document['on']) == {'issues'}
    assert set(document['on']['issues']['types']) == {'opened', 'edited', 'reopened'}
    intake = document['jobs']['intake']
    assert intake['permissions'] == {'contents': 'read', 'issues': 'write'}
    assert 'issue_comment' not in str(document['on'])


def test_pr_intake_permissions():
    document = yaml.load(WORKFLOWS[1].read_text(), Loader=yaml.BaseLoader)

    assert document['jobs']['intake']['permissions'] == {
        'contents': 'read',
        'pull-requests': 'write',
        'issues': 'read',
    }


def test_business_pull_request_workflows_replace_shared_main_paths():
    # Repo-level pull_request_target policies can match only exact workflow
    # paths, and the old paths are shared with main, so the business branch
    # must use distinct paths instead of keeping the shared ones.
    assert not (WORKFLOWS_DIR / 'pr-intake.yml').exists()
    assert not (WORKFLOWS_DIR / 'cla.yml').exists()
    assert WORKFLOWS[1].is_file()
    assert BUSINESS_CLA_WORKFLOW.is_file()


@pytest.mark.parametrize('path', [WORKFLOWS[1], BUSINESS_CLA_WORKFLOW])
def test_business_pull_request_workflows_only_target_business_base(path: Path):
    document = yaml.load(path.read_text(), Loader=yaml.BaseLoader)

    assert set(document['on']) == {'pull_request_target'}
    assert document['on']['pull_request_target']['branches'] == [BUSINESS_BASE_BRANCH]
    assert 'pull_request' not in document['on']
    assert 'issue_comment' not in document['on']


def test_business_cla_workflow_has_no_pr_code_and_skips_unconfigured_app():
    text = BUSINESS_CLA_WORKFLOW.read_text()
    document = yaml.load(text, Loader=yaml.BaseLoader)

    assert set(document['on']['pull_request_target']['types']) == {
        'opened',
        'closed',
        'synchronize',
    }
    assert document['permissions'] == {
        'actions': 'write',
        'contents': 'write',
        'pull-requests': 'write',
        'statuses': 'write',
    }

    job = document['jobs']['CLAAssistant']
    assert job['if'] == "vars.CLA_APP_ID != ''"
    assert all('run' not in step for step in job['steps'])
    assert all(not step.get('uses', '').startswith('actions/checkout@') for step in job['steps'])
    assert 'github.event.pull_request.head' not in text
    assert 'github.head_ref' not in text
    assert 'head.repo.full_name' not in text
    assert text.count('secrets.') == 1
    assert '${{ secrets.CLA_APP_PRIVATE_KEY }}' in text

    action_uses = re.findall(r'^\s*uses:\s*([^#\s]+)', text, flags=re.MULTILINE)
    assert action_uses
    assert all(re.fullmatch(r'[^@]+@[0-9a-f]{40}', action) for action in action_uses)

    token_step = next(
        step
        for step in job['steps']
        if step.get('uses', '').startswith('actions/create-github-app-token@')
    )
    assert token_step['with'] == {
        'app-id': '${{ vars.CLA_APP_ID }}',
        'private-key': '${{ secrets.CLA_APP_PRIVATE_KEY }}',
    }

    assistant_step = next(
        step
        for step in job['steps']
        if step.get('uses', '').startswith('SiliconLabsSoftware/action-cla-assistant@')
    )
    assert assistant_step['with']['path-to-signatures'] == 'signatures/version1/cla.json'
    assert assistant_step['with']['path-to-document'] == (
        'https://github.com/getzep/graphiti/blob/main/Zep-CLA.md'
    )
    assert assistant_step['with']['branch'] == 'main'
    assert assistant_step['with']['allowlist'] == (
        'paul-paliychuk,prasmussen15,danielchalef,pevans,dependabot[bot],'
        'ellipsis-dev,Claude[bot],claude[bot],devin-ai-integration[bot]'
    )


def test_stale_workflow_covers_every_promised_close_clock_label():
    # CONTRIBUTING.md and templates/pr_needs_rework.md promise a 14-day close
    # clock for every needs-* flag; the stale workflow must enforce all of them.
    stale = yaml.load(
        (REPO_ROOT / '.github' / 'workflows' / 'stale.yml').read_text(),
        Loader=yaml.BaseLoader,
    )
    step = stale['jobs']['stale']['steps'][0]['with']

    assert set(step['any-of-labels'].split(',')) == {
        'needs-info',
        'needs-issue',
        'needs-rfc',
        'needs-tests',
        'needs-rework',
    }
    assert set(step['exempt-issue-labels'].split(',')) == {'rfc-approved', 'security'}
    assert set(step['exempt-pr-labels'].split(',')) == {'rfc-approved', 'security'}


def test_pr_intake_runs_for_fork_pull_requests_without_touching_their_code():
    # pull_request_target is what lets the bot label fork pull requests. It is
    # safe only while every checkout pins the base branch and nothing reads the
    # pull request head, so those two facts are locked down together.
    text = WORKFLOWS[1].read_text()
    document = yaml.load(text, Loader=yaml.BaseLoader)

    assert 'pull_request_target' in document['on']
    assert document['on']['pull_request_target']['branches'] == [BUSINESS_BASE_BRANCH]
    assert set(document['on']['pull_request_target']['types']) == {
        'opened',
        'synchronize',
        'reopened',
        'ready_for_review',
        'edited',
    }
    assert 'pull_request' not in document['on']
    assert 'head.repo.full_name' not in text
    assert 'github.event.pull_request.head' not in text
    assert 'github.head_ref' not in text

    checkouts = [
        step
        for job in document['jobs'].values()
        for step in job['steps']
        if step.get('uses', '').startswith('actions/checkout@')
    ]
    assert checkouts
    for step in checkouts:
        assert step['with']['ref'] == '${{ github.event.pull_request.base.sha }}'
        assert step['with']['persist-credentials'] == 'false'


def test_ai_moderator_workflow_exists_and_reads_models():
    path = REPO_ROOT / '.github' / 'workflows' / 'ai-moderator.yml'
    document = yaml.load(path.read_text(), Loader=yaml.BaseLoader)

    job = document['jobs']['spam-detection']
    assert job['permissions']['models'] == 'read'
