from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / '.github' / 'workflows' / 'socket-firewall-connectivity.yml'
ACTION_PATH = REPO_ROOT / '.github' / 'actions' / 'setup-socket-firewall' / 'action.yml'
GUARD_DOCKERFILE = REPO_ROOT / 'tests' / 'ci' / 'fixtures' / 'Dockerfile.socket-guard'
GUARD_DOCKERFILE_RELATIVE = 'tests/ci/fixtures/Dockerfile.socket-guard'


def load_workflow() -> dict:
    return yaml.load(WORKFLOW_PATH.read_text(), Loader=yaml.BaseLoader)


def job_json(job: dict) -> str:
    return json.dumps(job)


def run_script(job: dict) -> str:
    return '\n'.join(step.get('run', '') for step in job['steps'])


def all_step_names(job: dict) -> str:
    return '\n'.join(step.get('name', '') for step in job['steps'])


def secret_mount_run_blocks(text: str) -> list[str]:
    run_blocks = re.findall(r'(?ms)^RUN\b.*?(?=^[A-Z]+\b|\Z)', text)
    return [block for block in run_blocks if '--mount=type=secret' in block]


def assert_no_shell_tracing(script: str) -> None:
    assert 'xtrace' not in script
    for match in re.finditer(r'(?m)(?:^|[;&|])\s*set\s+([^\n;]+)', script):
        words = match.group(1).split()
        for word in words:
            if word.startswith('-') and not word.startswith('--'):
                assert 'x' not in word, f'shell tracing enabled by set {word}'


def test_workflow_uses_standard_github_hosted_ubuntu_24_04_runners():
    document = load_workflow()

    assert document['jobs']
    for job in document['jobs'].values():
        assert job['runs-on'] == 'ubuntu-24.04'
    assert 'depot-ubuntu' not in WORKFLOW_PATH.read_text()


def test_workflow_preserves_triggers_permissions_and_pinned_actions():
    text = WORKFLOW_PATH.read_text()
    document = load_workflow()

    assert set(document['on']) == {'pull_request', 'push'}
    expected_paths = [
        '.github/workflows/**',
        '.github/actions/setup-socket-firewall/**',
        '**/Dockerfile',
        '**/Dockerfile.*',
    ]
    assert document['on']['pull_request']['paths'] == expected_paths
    assert document['on']['push']['branches'] == ['main']
    assert document['on']['push']['paths'] == expected_paths
    assert document['permissions'] == {'contents': 'read'}
    assert 'pull_request_target' not in text
    assert 'codex/business-container-guidance' not in text

    action_uses = re.findall(r'^\s*uses:\s*([^#\s]+)', text, flags=re.MULTILINE)
    remote_uses = [action for action in action_uses if not action.startswith('./')]
    assert remote_uses
    assert all(re.fullmatch(r'[^@]+@[0-9a-f]{40}', action) for action in remote_uses)


def test_public_fallback_job_verifies_no_secret_path_without_secrets_or_socket():
    document = load_workflow()
    job = document['jobs']['public-fallback']

    assert 'public fallback' in job['name'].lower()
    assert 'secret-backed' not in job['name'].lower()
    assert 'if' not in job
    assert 'secrets.' not in job_json(job)

    setup = next(
        step
        for step in job['steps']
        if step.get('uses') == './.github/actions/setup-socket-firewall'
    )
    assert setup['with']['socket-api-key'] == ''
    assert setup['with']['sfw-download-url'].startswith('http://127.0.0.1:')

    script = run_script(job)
    assert 'SOCKET_FIREWALL_ENABLED:-}" = "false"' in script
    assert 'test -z "${BASH_ENV:-}"' in script
    assert 'command -v sfw' in script
    assert 'type -t uv' in script
    assert 'uv pip install' in script
    assert 'six==1.17.0' in script
    assert GUARD_DOCKERFILE_RELATIVE in script
    assert '--build-arg SOCKET_FIREWALL_ENABLED=false' in script
    assert 'sfw-guard-public' in script
    assert 'public-fallback' in script


def test_secret_backed_jobs_skip_when_key_absent_and_keep_same_repo_guard():
    document = load_workflow()
    key_job = document['jobs']['key_availability']
    detect_step = key_job['steps'][0]

    assert key_job['runs-on'] == 'ubuntu-24.04'
    assert detect_step['env']['SOCKET_API_KEY'] == '${{ secrets.SOCKET_API_KEY }}'
    assert 'set -x' not in detect_step['run']
    assert 'echo "$SOCKET_API_KEY' not in detect_step['run']
    assert key_job['outputs']['present'] == '${{ steps.detect.outputs.present }}'
    assert 'public no-secret fallback' in detect_step['run']

    for job_id in ('connectivity', 'docker-guard'):
        job = document['jobs'][job_id]
        assert 'secret-backed' in job['name']
        assert job['needs'] == 'key_availability'
        assert "needs.key_availability.outputs.present == 'true'" in job['if']
        assert "github.event_name == 'push'" in job['if']
        assert 'github.event.pull_request.head.repo.full_name == github.repository' in job['if']


def test_connectivity_retains_provider_backed_routing_and_fail_closed_checks():
    document = load_workflow()
    job = document['jobs']['connectivity']
    script = run_script(job)
    names = all_step_names(job)

    assert 'Require Socket Firewall to be enabled' in names
    assert 'Check uv is routed through sfw' in names
    assert 'Prove a real install is brokered by sfw' in names
    assert 'if [ "${SOCKET_FIREWALL_ENABLED:-}" != "true" ]' in script
    assert "type uv | grep -F 'sfw uv'" in script
    assert 'uv pip install --system --target "$work"' in script
    assert 'six==1.17.0' in script
    assert 'test -f "$work/six.py"' in script


def test_docker_guard_retains_enforcement_cachebust_and_fail_closed_controls():
    document = load_workflow()
    job = document['jobs']['docker-guard']
    script = run_script(job)

    assert GUARD_DOCKERFILE_RELATIVE in script
    assert script.count('--build-arg SOCKET_FIREWALL_ENABLED=true') >= 3
    assert '--secret id=socket_api_key,env=SOCKET_API_KEY' in script
    assert 'ERROR: SOCKET_FIREWALL_ENABLED=true but socket_api_key is missing' in script
    assert '--build-arg "SOCKET_SCAN_ID=$1"' in script
    assert 'if [ "$first" != "$repeat" ]' in script
    assert 'if [ "$first" = "$changed" ]' in script
    assert 'cat /socket-install-mode' in script
    assert '# syntax=docker/dockerfile' not in WORKFLOW_PATH.read_text()


def test_guard_dockerfile_is_shared_and_keeps_public_path_independent_of_socket():
    text = GUARD_DOCKERFILE.read_text()

    assert '# syntax=docker/dockerfile:1.9' in text
    assert 'FROM python:3.12-slim' in text
    assert 'ADD https://astral.sh/uv/install.sh /uv-installer.sh' in text
    assert 'ERROR: SOCKET_FIREWALL_ENABLED=true but socket_api_key is missing' in text
    assert 'sfw uv pip install --system six==1.17.0' in text
    assert 'uv pip install --system six==1.17.0' in text
    assert 'date +%s%N > /socket-scan-stamp' in text
    assert 'public-fallback' in text
    assert 'sfw-linux-${SFW_ARCH}' in text

    download_block = text.split('RUN --mount=type=secret,id=socket_api_key', 1)[1].split(
        'RUN --mount=type=cache', 1
    )[0]
    assert 'if [ "$SOCKET_FIREWALL_ENABLED" = "true" ]' in download_block
    assert 'sfw-linux-${SFW_ARCH}' in download_block
    assert 'curl -fsSL' in download_block
    assert download_block.index(
        'if [ "$SOCKET_FIREWALL_ENABLED" = "true" ]'
    ) < download_block.index('curl -fsSL')


def test_guard_dockerfile_secret_mount_runs_disable_shell_tracing():
    blocks = secret_mount_run_blocks(GUARD_DOCKERFILE.read_text())

    assert len(blocks) == 2
    for block in blocks:
        assert 'set -eu;' in block
        assert_no_shell_tracing(block)
        assert 'if [ ! -s /run/secrets/socket_api_key ]' in block
        assert 'ERROR: SOCKET_FIREWALL_ENABLED=true but socket_api_key is missing' in block
        assert 'exit 1' in block
    assert 'public-fallback' in blocks[1]


def test_setup_action_retains_no_secret_soft_skip_and_secret_wrapper_behavior():
    text = ACTION_PATH.read_text()

    assert 'SOCKET_FIREWALL_ENABLED=false' in text
    assert 'SOCKET_FIREWALL_ENABLED=true' in text
    assert 'if [ -z "$SOCKET_API_KEY_INPUT" ]' in text
    assert 'command sfw uv' in text
    assert 'BASH_ENV=' in text
    assert 'SFW_TELEMETRY_DISABLED=true' in text
