"""Checks that Docker build contexts exclude local secrets and keep source.

``Dockerfile.dev`` copies the whole repository into the development image, so
any file missing from ``.dockerignore`` is baked into an image layer (issue
#440). The matcher below follows the documented ``.dockerignore`` semantics
used by BuildKit: later patterns win, ``!`` re-includes, slash-less patterns
match any path component, and ``**`` spans directories.
"""

from __future__ import annotations

import functools
import posixpath
import re
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


class BuildContext(NamedTuple):
    ignore_file: Path
    tracked_prefix: str
    sensitive: tuple[str, ...]
    required: tuple[str, ...]


CONTEXTS = {
    'repository': BuildContext(
        ignore_file=REPO_ROOT / '.dockerignore',
        tracked_prefix='',
        sensitive=(
            '.env',
            '.env.local',
            'server/.env',
            '.envrc',
            'deploy/.envrc',
            '.llm_config',
            'server/.llm_config',
            'deploy/tls.pem',
            'deploy/tls.key',
            'deploy/client.p12',
            'id_rsa',
            'keys/id_rsa_backup',
            'credentials.json',
            'config/credentials-prod.json',
            'business.db',
            'data/business.db-wal',
            'data/portal.sqlite3',
            'data/portal.sqlite3-journal',
            'spec/tactics.pdf',
            'output/dataset.zip',
        ),
        required=(
            '.dockerignore',
            'Dockerfile',
            'Dockerfile.dev',
            'Makefile',
            'README.md',
            'pyproject.toml',
            'uv.lock',
            'conftest.py',
            '.env.example',
            '.env.business.example',
            '.llm_config.example',
            'examples/azure-openai/.env.example',
            'graphiti_core/nodes.py',
            'graphiti_core/prompts/extract_nodes.py',
            'business_core/documents.py',
            'server/pyproject.toml',
            'server/uv.lock',
            'server/graph_service/main.py',
            'server/graph_service/business_app.py',
            'server/tests/test_business_credential_security.py',
            'tests/ci/test_docker_build_context.py',
            'tests/business_core/test_real_pdf_corpus.py',
            'tests/test_helpers.py',
            'frontend/package.json',
            'frontend/src/main.jsx',
            'mcp_server/pyproject.toml',
        ),
    ),
    'frontend': BuildContext(
        ignore_file=REPO_ROOT / 'frontend' / '.dockerignore',
        tracked_prefix='frontend/',
        sensitive=(
            '.env',
            '.env.local',
            '.envrc',
            'deploy/tls.pem',
            'deploy/tls.key',
            'deploy/client.p12',
            'id_rsa',
            'credentials.json',
            'config/credentials-prod.json',
            'local.sqlite3',
            'public/manual.pdf',
            'public/export.zip',
        ),
        required=(
            'Dockerfile',
            'package.json',
            'package-lock.json',
            'index.html',
            'nginx.conf',
            'security-headers.conf',
            'trusted-proxies.conf',
            'vite.config.js',
            'public/favicon.svg',
            'src/main.jsx',
            'src/api.js',
            'tests/api-data.test.js',
        ),
    ),
}


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    """Translate one .dockerignore pattern like BuildKit's pattern matcher."""
    expression: list[str] = []
    index = 0
    while index < len(pattern):
        character = pattern[index]
        index += 1
        if character == '*':
            if index < len(pattern) and pattern[index] == '*':
                index += 1
                if index < len(pattern) and pattern[index] == '/':
                    index += 1
                expression.append('.*' if index == len(pattern) else '(?:.*/)?')
            else:
                expression.append('[^/]*')
        elif character == '?':
            expression.append('[^/]')
        elif character == '\\' and index < len(pattern):
            expression.append(re.escape(pattern[index]))
            index += 1
        elif character in '[]':
            expression.append(character)
        else:
            expression.append(re.escape(character))
    return re.compile(''.join(expression))


def _load_rules(ignore_file: Path) -> list[tuple[bool, re.Pattern[str]]]:
    rules: list[tuple[bool, re.Pattern[str]]] = []
    for raw_line in ignore_file.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        exclusion = line.startswith('!')
        if exclusion:
            line = line[1:].strip()
        line = posixpath.normpath(line)
        if line in ('', '.', '/'):
            continue
        rules.append((exclusion, _pattern_regex(line.lstrip('/'))))
    return rules


def _is_excluded(rules: list[tuple[bool, re.Pattern[str]]], path: str) -> bool:
    """Return whether Docker would drop ``path`` from the build context."""
    path = posixpath.normpath(path)
    excluded = False
    parent = posixpath.dirname(path)
    parent_dirs = parent.split('/') if parent not in ('', '.') else []
    for exclusion, regex in rules:
        if exclusion != excluded:
            continue
        matched = regex.fullmatch(path) is not None
        if not matched:
            matched = any(
                regex.fullmatch('/'.join(parent_dirs[: index + 1]))
                for index in range(len(parent_dirs))
            )
        if matched:
            excluded = not exclusion
    return excluded


@functools.cache
def _tracked_files() -> tuple[str, ...] | None:
    try:
        result = subprocess.run(
            ['git', 'ls-files', '-z'],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        # git may be absent from the image, or .git may point outside a
        # bind-mounted worktree; the explicit path checks above still apply.
        return None
    return tuple(name for name in result.stdout.decode('utf-8').split('\0') if name)


@pytest.mark.parametrize('context_name', sorted(CONTEXTS))
def test_sensitive_local_files_are_excluded(context_name: str) -> None:
    context = CONTEXTS[context_name]
    rules = _load_rules(context.ignore_file)

    leaked = [path for path in context.sensitive if not _is_excluded(rules, path)]

    assert leaked == []


@pytest.mark.parametrize('context_name', sorted(CONTEXTS))
def test_required_source_files_are_included(context_name: str) -> None:
    context = CONTEXTS[context_name]
    rules = _load_rules(context.ignore_file)

    dropped = [path for path in context.required if _is_excluded(rules, path)]

    assert dropped == []


@pytest.mark.parametrize('context_name', sorted(CONTEXTS))
def test_tracked_files_are_not_dropped_from_the_build_context(context_name: str) -> None:
    tracked_files = _tracked_files()
    if tracked_files is None:
        pytest.skip('git metadata is unavailable in this checkout')
    context = CONTEXTS[context_name]
    rules = _load_rules(context.ignore_file)
    prefix = context.tracked_prefix

    dropped = [
        tracked
        for tracked in tracked_files
        if tracked.startswith(prefix) and _is_excluded(rules, tracked[len(prefix) :])
    ]

    assert dropped == []


def test_matcher_follows_docker_ignore_semantics() -> None:
    rules = _load_rules(REPO_ROOT / '.dockerignore')

    # Existing intentional exclusions keep working, including nested paths.
    assert _is_excluded(rules, '.git/config')
    assert _is_excluded(rules, 'frontend/node_modules/pkg/index.js')
    assert _is_excluded(rules, 'frontend/dist/assets/app.js')
    assert _is_excluded(rules, 'graphiti_core/__pycache__/nodes.cpython-312.pyc')
    assert _is_excluded(rules, '.venv/lib/python3.12/site-packages/x.py')

    # Ordinary source and re-included templates survive.
    assert not _is_excluded(rules, 'graphiti_core/nodes.py')
    assert not _is_excluded(rules, 'server/graph_service/main.py')
    assert not _is_excluded(rules, 'nested/.env.example')
