"""Regression coverage for the business container image pin check.

The smoke script used to inspect only Dockerfile ``FROM`` lines, so an
unpinned external ``COPY --from`` image slipped through (issue #433). These
tests exercise every supported reference form: digest-pinned tags, stage
aliases and indices, and unpinned external images.
"""

from __future__ import annotations

import importlib.util
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / 'scripts' / 'check_business_image_pins.py'
SPEC = importlib.util.spec_from_file_location('business_image_pins', SCRIPT)
assert SPEC and SPEC.loader
image_pins = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = image_pins
SPEC.loader.exec_module(image_pins)

PYTHON = f'python:3.12-slim@sha256:{"d" * 64}'
UV = f'ghcr.io/astral-sh/uv:0.13.15@sha256:{"e" * 64}'
NEO4J = f'neo4j:5.26-community@sha256:{"1" * 64}'


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip('\n'), encoding='utf-8')
    return path


def test_accepts_pinned_images_and_stage_references(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        'Dockerfile.accept',
        f"""\
        FROM {PYTHON} AS base
        FROM --platform=$BUILDPLATFORM {PYTHON} AS build
        COPY --from=base /uv /bin/
        COPY --from=0 /a /b
        COPY --from={UV} /uv /uvx /bin/
        FROM base AS final
        """,
    )

    assert image_pins.check_paths([path]) == []


def test_rejects_unpinned_from_and_copy_from(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        'Dockerfile.reject',
        """\
        FROM python:3.12-slim
        FROM python:3.12-slim@sha256:abc AS short
        COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /bin/
        COPY --from=nginx:latest /etc/nginx /etc/nginx
        """,
    )

    assert image_pins.check_paths([path]) == [
        f'unpinned FROM reference in {path}:1: python:3.12-slim',
        f'unpinned FROM reference in {path}:2: python:3.12-slim@sha256:abc',
        f'unpinned COPY --from reference in {path}:3: ghcr.io/astral-sh/uv:0.13.15',
        f'unpinned COPY --from reference in {path}:4: nginx:latest',
    ]


def test_accepts_aliases_in_any_case_and_ignores_comments(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        'Dockerfile.aliases',
        f"""\
        # COPY --from=nginx:latest /x /y
        FROM {PYTHON} AS Build
        copy --from=build /a /b
        FROM Build AS Final
        COPY --from=1 /c /d
        """,
    )

    assert image_pins.check_paths([path]) == []


def test_joins_line_continuations(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        'Dockerfile.continuation',
        f"""\
        from {PYTHON} \\
            AS base
        copy --from=base \\
            /a /b
        """,
    )

    assert image_pins.check_paths([path]) == []


def test_accepts_scratch_base(tmp_path: Path) -> None:
    path = write(tmp_path, 'Dockerfile.scratch', 'FROM scratch\nCOPY app /app\n')

    assert image_pins.check_paths([path]) == []


def test_compose_requires_digest_or_local_business_image(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        'compose.yml',
        f"""\
        services:
          api:
            image: graphiti-business-backend:local
          db:
            image: {NEO4J}
          bad:
            image: neo4j:5.26-community
        """,
    )

    assert image_pins.check_paths([path]) == [
        f'unpinned image reference in {path}:7: neo4j:5.26-community'
    ]


def test_pinned_references_are_unique_and_sorted(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        'Dockerfile.pinned',
        f"""\
        FROM {PYTHON}
        FROM {PYTHON}
        COPY --from={UV} /uv /uvx /bin/
        """,
    )

    assert image_pins.pinned_references([path]) == sorted([PYTHON, UV])


def test_repository_container_inputs_are_pinned() -> None:
    files = [
        REPO_ROOT / 'Dockerfile.dev',
        REPO_ROOT / 'server' / 'Dockerfile.business',
        REPO_ROOT / 'frontend' / 'Dockerfile',
        REPO_ROOT / 'docker-compose.business.yml',
        REPO_ROOT / 'docker-compose.dev.yml',
    ]

    assert image_pins.check_paths(files) == []


def test_business_dockerfiles_pin_uv_by_digest() -> None:
    for relative in ('Dockerfile.dev', 'server/Dockerfile.business'):
        path = REPO_ROOT / relative
        references = image_pins.dockerfile_references(str(path), path.read_text(encoding='utf-8'))
        uv_refs = [reference.ref for reference in references if 'astral-sh/uv' in reference.ref]

        assert uv_refs, f'{relative} must pull uv'
        assert all(image_pins.DIGEST_PIN.search(ref) for ref in uv_refs)


def test_frontend_stage_alias_is_not_an_image_pull() -> None:
    path = REPO_ROOT / 'frontend' / 'Dockerfile'
    references = image_pins.dockerfile_references(str(path), path.read_text(encoding='utf-8'))

    assert 'build' not in {reference.ref for reference in references}


def test_smoke_script_uses_the_pin_checker() -> None:
    text = (REPO_ROOT / 'scripts' / 'check_business_container_smoke.sh').read_text(encoding='utf-8')

    assert 'check_business_image_pins.py' in text
    assert '--list-pinned' in text
