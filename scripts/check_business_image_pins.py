#!/usr/bin/env python3
"""Fail when a business Dockerfile or Compose image reference is not pinned.

Every image the business build pulls must carry an immutable manifest digest
(``@sha256:<64 lowercase hex>``). Dockerfile ``FROM`` and ``COPY --from``
references may also name an earlier build stage by alias or index; those are
build-local names rather than image pulls and are allowed. ``scratch`` is the
reserved empty base image and needs no digest. Compose ``image:`` entries may
name a locally built ``graphiti-business-*:local`` image.

Usage:
    check_business_image_pins.py FILE...
    check_business_image_pins.py --list-pinned FILE...
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

DIGEST_PIN = re.compile(r'@sha256:[0-9a-f]{64}$')
LOCAL_COMPOSE_IMAGE = re.compile(r'graphiti-business-[A-Za-z0-9_.-]+:local$')


@dataclass(frozen=True)
class ImageReference:
    file: str
    line: int
    kind: str
    ref: str


def _dockerfile_instructions(text: str) -> Iterator[tuple[int, str, str]]:
    """Yield (first line number, upper-case instruction, arguments)."""
    pending: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        # Full-line comments, including ones inside a continuation, are not
        # part of the instruction.
        if not line or line.startswith('#'):
            continue
        if not pending:
            start = number
        if line.endswith('\\'):
            pending.append(line[:-1].strip())
            continue
        pending.append(line)
        logical = ' '.join(pending)
        pending = []
        parts = logical.split(maxsplit=1)
        yield start, parts[0].upper(), parts[1] if len(parts) > 1 else ''
    if pending:
        logical = ' '.join(pending)
        parts = logical.split(maxsplit=1)
        yield start, parts[0].upper(), parts[1] if len(parts) > 1 else ''


def dockerfile_references(path: str, text: str) -> list[ImageReference]:
    """Return the external image pulls of one Dockerfile."""
    references: list[ImageReference] = []
    stages: set[str] = set()
    for number, instruction, arguments in _dockerfile_instructions(text):
        words = arguments.split()
        if instruction == 'FROM':
            # FROM [--platform=<platform>] <image> [AS <name>]
            image = next((word for word in words if not word.startswith('--')), None)
            if image is None:
                continue
            if image.lower() != 'scratch' and image.lower() not in stages:
                references.append(ImageReference(path, number, 'FROM', image))
            for index, word in enumerate(words):
                if word.lower() == 'as' and index + 1 < len(words):
                    stages.add(words[index + 1].lower())
        elif instruction == 'COPY':
            # COPY [--from=<image|stage|index>] <src>... <dest>
            for word in words:
                if not word.startswith('--from='):
                    continue
                source = word[len('--from=') :]
                if source.isdigit() or source.lower() in stages:
                    continue
                references.append(ImageReference(path, number, 'COPY --from', source))
    return references


def compose_references(path: str, text: str) -> list[ImageReference]:
    """Return the ``image:`` entries of one Compose file."""
    references: list[ImageReference] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        match = re.match(r'^\s+image:\s*(.+?)\s*$', raw)
        if match is None:
            continue
        value = match.group(1)
        if value.startswith(('"', "'")):
            quote = value[0]
            end = value.find(quote, 1)
            value = value[1:end] if end != -1 else value[1:]
        else:
            value = value.split(' #', 1)[0].rstrip()
        references.append(ImageReference(path, number, 'image', value))
    return references


def file_references(path: Path) -> list[ImageReference]:
    text = path.read_text(encoding='utf-8')
    name = path.name
    if name.startswith('Dockerfile') or name.endswith('.Dockerfile'):
        return dockerfile_references(str(path), text)
    if path.suffix in {'.yml', '.yaml'}:
        return compose_references(str(path), text)
    raise ValueError(f'unsupported file type: {path}')


def _problem(reference: ImageReference) -> str | None:
    if DIGEST_PIN.search(reference.ref):
        return None
    if reference.kind == 'image' and LOCAL_COMPOSE_IMAGE.fullmatch(reference.ref):
        return None
    return (
        f'unpinned {reference.kind} reference in {reference.file}:{reference.line}: {reference.ref}'
    )


def check_paths(paths: Sequence[Path]) -> list[str]:
    """Return one problem message per unpinned reference, in file order."""
    problems: list[str] = []
    for path in paths:
        for reference in file_references(path):
            problem = _problem(reference)
            if problem is not None:
                problems.append(problem)
    return problems


def pinned_references(paths: Sequence[Path]) -> list[str]:
    """Return every unique digest-pinned image reference, sorted."""
    refs = {
        reference.ref
        for path in paths
        for reference in file_references(path)
        if DIGEST_PIN.search(reference.ref)
    }
    return sorted(refs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--list-pinned',
        action='store_true',
        help='print unique digest-pinned references instead of checking',
    )
    parser.add_argument('files', nargs='+', type=Path)
    args = parser.parse_args(argv)

    if args.list_pinned:
        for reference in pinned_references(args.files):
            print(reference)
        return 0

    problems = check_paths(args.files)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
