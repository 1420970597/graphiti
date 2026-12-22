#!/usr/bin/env python3
"""Create an opt-in trainer-only copy of a canonical LLaMA-Factory SFT/DPO ZIP.

The input must be a canonical v2 LLaMA-Factory package produced by this project and
must pass the existing project reader/validator. The output keeps the exact training
role/content and the ``dataset_info.json`` mapping, removes only the non-training
``metadata_json`` column, and is deliberately not a canonical artifact: the project
readers require ``metadata_json`` for provenance and approval validation and still
reject the projection. Removing ``metadata_json`` does not redact training text.

The destination must be new. The copy is written to a sibling temporary file and
published with an exclusive atomic link, so an existing file, hardlink, or symlink
is never replaced and a failure leaves no partial output.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import stat
import sys
import tempfile
from pathlib import Path

from business_core.datasets import (
    LLAMAFACTORY_MAX_INPUT_BYTES,
    LLAMAFACTORY_TRAINER_PROJECTION_FORMATS,
    DatasetValidationError,
    project_llamafactory_trainer_zip,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Remove the non-training metadata_json column from a canonical '
            'LLaMA-Factory SFT/DPO ZIP export, producing a separate loader-ready '
            'copy. The canonical input is never modified, the output path must be '
            'new, and removing metadata_json does not redact training text.'
        )
    )
    parser.add_argument('input', type=Path, help='canonical LLaMA-Factory SFT/DPO ZIP export')
    parser.add_argument(
        '--format',
        dest='format_name',
        required=True,
        choices=sorted(LLAMAFACTORY_TRAINER_PROJECTION_FORMATS),
        help='canonical export format of the input package',
    )
    parser.add_argument(
        '--output',
        type=Path,
        required=True,
        help='new destination for the trainer-only ZIP copy (never overwritten)',
    )
    return parser


def _error_message(exc: OSError) -> str:
    return exc.strerror or type(exc).__name__


def _read_bounded(path: Path) -> bytes:
    """Read one regular file through one handle, bounded to the ZIP input cap.

    ``O_NONBLOCK`` lets the open fail fast (instead of waiting for a writer) when
    the path is a FIFO; ``fstat`` on the same descriptor rejects every non-regular
    file, and the read is capped at the limit plus one byte so a growing file
    cannot exceed the bound after the size check.
    """

    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode):
            raise DatasetValidationError('input must be a regular file')
        if status.st_size > LLAMAFACTORY_MAX_INPUT_BYTES:
            raise DatasetValidationError('LLaMA-Factory ZIP package exceeds the allowed input size')
        with os.fdopen(descriptor, 'rb') as stream:
            descriptor = -1
            content = stream.read(LLAMAFACTORY_MAX_INPUT_BYTES + 1)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if len(content) > LLAMAFACTORY_MAX_INPUT_BYTES:
        raise DatasetValidationError('LLaMA-Factory ZIP package exceeds the allowed input size')
    return content


def _destination_exists(path: Path) -> bool:
    try:
        path.lstat()
    except OSError:
        # A missing path (or missing parent) is reported by the publication step.
        return False
    return True


def _publish_exclusive(destination: Path, payload: bytes) -> None:
    """Publish ``payload`` atomically and never replace an existing destination.

    The payload is staged in a sibling temporary file, flushed and fsynced, then
    hard-linked into place. ``link`` fails with ``FileExistsError`` when the
    destination exists as a file, hardlink, or symlink (including a dangling one),
    so the check and the publication are one atomic step. The staging file is
    always removed, including after a write or publication failure.
    """

    descriptor, staging_name = tempfile.mkstemp(
        prefix=f'.{destination.name}.', suffix='.tmp', dir=destination.parent
    )
    staging = Path(staging_name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            descriptor = -1
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(staging, 0o666 & ~umask)
        os.link(staging, destination)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        with contextlib.suppress(FileNotFoundError):
            staging.unlink()


def _sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    source: Path = args.input
    destination: Path = args.output
    if _destination_exists(destination):
        try:
            same_artifact = source.samefile(destination)
        except OSError:
            same_artifact = False
        if same_artifact:
            print(
                'error: output must not replace the canonical input artifact',
                file=sys.stderr,
            )
        else:
            print('error: output already exists; choose a new path', file=sys.stderr)
        return 2
    try:
        content = _read_bounded(source)
        projected = project_llamafactory_trainer_zip(content, format_name=args.format_name)
    except OSError as exc:
        print(f'error: cannot read {source}: {_error_message(exc)}', file=sys.stderr)
        return 1
    except DatasetValidationError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    try:
        _publish_exclusive(destination, projected)
    except FileExistsError:
        print('error: output already exists; choose a new path', file=sys.stderr)
        return 1
    except OSError as exc:
        print(
            f'error: cannot write {destination}: {_error_message(exc)}',
            file=sys.stderr,
        )
        return 1
    with contextlib.suppress(OSError):
        _sync_directory(destination.parent)
    print(destination)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
