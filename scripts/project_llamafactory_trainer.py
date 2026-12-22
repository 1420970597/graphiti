#!/usr/bin/env python3
"""Create an opt-in trainer-only copy of a canonical LLaMA-Factory SFT/DPO ZIP.

The input must be a canonical v2 LLaMA-Factory package produced by this project and
must pass the existing project reader/validator. The output keeps the exact training
role/content and the ``dataset_info.json`` mapping, removes only the non-training
``metadata_json`` column, and is deliberately not a canonical artifact: the project
readers require ``metadata_json`` for provenance and approval validation and still
reject the projection. Removing ``metadata_json`` does not redact training text.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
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
            'copy. The canonical input is never modified, and removing '
            'metadata_json does not redact training text.'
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
        help='destination for the trainer-only ZIP copy (must differ from the input)',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    source: Path = args.input
    destination: Path = args.output
    same_artifact = source.resolve() == destination.resolve()
    if destination.exists():
        with contextlib.suppress(OSError):
            same_artifact = same_artifact or source.samefile(destination)
    if same_artifact:
        print(
            'error: output must not replace the canonical input artifact',
            file=sys.stderr,
        )
        return 2
    try:
        if source.stat().st_size > LLAMAFACTORY_MAX_INPUT_BYTES:
            raise DatasetValidationError('LLaMA-Factory ZIP package exceeds the allowed input size')
        projected = project_llamafactory_trainer_zip(
            source.read_bytes(), format_name=args.format_name
        )
    except OSError as exc:
        print(f'error: cannot read {source}: {exc.strerror or type(exc).__name__}', file=sys.stderr)
        return 1
    except DatasetValidationError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    try:
        destination.write_bytes(projected)
    except OSError as exc:
        print(
            f'error: cannot write {destination}: {exc.strerror or type(exc).__name__}',
            file=sys.stderr,
        )
        return 1
    print(destination)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
