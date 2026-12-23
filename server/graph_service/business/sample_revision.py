"""Strong revisions for one stored dataset sample.

A sample revision binds the exact stored payload bytes to the row timestamp that
was written with them. Detail reads, review decisions, scoring and regeneration
returns compare the same value, so an optimistic update can only succeed against
the row the caller actually displayed. The helper is standalone so every sample
writer can share one revision semantic instead of inventing its own digest.
"""

from __future__ import annotations

import hashlib
import re
from typing import Final

SAMPLE_REVISION_VERSION: Final = 'dataset-sample-revision.v1'
SAMPLE_REVISION_PREFIX: Final = 'dsr1_'
SAMPLE_REVISION_HEADER: Final = 'ETag'
SAMPLE_REVISION_PRECONDITION_HEADER: Final = 'If-Match'
SAMPLE_REVISION_REQUIRED_DETAIL: Final = 'sample revision is required'
SAMPLE_REVISION_INVALID_DETAIL: Final = 'sample revision is invalid'
SAMPLE_REVISION_STALE_DETAIL: Final = 'dataset sample changed during review or scoring'

_REVISION_PATTERN = re.compile(rf'^{SAMPLE_REVISION_PREFIX}[0-9a-f]{{64}}$')


class SampleRevisionRequired(ValueError):
    """The caller omitted the strong revision precondition."""


class SampleRevisionInvalid(ValueError):
    """The caller supplied a malformed, weak or ambiguous revision."""


def dataset_sample_revision(payload: str, updated_at: str) -> str:
    """Return a strong revision for one stored payload and row timestamp."""
    if not isinstance(payload, str) or not isinstance(updated_at, str):
        raise TypeError('sample revision inputs must be text')
    digest = hashlib.sha256()
    digest.update(SAMPLE_REVISION_VERSION.encode('ascii'))
    digest.update(b'\0')
    digest.update(updated_at.encode('utf-8', 'surrogatepass'))
    digest.update(b'\0')
    digest.update(payload.encode('utf-8', 'surrogatepass'))
    return f'{SAMPLE_REVISION_PREFIX}{digest.hexdigest()}'


def sample_revision_etag(revision: str) -> str:
    """Render a revision as one strong HTTP entity tag."""
    if not isinstance(revision, str) or not _REVISION_PATTERN.fullmatch(revision):
        raise SampleRevisionInvalid(SAMPLE_REVISION_INVALID_DETAIL)
    return f'"{revision}"'


def parse_if_match(value: str | None) -> str:
    """Parse exactly one strong ``If-Match`` revision in wire format.

    The value must be one quoted strong entity tag. Bare revisions, ``*``, weak
    tags and comma-joined lists are rejected: a return decision needs the
    concrete row the reviewer saw, never "whatever is current".
    """
    if value is None or not value.strip():
        raise SampleRevisionRequired(SAMPLE_REVISION_REQUIRED_DETAIL)
    candidates = [candidate.strip() for candidate in value.split(',')]
    if len(candidates) != 1:
        raise SampleRevisionInvalid(SAMPLE_REVISION_INVALID_DETAIL)
    candidate = candidates[0]
    if not (candidate.startswith('"') and candidate.endswith('"')) or len(candidate) < 2:
        raise SampleRevisionInvalid(SAMPLE_REVISION_INVALID_DETAIL)
    candidate = candidate[1:-1]
    if candidate == '*' or not _REVISION_PATTERN.fullmatch(candidate):
        raise SampleRevisionInvalid(SAMPLE_REVISION_INVALID_DETAIL)
    return candidate


def revision_matches(expected: str, actual: str) -> bool:
    """Compare two revisions without leaking either value in an error."""
    return isinstance(expected, str) and isinstance(actual, str) and expected == actual
