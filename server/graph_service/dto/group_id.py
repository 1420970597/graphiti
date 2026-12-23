"""Shared group ID contract for the reference REST service.

Graphiti group IDs are graph namespaces. The core library only accepts ASCII
letters, digits, underscores, and hyphens, so the REST entry points validate the
same character set and bound the value before it reaches the graph.
"""

import re
from typing import Annotated

from pydantic import AfterValidator, Field, StringConstraints

GROUP_ID_PATTERN = r'^[A-Za-z0-9_-]+$'
GROUP_ID_MAX_LENGTH = 256
GROUP_ID_EXAMPLES = ['support-team', 'public_books']

_GROUP_ID_CHARACTERS = re.compile(r'[A-Za-z0-9_-]+')


def _reject_unsupported_characters(value: str) -> str:
    if _GROUP_ID_CHARACTERS.fullmatch(value) is None:
        raise ValueError(
            'group_id must contain only ASCII letters, digits, underscores, or hyphens'
        )
    return value


GroupId = Annotated[
    str,
    StringConstraints(
        strict=True,
        min_length=1,
        max_length=GROUP_ID_MAX_LENGTH,
        pattern=GROUP_ID_PATTERN,
    ),
    AfterValidator(_reject_unsupported_characters),
    Field(
        description=(
            'Graph group identifier containing only ASCII letters, digits, underscores, '
            f'or hyphens (1-{GROUP_ID_MAX_LENGTH} characters)'
        ),
        examples=GROUP_ID_EXAMPLES,
    ),
]
