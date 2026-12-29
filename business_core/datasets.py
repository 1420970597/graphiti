"""Training-data contracts and versioned format exporters.

The internal model keeps provenance and review state alongside generated content. The
exporters intentionally operate on approved samples by default and expose the schema
version in every result so a downstream training job can reproduce its input. Single-turn
formats keep their established schemas; Alpaca and ShareGPT additionally support the
versioned multi-turn conversation mappings while GRPO, DPO and LLaMA-Factory packages
reject multi-turn samples explicitly before export.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import zlib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from io import BytesIO
from typing import Any, Literal, TypeGuard, get_args
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, LargeZipFile, ZipFile, ZipInfo

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from business_core.clarification import (
    CLARIFICATION_CONTRACT_VERSION,
    ClarificationTurnContext,
    UserTurnSource,
    clarification_context_update_for,
)
from business_core.documents import EvidenceRef, SourceLocator
from business_core.tool_schemas import (
    MAX_TOOL_SCHEMA_BYTES,
    ToolSchemaError,
    canonical_json_text,
    validate_tool_payload,
    validate_tool_schema_definition,
)


class DatasetValidationError(ValueError):
    """Raised when a sample cannot pass a deterministic export gate."""


class DatasetBudgetExceeded(DatasetValidationError):
    """Raised when rendered export content exceeds an explicit working-set budget."""


class _DuplicateJsonKeyError(DatasetValidationError):
    def __init__(self, key: str) -> None:
        super().__init__(f'duplicate JSON key {key!r}')
        self.key = key


class _NonFiniteJsonNumberError(DatasetValidationError):
    def __init__(self, token: str) -> None:
        super().__init__(f'non-finite JSON number {token!r}')
        self.token = token


# Canonical think boundary markers shared by the writers, the omission scan,
# and the readers. The exact spelling is what the canonical writers render; the
# patterns below match its case and whitespace variants as well, so a value
# such as '< THINK >' cannot pass as ordinary text while '<thinker>' still can.
THINK_OPEN_MARKER = '<think>'
THINK_CLOSE_MARKER = '</think>'
_THINK_OPEN_PATTERN = re.compile(r'<\s*think\s*>', re.IGNORECASE)
_THINK_CLOSE_PATTERN = re.compile(r'<\s*/\s*think\s*>', re.IGNORECASE)
_THINK_MARKER_PATTERN = re.compile(r'<\s*/?\s*think\s*>', re.IGNORECASE)


def _json_object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJsonKeyError(key)
        result[key] = value
    return result


def _reject_non_finite_json_constant(token: str) -> Any:
    raise _NonFiniteJsonNumberError(token)


def _parse_finite_json_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise _NonFiniteJsonNumberError(token)
    return value


def _validate_utf8_text(value: Any, *, context: str) -> None:
    """Reject strings that cannot be encoded as strict UTF-8, such as lone surrogates.

    JSON decoders accept ``\\ud800`` escapes in memory even though the resulting
    string cannot be written as UTF-8. Failing here keeps that input inside the
    ``DatasetValidationError`` boundary instead of an unwrapped
    ``UnicodeEncodeError`` at a later encode, file write, or reader use. The
    offending text is never echoed because the error message itself must stay
    UTF-8 encodable.
    """

    if isinstance(value, str):
        try:
            value.encode('utf-8')
        except UnicodeEncodeError as exc:
            # The context can embed caller identifiers, which may themselves
            # hold a surrogate; escape only what cannot be encoded so the
            # detail stays serializable without echoing the offending value.
            safe_context = context.encode('utf-8', 'backslashreplace').decode('utf-8')
            raise DatasetValidationError(
                f'{safe_context} contains a string that is not valid UTF-8: '
                f'{exc.reason} at character {exc.start}'
            ) from exc
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _validate_utf8_text(key, context=context)
            _validate_utf8_text(item, context=context)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _validate_utf8_text(item, context=context)


def _strict_json_loads(text: str, *, context: str = 'JSON content') -> Any:
    """Decode JSON while rejecting duplicate keys, non-finite numbers and invalid UTF-8."""

    value = json.loads(
        text,
        object_pairs_hook=_json_object_without_duplicate_keys,
        parse_constant=_reject_non_finite_json_constant,
        parse_float=_parse_finite_json_float,
    )
    _validate_utf8_text(value, context=context)
    return value


def _json_contains_non_string_key(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(
            not isinstance(key, str) or _json_contains_non_string_key(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_json_contains_non_string_key(item) for item in value)
    return False


def _strict_json_dumps(value: Any, *, context: str, **kwargs: Any) -> str:
    has_coerced_keys = _json_contains_non_string_key(value)
    sort_keys = bool(kwargs.get('sort_keys'))
    serialization_kwargs = (
        {**kwargs, 'sort_keys': False} if has_coerced_keys and sort_keys else kwargs
    )
    try:
        raw = json.dumps(value, allow_nan=False, **serialization_kwargs)
    except ValueError as exc:
        if 'Out of range float values' in str(exc):
            raise DatasetValidationError(
                f'{context} must not contain non-finite JSON numbers (NaN or Infinity): {exc}'
            ) from exc
        raise DatasetValidationError(f'{context} cannot be encoded as valid JSON: {exc}') from exc
    _validate_utf8_text(raw, context=context)
    if not has_coerced_keys:
        return raw
    try:
        normalized = _strict_json_loads(raw)
    except _DuplicateJsonKeyError as exc:
        raise DatasetValidationError(
            f'{context} contains ambiguous JSON object keys that duplicate after coercion: {exc}'
        ) from exc
    except _NonFiniteJsonNumberError as exc:
        raise DatasetValidationError(f'{context} contains a {exc}') from exc
    if not sort_keys:
        return raw
    return _strict_json_dumps(normalized, context=context, **kwargs)


_JSON_VALUE_ADAPTER = TypeAdapter(Any)


def _json_payload_size(value: Any) -> int:
    """Return the compact UTF-8 JSON size of a JSON-compatible value.

    Unpaired surrogates are counted as their three-byte generalized encoding,
    matching ``_utf8_length_exceeds`` and the in-memory text ``json`` accepts.
    The export writer rejects that text later; this size gate must not raise an
    unwrapped ``UnicodeEncodeError`` first.
    """

    payload = _JSON_VALUE_ADAPTER.dump_python(value, mode='json')
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(',', ':'),
    )
    return len(encoded.encode('utf-8', 'surrogatepass'))


def _provenance_raw_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _provenance_raw_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_provenance_raw_json_value(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return _JSON_VALUE_ADAPTER.dump_python(value, mode='json')


def _provenance_json_value(value: Any, *, context: str) -> Any:
    """Return JSON-compatible provenance, validating raw nested keys before coercion."""

    return _strict_json_loads(
        _strict_json_dumps(
            _provenance_raw_json_value(value),
            context=context,
            ensure_ascii=False,
        )
    )


def _has_non_finite_json_number(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, Mapping):
        return any(
            _has_non_finite_json_number(key) or _has_non_finite_json_number(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_has_non_finite_json_number(item) for item in value)
    return False


# Input bounds for the serialized dataset readers.
#
# These are the established export limits, not a new policy. The
# LLaMA-Factory ZIP reader already caps its input at 128 MiB and the GRPO
# writer already budgets 128 MiB of rendered rows. Reusing them keeps every
# artifact this package writes readable while an external JSONL or Parquet
# artifact can no longer force unbounded decoding or table materialization.
# The readers deliberately impose no record-count limit: ``MAX_EXPORT_SAMPLES``
# bounds one server-side export selection, not a public reader, so a larger
# external artifact that fits the byte budgets stays readable.
DATASET_MAX_INPUT_BYTES = 128 * 1024 * 1024
DATASET_MAX_MATERIALIZED_BYTES = 128 * 1024 * 1024


def _iter_jsonl_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield physical line numbers and lines without materializing a line list."""

    start = 0
    line_number = 0
    length = len(text)
    while start < length:
        end = text.find('\n', start)
        if end < 0:
            end = length
        line_number += 1
        yield line_number, text[start:end]
        start = end + 1


# Characters encoded per chunk when measuring a str input. One chunk's encoded
# copy is bounded independently of the total payload.
_UTF8_COUNT_CHUNK_CHARS = 64 * 1024


def _utf8_length_exceeds(text: str, limit: int) -> bool:
    """Whether ``text`` needs more than ``limit`` UTF-8 bytes.

    ``len(text)`` counts characters, so multibyte text can pass a character
    check while exceeding a byte budget. The exact length is counted in
    fixed-size chunks so no second full-size encoded copy is materialized.
    Unpaired surrogates are counted as their three-byte generalized encoding,
    matching the in-memory text ``json`` accepts.
    """

    if len(text) > limit:
        # Every character needs at least one UTF-8 byte.
        return True
    if text.isascii():
        return False
    total = 0
    for start in range(0, len(text), _UTF8_COUNT_CHUNK_CHARS):
        chunk = text[start : start + _UTF8_COUNT_CHUNK_CHARS]
        total += len(chunk.encode('utf-8', 'surrogatepass'))
        if total > limit:
            return True
    return False


def _read_jsonl(content: bytes | str, *, format_name: str) -> list[dict[str, Any]]:
    if isinstance(content, bytes):
        if len(content) > DATASET_MAX_INPUT_BYTES:
            raise DatasetValidationError(
                f'{format_name} export exceeds the allowed input size of '
                f'{DATASET_MAX_INPUT_BYTES} bytes'
            )
        try:
            text = content.decode('utf-8')
        except UnicodeDecodeError as exc:
            raise DatasetValidationError(f'{format_name} export must be UTF-8 JSONL') from exc
    else:
        text = content
        if _utf8_length_exceeds(text, DATASET_MAX_INPUT_BYTES):
            raise DatasetValidationError(
                f'{format_name} export exceeds the allowed input size of '
                f'{DATASET_MAX_INPUT_BYTES} bytes'
            )
    records: list[dict[str, Any]] = []
    for line_number, line in _iter_jsonl_lines(text):
        if not line.strip():
            continue
        try:
            value = _strict_json_loads(line, context=f'{format_name} export line {line_number}')
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f'{format_name} export line {line_number} is not valid JSON'
            ) from exc
        except _DuplicateJsonKeyError as exc:
            raise DatasetValidationError(
                f'{format_name} export line {line_number} has duplicate JSON keys: {exc}'
            ) from exc
        except _NonFiniteJsonNumberError as exc:
            raise DatasetValidationError(
                f'{format_name} export line {line_number} contains a {exc}'
            ) from exc
        except DatasetValidationError:
            raise
        except ValueError as exc:
            raise DatasetValidationError(
                f'{format_name} export line {line_number} is not valid JSON'
            ) from exc
        if not isinstance(value, dict):
            raise DatasetValidationError(
                f'{format_name} export line {line_number} must be a JSON object'
            )
        records.append(value)
    if not records:
        raise DatasetValidationError(f'{format_name} export must contain at least one record')
    return records


def _is_nonblank(value: Any) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _mapping_from(value: Any, *, label: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (list, tuple)):
        result: dict[str, Any] = {}
        for item in value:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise DatasetValidationError(f'{label} must be a key/value mapping')
            key, item_value = item
            if not isinstance(key, str):
                raise DatasetValidationError(f'{label} keys must be strings')
            if key in result:
                raise DatasetValidationError(f'{label} must not contain duplicate keys')
            result[key] = item_value
        return result
    raise DatasetValidationError(f'{label} must be a key/value mapping')


def _validate_unit_score(value: Any, *, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0 <= float(value) <= 1
    ):
        raise DatasetValidationError(f'{label} must be finite and between 0 and 1')
    return float(value)


_REWARD_TOTAL_TOLERANCE = 1e-9


def _validate_rubric_mapping(payload: Any, *, context: str) -> tuple[set[str], dict[str, float]]:
    if not isinstance(payload, Mapping):
        raise DatasetValidationError(f'{context}: rubric must be an object')
    if not _is_nonblank(payload.get('version')):
        raise DatasetValidationError(f'{context}: rubric version must not be blank')
    dimensions = _mapping_from(payload.get('dimensions'), label=f'{context}: rubric dimensions')
    if not dimensions:
        raise DatasetValidationError(f'{context}: rubric dimensions must not be empty')
    for name, description in dimensions.items():
        if not _is_nonblank(name) or not _is_nonblank(description):
            raise DatasetValidationError(
                f'{context}: rubric dimensions must have nonblank names and definitions'
            )
    weights_payload = payload.get('weights')
    weights = (
        {}
        if weights_payload is None
        else _mapping_from(weights_payload, label=f'{context}: rubric weights')
    )
    if not weights:
        raise DatasetValidationError(
            f'{context}: rubric must include explicit weights for every dimension'
        )
    if set(weights) != set(dimensions):
        raise DatasetValidationError(f'{context}: rubric weights must match all rubric dimensions')
    for weight in weights.values():
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(float(weight))
            or float(weight) < 0
        ):
            raise DatasetValidationError(
                f'{context}: rubric weights must be finite and non-negative'
            )
    total_weight = sum(float(weight) for weight in weights.values())
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise DatasetValidationError(f'{context}: rubric weights must have a finite positive total')
    minimum_score = payload.get('minimum_score')
    if minimum_score is not None and (
        isinstance(minimum_score, bool)
        or not isinstance(minimum_score, (int, float))
        or not math.isfinite(float(minimum_score))
        or not 0 <= float(minimum_score) <= 1
    ):
        raise DatasetValidationError(f'{context}: rubric minimum_score must be between 0 and 1')
    normalized_weights = {name: float(weights[name]) / total_weight for name in dimensions}
    return set(dimensions), normalized_weights


def grpo_rubric_hash(payload: Any) -> str:
    """Compute the canonical SHA-256 hash for a GRPO rubric definition."""

    if not isinstance(payload, Mapping):
        raise DatasetValidationError('GRPO rubric must be an object')
    dimensions = _mapping_from(payload.get('dimensions'), label='GRPO rubric dimensions')
    weights = _mapping_from(payload.get('weights'), label='GRPO rubric weights')
    if any(not isinstance(value, str) for value in dimensions.values()):
        raise DatasetValidationError('GRPO rubric dimensions must map strings to descriptions')
    normalized_weights: dict[str, float] = {}
    for name, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise DatasetValidationError('GRPO rubric weights must be finite numbers')
        normalized_weights[name] = float(weight)
    minimum_score = payload.get('minimum_score')
    if minimum_score is not None:
        if isinstance(minimum_score, bool) or not isinstance(minimum_score, (int, float)):
            raise DatasetValidationError('GRPO rubric minimum_score must be a finite number')
        minimum_score = float(minimum_score)
    base = {
        'version': payload.get('version'),
        'dimensions': dimensions,
        'weights': normalized_weights,
        'minimum_score': minimum_score,
    }
    canonical = json.dumps(
        base,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def _validate_rubric_model(rubric: Rubric, *, sample_id: str) -> dict[str, float]:
    _, normalized_weights = _validate_rubric_mapping(
        rubric.model_dump(mode='json'), context=sample_id
    )
    return normalized_weights


def _validate_reward_mapping(
    payload: Any,
    *,
    expected_weights: Mapping[str, float],
    context: str,
) -> None:
    if not isinstance(payload, Mapping):
        raise DatasetValidationError(f'{context}: reward must be an object')
    total = _validate_unit_score(payload.get('total'), label=f'{context}: reward total')
    dimensions = _mapping_from(payload.get('dimensions'), label=f'{context}: reward dimensions')
    if set(dimensions) != set(expected_weights):
        raise DatasetValidationError(f'{context}: reward dimensions must match rubric dimensions')
    scores: dict[str, float] = {}
    for name, score in dimensions.items():
        scores[name] = _validate_unit_score(score, label=f'{context}: reward dimension {name}')
    if not _is_nonblank(payload.get('rationale')):
        raise DatasetValidationError(f'{context}: reward rationale must not be blank')
    if not _is_nonblank(payload.get('reward_model_version')):
        raise DatasetValidationError(f'{context}: reward_model_version must not be blank')
    expected_total = sum(scores[name] * expected_weights[name] for name in expected_weights)
    if not math.isclose(
        total,
        expected_total,
        rel_tol=_REWARD_TOTAL_TOLERANCE,
        abs_tol=_REWARD_TOTAL_TOLERANCE,
    ):
        raise DatasetValidationError(
            f'{context}: reward total must match the weighted rubric score'
        )


def _validate_completion_ids(completions: Iterable[CandidateCompletion], *, sample_id: str) -> None:
    seen: set[str] = set()
    for completion in completions:
        completion_id = completion.completion_id
        if not _is_nonblank(completion_id):
            raise DatasetValidationError(f'{sample_id}: completion_id values must not be blank')
        if completion_id in seen:
            raise DatasetValidationError(f'{sample_id}: completion_id values must be unique')
        seen.add(completion_id)


def _require_completion_reward(
    completion: CandidateCompletion,
    *,
    context: str,
) -> RewardScore:
    if completion.reward is None:
        raise DatasetValidationError(f'{context}: completion reward is required')
    return completion.reward


def _validate_completion_reward(
    sample: DatasetSample,
    completion: CandidateCompletion,
    *,
    normalized_weights: Mapping[str, float],
    context: str,
) -> None:
    if sample.rubric is None:
        raise DatasetValidationError(f'{context}: rubric is required')
    reward = _require_completion_reward(completion, context=context)
    _validate_reward_mapping(
        {
            'total': reward.total,
            'dimensions': reward.dimensions,
            'rationale': reward.rationale,
            'reward_model_version': reward.reward_model_version,
        },
        expected_weights=normalized_weights,
        context=context,
    )


SOURCE_LOCATOR_KINDS = frozenset(
    {'pdf_page', 'paragraph', 'heading', 'list_item', 'table_row', 'code_block', 'text_block'}
)
# The reader accepts exactly the evidence kinds declared by EvidenceRef.kind.
EVIDENCE_REFERENCE_KINDS = frozenset(get_args(EvidenceRef.model_fields['kind'].annotation))
GENERATION_STAGE_SETS = (
    frozenset({'question', 'answer'}),
    frozenset({'question', 'think', 'answer'}),
)


def _valid_generation_stage_names(stages: Mapping[Any, Any]) -> bool:
    return not stages or frozenset(stages) in GENERATION_STAGE_SETS


def _locator_value(locator: Any, field: str) -> Any:
    if isinstance(locator, Mapping):
        return locator.get(field)
    return getattr(locator, field, None)


def _valid_optional_nonnegative_int(value: Any) -> bool:
    return value is None or (not isinstance(value, bool) and isinstance(value, int) and value >= 0)


def _valid_nonblank_string_list(value: Any) -> bool:
    return isinstance(value, tuple | list) and all(_is_nonblank(item) for item in value)


def _valid_source_locator_part_fields(locator: Any) -> bool:
    """Validate optional DOCX part descriptors with the SourceLocator contract."""

    part_path = _locator_value(locator, 'part_path')
    part_role = _locator_value(locator, 'part_role')
    if part_path is None and part_role is None:
        return True
    if isinstance(locator, Mapping):
        payload: Any = dict(locator)
    elif isinstance(locator, BaseModel):
        payload = locator.model_dump()
    else:
        return False
    try:
        SourceLocator.model_validate(payload)
    except ValueError:
        return False
    return True


def _valid_structural_locator(locator: Any) -> bool:
    kind = _locator_value(locator, 'kind')
    if not isinstance(kind, str) or kind not in SOURCE_LOCATOR_KINDS:
        return False
    for start_field, end_field, minimum in (
        ('block_start', 'block_end', 0),
        ('char_start', 'char_end', 0),
        ('page_start', 'page_end', 1),
    ):
        start = _locator_value(locator, start_field)
        end = _locator_value(locator, end_field)
        if (start is None) != (end is None):
            return False
        if start is not None and (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start < minimum
            or end < start
        ):
            return False
    if not _valid_optional_nonnegative_int(_locator_value(locator, 'table_index')):
        return False
    if not _valid_optional_nonnegative_int(_locator_value(locator, 'row_index')):
        return False
    section_path = _locator_value(locator, 'section_path')
    if section_path is not None and not _valid_nonblank_string_list(section_path):
        return False
    enrichment_model_ids = _locator_value(locator, 'enrichment_model_ids')
    if enrichment_model_ids is not None and not _valid_nonblank_string_list(enrichment_model_ids):
        return False
    if not _valid_source_locator_part_fields(locator):
        return False
    return (
        _locator_value(locator, 'block_start') is not None
        or _locator_value(locator, 'page_start') is not None
    )


def _has_evidence_provenance(
    *,
    kind: Any,
    document_id: Any,
    page_start: Any,
    page_end: Any,
    field_path: Any,
    locators: Any,
) -> bool:
    if kind == 'scenario_field' and _is_nonblank(field_path):
        return True
    if not _is_nonblank(document_id):
        return False
    if (page_start is None) != (page_end is None):
        return False
    if page_start is not None and (
        isinstance(page_start, bool)
        or isinstance(page_end, bool)
        or not isinstance(page_start, int)
        or not isinstance(page_end, int)
        or page_start < 1
        or page_end < page_start
    ):
        return False
    if locators is not None:
        if not isinstance(locators, tuple | list):
            return False
        if locators and not all(_valid_structural_locator(locator) for locator in locators):
            return False
    if page_start is not None and page_end is not None:
        return True
    return isinstance(locators, tuple | list) and bool(locators)


def _validate_evidence_reference_payload(reference: Any, *, context: str) -> None:
    if not isinstance(reference, Mapping):
        raise DatasetValidationError(f'{context}: evidence reference must be an object')
    kind = reference.get('kind')
    if not _is_nonblank(kind) or kind not in EVIDENCE_REFERENCE_KINDS:
        raise DatasetValidationError(
            f'{context}: evidence reference kind must be one of {sorted(EVIDENCE_REFERENCE_KINDS)}'
        )
    if not _is_nonblank(reference.get('source_id')):
        raise DatasetValidationError(f'{context}: evidence reference requires source_id')
    locators: Any = reference.get('source_locators')
    if locators is None:
        locators = []
    if not isinstance(locators, tuple | list):
        raise DatasetValidationError(
            f'{context}: evidence source_locators must be a list of typed locator objects'
        )
    if 'source_locators_json' in reference:
        locators_json = reference.get('source_locators_json')
        if not isinstance(locators_json, str):
            raise DatasetValidationError(f'{context}: evidence source_locators_json is required')
        try:
            json_locators = _strict_json_loads(locators_json)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f'{context} evidence source_locators_json is not valid JSON'
            ) from exc
        except _DuplicateJsonKeyError as exc:
            raise DatasetValidationError(
                f'{context} evidence source_locators_json has duplicate JSON keys: {exc}'
            ) from exc
        except _NonFiniteJsonNumberError as exc:
            raise DatasetValidationError(
                f'{context} evidence source_locators_json contains a {exc}'
            ) from exc
        except DatasetValidationError:
            raise
        except ValueError as exc:
            raise DatasetValidationError(
                f'{context} evidence source_locators_json is not valid JSON'
            ) from exc
        if not isinstance(json_locators, list):
            raise DatasetValidationError(
                f'{context} evidence source_locators_json must encode a list'
            )
        if not locators:
            locators = json_locators
    if locators and not all(_valid_structural_locator(locator) for locator in locators):
        raise DatasetValidationError(
            f'{context}: evidence source_locators contain an invalid typed locator'
        )
    relation_fields = (
        reference.get('relation_name'),
        reference.get('source_node_uuid'),
        reference.get('target_node_uuid'),
    )
    if any(field is not None for field in relation_fields) and not all(
        _is_nonblank(field) for field in relation_fields
    ):
        raise DatasetValidationError(
            f'{context}: graph edge references must include complete relation identity'
        )
    if not _has_evidence_provenance(
        kind=reference.get('kind'),
        document_id=reference.get('document_id'),
        page_start=reference.get('page_start'),
        page_end=reference.get('page_end'),
        field_path=reference.get('field_path'),
        locators=locators,
    ):
        raise DatasetValidationError(
            f'{context}: every evidence reference must identify a document page or scenario field'
        )


def _validate_evidence_refs(evidence_refs: Any, *, context: str) -> None:
    if not isinstance(evidence_refs, list) or not evidence_refs:
        raise DatasetValidationError(f'{context} requires at least one evidence reference')
    for reference in evidence_refs:
        _validate_evidence_reference_payload(reference, context=context)


PROVENANCE_REQUIRED_FIELDS = (
    'graph_version',
    'scenario_snapshot_id',
    'model_id',
    'prompt_version',
    'generator_version',
    'schema_version',
)


def _validate_provenance_fields(payload: Any, *, context: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise DatasetValidationError(f'{context}: provenance must be an object')
    for field in PROVENANCE_REQUIRED_FIELDS:
        if not _is_nonblank(payload.get(field)):
            raise DatasetValidationError(f'{context}: provenance {field} must not be blank')
    return payload


def _validate_generation_stages(stages: Any, *, context: str) -> None:
    if not isinstance(stages, Mapping):
        raise DatasetValidationError(
            f'{context}: provenance generation_stages must encode an object'
        )
    if not _valid_generation_stage_names(stages):
        raise DatasetValidationError(
            f'{context}: provenance generation_stages must include question and answer'
        )
    for stage in stages.values():
        if (
            not isinstance(stage, Mapping)
            or not _is_nonblank(stage.get('model_id'))
            or not _is_nonblank(stage.get('prompt_version'))
        ):
            raise DatasetValidationError(
                f'{context}: provenance generation stages require model_id and prompt_version'
            )
        if 'parameters' in stage and not isinstance(stage.get('parameters'), Mapping):
            raise DatasetValidationError(
                f'{context}: provenance generation stage parameters must be an object'
            )


def _validate_provenance_mapping(payload: Any, *, context: str) -> None:
    provenance = _validate_provenance_fields(payload, context=context)
    stages_json = provenance.get('generation_stages_json')
    if not isinstance(stages_json, str):
        raise DatasetValidationError(f'{context}: provenance generation_stages_json is required')
    try:
        stages = _strict_json_loads(stages_json)
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(
            f'{context}: provenance generation_stages_json is not valid JSON'
        ) from exc
    except _DuplicateJsonKeyError as exc:
        raise DatasetValidationError(
            f'{context}: provenance generation_stages_json has duplicate JSON keys: {exc}'
        ) from exc
    except _NonFiniteJsonNumberError as exc:
        raise DatasetValidationError(
            f'{context}: provenance generation_stages_json contains a {exc}'
        ) from exc
    except DatasetValidationError:
        raise
    except ValueError as exc:
        raise DatasetValidationError(
            f'{context}: provenance generation_stages_json is not valid JSON'
        ) from exc
    _validate_generation_stages(stages, context=context)


def _validate_jsonl_provenance_mapping(payload: Any, *, context: str) -> None:
    provenance = _validate_provenance_fields(payload, context=context)
    if 'generation_stages' not in provenance:
        raise DatasetValidationError(f'{context}: provenance generation_stages is required')
    _validate_generation_stages(provenance.get('generation_stages'), context=context)


def _validate_jsonl_metadata(
    metadata: Mapping[str, Any],
    *,
    context: str,
    require_approved: bool,
    seen_sample_ids: set[str],
) -> None:
    _validate_export_status(
        metadata.get('status'),
        require_approved=require_approved,
        context=context,
    )
    _validate_record_sample_id(metadata, context=context, seen_sample_ids=seen_sample_ids)
    if not isinstance(metadata.get('include_think'), bool):
        raise DatasetValidationError(f'{context}: metadata.include_think must be a boolean')
    _validate_evidence_refs(metadata.get('evidence_refs'), context=context)
    _validate_jsonl_provenance_mapping(metadata.get('provenance'), context=context)


def _validate_think_output(
    text: str,
    *,
    include_think: bool,
    context: str,
    field: str,
) -> None:
    """Check one rendered text field against the ``include_think`` policy.

    A writer emits either the plain answer or exactly one leading
    ``think`` block followed by the answer, and its reserved boundaries are
    matched across case and inner whitespace here. Text without any boundary
    stays valid under both policies: ``include_think=True`` does not require a
    block because the think property itself is optional, so historical
    artifacts without one remain readable. A block under
    ``include_think=False`` is the direct flag/structure mismatch, and a block
    that is not one leading open/close pair is ambiguous on readback.
    """

    markers = list(_THINK_MARKER_PATTERN.finditer(text))
    if not markers:
        return
    if not include_think:
        raise DatasetValidationError(
            f'{context}: {field} contains a think boundary but metadata.include_think is false'
        )
    if (
        len(markers) != 2
        or markers[0].start() != 0
        or _THINK_OPEN_PATTERN.fullmatch(markers[0].group()) is None
        or _THINK_CLOSE_PATTERN.fullmatch(markers[1].group()) is None
    ):
        raise DatasetValidationError(
            f'{context}: {field} must contain at most one leading think block'
        )


def _validate_export_status(value: Any, *, require_approved: bool, context: str) -> DatasetStatus:
    valid_statuses = {status.value for status in DatasetStatus}
    if value not in valid_statuses:
        raise DatasetValidationError(f'{context} has invalid status {value!r}')
    status = DatasetStatus(value)
    if require_approved and status is not DatasetStatus.APPROVED:
        raise DatasetValidationError(f'{context} must have approved status, got {status.value}')
    return status


def _validate_record_sample_id(
    metadata: Mapping[str, Any],
    *,
    context: str,
    seen_sample_ids: set[str],
) -> str:
    sample_id = metadata.get('sample_id')
    if not _is_nonblank(sample_id):
        raise DatasetValidationError(f'{context} metadata.sample_id must not be blank')
    if sample_id in seen_sample_ids:
        raise DatasetValidationError(f'{context}: sample_id values must be unique within an export')
    seen_sample_ids.add(sample_id)
    return sample_id


DPO_PREFERENCE_SOURCE = 'teacher_scored_candidates_human_selected'
GRPO_REWARD_STATUS_VALID = 'valid'
GRPO_REWARD_STATUS_MISSING = 'missing'
GRPO_REWARD_STATUS_INVALID = 'invalid'
GRPO_REWARD_STATUS_FAILED = 'failed'
GRPO_REWARD_STATUSES = frozenset(
    {
        GRPO_REWARD_STATUS_VALID,
        GRPO_REWARD_STATUS_MISSING,
        GRPO_REWARD_STATUS_INVALID,
        GRPO_REWARD_STATUS_FAILED,
    }
)
GRPO_ABSENT_REWARD_STATUSES = GRPO_REWARD_STATUSES - {GRPO_REWARD_STATUS_VALID}
TEACHER_SCORING_REQUIRED_FIELDS = (
    'actor',
    'model_id',
    'prompt_version',
    'rubric_version',
    'evidence_sha256',
    'scored_at',
)
DPO_REVIEW_METADATA_KEYS = (
    'preference_source',
    'chosen_completion_id',
    'rejected_completion_id',
    'preference_reviewer',
    'preference_decided_at',
    'preference_reason',
)


def _validate_dpo_review_metadata(metadata: Mapping[str, Any], *, context: str) -> tuple[str, str]:
    missing = [key for key in DPO_REVIEW_METADATA_KEYS if not _is_nonblank(metadata.get(key))]
    if missing:
        raise DatasetValidationError(
            f'{context}: DPO human review metadata requires {", ".join(missing)}'
        )
    if metadata['preference_source'] != DPO_PREFERENCE_SOURCE:
        raise DatasetValidationError(
            f'{context}: DPO preference_source must be {DPO_PREFERENCE_SOURCE}; '
            'preference review provenance is required'
        )
    chosen_id = metadata['chosen_completion_id']
    rejected_id = metadata['rejected_completion_id']
    if chosen_id == rejected_id:
        raise DatasetValidationError(
            f'{context}: DPO chosen and rejected completion identifiers must be distinct'
        )
    return chosen_id, rejected_id


def validate_teacher_scoring_provenance(
    value: Any,
    *,
    rubric_version: str,
    context: str,
    label: str = 'teacher_scoring',
    expected_model_id: str | None = None,
    string_map: bool = False,
) -> dict[str, Any]:
    """Validate teacher-scoring provenance and optionally normalize it for Arrow maps."""

    if not isinstance(value, Mapping):
        raise DatasetValidationError(f'{context}: {label} metadata is required')
    normalized: dict[str, Any] = {}
    for key, item in value.items():
        if string_map and (not isinstance(key, str) or not isinstance(item, str)):
            raise DatasetValidationError(
                f'{context}: {label} entries must be string key/value pairs'
            )
        normalized[key] = item
    for field in TEACHER_SCORING_REQUIRED_FIELDS:
        if not _is_nonblank(normalized.get(field)):
            raise DatasetValidationError(f'{context}: {label} metadata requires {field}')
    if normalized['rubric_version'] != rubric_version:
        raise DatasetValidationError(
            f'{context}: {label} rubric_version must match the sample rubric'
        )
    if expected_model_id is not None and normalized['model_id'] != expected_model_id:
        raise DatasetValidationError(
            f'{context}: {label} model_id must match the reward model version'
        )
    if string_map:
        return {key: str(item) for key, item in normalized.items()}
    return normalized


def _validate_teacher_scoring_metadata(
    metadata: Mapping[str, Any],
    *,
    rubric_version: str,
    context: str,
) -> dict[str, Any]:
    return validate_teacher_scoring_provenance(
        metadata.get('teacher_scoring'),
        rubric_version=rubric_version,
        context=context,
        label='DPO teacher_scoring',
    )


def _require_schema_metadata(
    record: dict[str, Any], *, schema_versions: tuple[str, ...], index: int
) -> dict[str, Any]:
    metadata = record.get('metadata')
    if not isinstance(metadata, dict) or metadata.get('schema_version') not in schema_versions:
        expected = ' or '.join(schema_versions)
        raise DatasetValidationError(f'record {index} metadata.schema_version must be {expected}')
    return metadata


def _metadata_labels_multi_turn(metadata: Mapping[str, Any]) -> bool:
    """Return whether record metadata identifies a versioned multi-turn record."""

    return (
        metadata.get('schema_version')
        in {ALPACA_MULTI_TURN_SCHEMA_VERSION, SHAREGPT_MULTI_TURN_SCHEMA_VERSION}
        or 'conversation' in metadata
        or 'conversation_schema_version' in metadata
        or metadata.get('output_mode') == ConversationMode.MULTI_TURN.value
    )


def _is_alpaca_multi_turn_record(record: Mapping[str, Any]) -> bool:
    """Route multi-turn Alpaca records to their versioned validator.

    Legacy single-turn artifacts keep their existing validation path and error
    wording. A record that declares the multi-turn schema, embeds the canonical
    conversation, or labels itself multi-turn is validated strictly as
    multi-turn (including malformed or unknown schema versions).
    """

    metadata = record.get('metadata')
    return isinstance(metadata, Mapping) and _metadata_labels_multi_turn(metadata)


def read_alpaca_jsonl(
    content: bytes | str, *, require_approved: bool = True
) -> list[dict[str, Any]]:
    """Read and validate Alpaca single-turn or multi-turn JSONL.

    The reader remains backward compatible with ``alpaca.single-turn.v4`` and
    historical ``alpaca.single-turn.v3`` artifacts. Records carrying the
    versioned ``alpaca.multi-turn.v1`` schema are validated together with their
    deterministic prior-message input projection and embedded canonical
    ``conversation.multi-turn.v1`` payload.
    """

    records = _read_jsonl(content, format_name='Alpaca')
    required = {'instruction', 'input', 'output', 'metadata'}
    seen_sample_ids: set[str] = set()
    for index, record in enumerate(records, start=1):
        if not required <= record.keys():
            raise DatasetValidationError(f'Alpaca record {index} is missing required fields')
        if set(record) - required:
            raise DatasetValidationError(f'Alpaca record {index} contains unexpected fields')
        if _is_alpaca_multi_turn_record(record):
            _validate_alpaca_multi_turn_record(
                record,
                index=index,
                require_approved=require_approved,
                seen_sample_ids=seen_sample_ids,
            )
            continue
        if any(not isinstance(record[field], str) for field in ('instruction', 'input', 'output')):
            raise DatasetValidationError(f'Alpaca record {index} text fields must be strings')
        if not record['instruction'].strip() and not record['input'].strip():
            raise DatasetValidationError(
                f'Alpaca record {index} must contain a non-empty instruction or input'
            )
        if not record['output'].strip():
            raise DatasetValidationError(f'Alpaca record {index} output must not be empty')
        metadata = _require_schema_metadata(
            record, schema_versions=SftAlpacaExporter.readable_schema_versions, index=index
        )
        _validate_jsonl_metadata(
            metadata,
            context=f'Alpaca record {index}',
            require_approved=require_approved,
            seen_sample_ids=seen_sample_ids,
        )
        _validate_think_output(
            record['output'],
            include_think=metadata['include_think'],
            context=f'Alpaca record {index}',
            field='output',
        )
    return records


def _is_sharegpt_multi_turn_record(record: Mapping[str, Any]) -> bool:
    """Route multi-turn ShareGPT records to their versioned validator.

    Legacy single-turn artifacts keep their existing validation path and error
    wording. A record that declares the multi-turn schema, embeds the canonical
    conversation, or labels itself multi-turn is validated strictly as
    multi-turn (including malformed or unknown schema versions).
    """

    metadata = record.get('metadata')
    if not isinstance(metadata, Mapping):
        return False
    return (
        metadata.get('schema_version') == SHAREGPT_MULTI_TURN_SCHEMA_VERSION
        or 'conversation' in metadata
        or metadata.get('output_mode') == ConversationMode.MULTI_TURN.value
    )


def read_sharegpt_jsonl(
    content: bytes | str, *, require_approved: bool = True
) -> list[dict[str, Any]]:
    """Read and validate ShareGPT single-turn or multi-turn JSONL.

    The reader remains backward compatible with ``sharegpt.single-turn.v4`` and
    historical ``sharegpt.single-turn.v3`` artifacts. Records carrying the
    versioned ``sharegpt.multi-turn.v1`` schema are validated together with
    their embedded canonical ``conversation.multi-turn.v1`` payload.
    """

    records = _read_jsonl(content, format_name='ShareGPT')
    required = {'conversations', 'metadata'}
    seen_sample_ids: set[str] = set()
    for index, record in enumerate(records, start=1):
        if not required <= record.keys():
            raise DatasetValidationError(f'ShareGPT record {index} is missing required fields')
        if set(record) - required:
            raise DatasetValidationError(f'ShareGPT record {index} contains unexpected fields')
        if _is_sharegpt_multi_turn_record(record):
            _validate_sharegpt_multi_turn_record(
                record,
                index=index,
                require_approved=require_approved,
                seen_sample_ids=seen_sample_ids,
            )
            continue
        conversations = record.get('conversations')
        if not isinstance(conversations, list) or len(conversations) not in (2, 3):
            raise DatasetValidationError(
                f'ShareGPT record {index} must contain a system, human and gpt turn sequence'
            )
        expected = ['human', 'gpt'] if len(conversations) == 2 else ['system', 'human', 'gpt']
        actual: list[str] = []
        for message in conversations:
            if not isinstance(message, dict) or not isinstance(message.get('from'), str):
                raise DatasetValidationError(f'ShareGPT record {index} has an invalid message')
            if not isinstance(message.get('value'), str) or not message['value'].strip():
                raise DatasetValidationError(f'ShareGPT record {index} message value is empty')
            actual.append(message['from'])
        if actual != expected:
            raise DatasetValidationError(
                f'ShareGPT record {index} turns must be {expected}, got {actual}'
            )
        metadata = _require_schema_metadata(
            record, schema_versions=SftShareGptExporter.readable_schema_versions, index=index
        )
        _validate_jsonl_metadata(
            metadata,
            context=f'ShareGPT record {index}',
            require_approved=require_approved,
            seen_sample_ids=seen_sample_ids,
        )
        _validate_think_output(
            conversations[-1]['value'],
            include_think=metadata['include_think'],
            context=f'ShareGPT record {index}',
            field='gpt message',
        )
    return records


def read_dpo_jsonl(content: bytes | str, *, require_approved: bool = True) -> list[dict[str, Any]]:
    """Read and validate DPO preference JSONL exported by this package."""

    records = _read_jsonl(content, format_name='DPO')
    required = {'prompt', 'chosen', 'rejected', 'metadata'}
    seen_sample_ids: set[str] = set()
    for index, record in enumerate(records, start=1):
        context = f'DPO record {index}'
        if not required <= record.keys():
            raise DatasetValidationError(f'DPO record {index} is missing required fields')
        if set(record) - required - {'system'}:
            raise DatasetValidationError(f'DPO record {index} contains unexpected fields')
        text_fields = required - {'metadata'}
        if any(
            not isinstance(record[field], str) or not record[field].strip() for field in text_fields
        ):
            raise DatasetValidationError(
                f'DPO record {index} text fields must be non-empty strings'
            )
        system = record.get('system')
        if system is not None and not isinstance(system, str):
            raise DatasetValidationError(f'{context} system must be a string or null')
        metadata = _require_schema_metadata(
            record, schema_versions=DpoExporter.readable_schema_versions, index=index
        )
        if isinstance(system, str) and not system.strip():
            if metadata['schema_version'] in DpoExporter.legacy_schema_versions:
                record['system'] = None
            else:
                raise DatasetValidationError(f'{context} system must not be blank')
        if record['chosen'] == record['rejected']:
            raise DatasetValidationError(f'DPO record {index} chosen and rejected must differ')
        _validate_jsonl_metadata(
            metadata,
            context=context,
            require_approved=require_approved,
            seen_sample_ids=seen_sample_ids,
        )
        for field in ('chosen', 'rejected'):
            _validate_think_output(
                record[field],
                include_think=metadata['include_think'],
                context=context,
                field=field,
            )
        chosen_id, rejected_id = _validate_dpo_review_metadata(metadata, context=context)
        rubric_payload = metadata.get('rubric')
        if not isinstance(rubric_payload, Mapping):
            raise DatasetValidationError(f'{context} metadata.rubric is required')
        _, normalized_weights = _validate_rubric_mapping(rubric_payload, context=context)
        _validate_teacher_scoring_metadata(
            metadata,
            rubric_version=rubric_payload['version'],
            context=context,
        )
        reward_entries = metadata.get('rewards')
        if not isinstance(reward_entries, list) or not reward_entries:
            raise DatasetValidationError(f'{context} metadata.rewards are required')
        reward_ids: set[str] = set()
        for entry in reward_entries:
            if not isinstance(entry, Mapping):
                raise DatasetValidationError(f'{context} metadata.rewards entries must be objects')
            completion_id = entry.get('completion_id')
            if not _is_nonblank(completion_id):
                raise DatasetValidationError(f'{context}: completion_id values must not be blank')
            if completion_id in reward_ids:
                raise DatasetValidationError(f'{context}: completion_id values must be unique')
            reward_ids.add(completion_id)
            _validate_reward_mapping(
                {
                    'total': entry.get('total'),
                    'dimensions': entry.get('dimensions'),
                    'rationale': entry.get('rationale'),
                    'reward_model_version': entry.get('reward_model_version'),
                },
                expected_weights=normalized_weights,
                context=f'{context} completion {completion_id}',
            )
        if chosen_id not in reward_ids or rejected_id not in reward_ids:
            raise DatasetValidationError(
                f'{context}: DPO preference completion identifiers must identify scored rewards'
            )
    return records


def _validate_grpo_row(
    row: Mapping[str, Any],
    *,
    index: int,
    require_approved: bool,
    seen_sample_ids: set[str],
    schema_version: str | None = None,
) -> None:
    context = f'GRPO record {index}'
    if schema_version is None:
        schema_version = GrpoExporter.schema_version
    is_v9 = schema_version == 'grpo.parquet.v9'
    _validate_export_status(row.get('status'), require_approved=require_approved, context=context)
    review_reason = row.get('review_reason')
    if review_reason is not None and not _is_nonblank(review_reason):
        raise DatasetValidationError(f'{context} review_reason must not be blank')
    sample_id = row.get('sample_id')
    if not _is_nonblank(sample_id):
        raise DatasetValidationError(f'{context} sample_id must not be blank')
    if sample_id in seen_sample_ids:
        raise DatasetValidationError(f'{context}: sample_id values must be unique within an export')
    seen_sample_ids.add(sample_id)
    if not _is_nonblank(row.get('prompt')):
        raise DatasetValidationError(f'{context} prompt must not be blank')
    for field in ('scenario_id', 'scenario_version'):
        if not _is_nonblank(row.get(field)):
            raise DatasetValidationError(f'{context} {field} must not be blank')
    rubric_payload = row.get('rubric')
    if not isinstance(rubric_payload, Mapping):
        raise DatasetValidationError(f'{context} requires rubric')
    _, normalized_weights = _validate_rubric_mapping(rubric_payload, context=context)
    rubric_id: Any = None
    rubric_hash: Any = None
    if is_v9:
        rubric_id = rubric_payload.get('rubric_id')
        rubric_hash = rubric_payload.get('rubric_hash')
        if not _is_nonblank(rubric_id):
            raise DatasetValidationError(f'{context}: rubric_id must not be blank')
        if not _is_nonblank(rubric_hash):
            raise DatasetValidationError(f'{context}: rubric_hash must not be blank')
        expected_rubric_hash = grpo_rubric_hash(rubric_payload)
        if rubric_hash != expected_rubric_hash:
            raise DatasetValidationError(f'{context}: rubric_hash must match the rubric')
    completions = row.get('completions')
    if not isinstance(completions, list) or not completions:
        raise DatasetValidationError(f'{context} requires completions')
    seen_completion_ids: set[str] = set()
    for completion in completions:
        if not isinstance(completion, Mapping):
            raise DatasetValidationError(f'{context} completions must be objects')
        completion_id = completion.get('completion_id')
        if not _is_nonblank(completion_id):
            raise DatasetValidationError(f'{context}: completion_id values must not be blank')
        if completion_id in seen_completion_ids:
            raise DatasetValidationError(f'{context}: completion_id values must be unique')
        seen_completion_ids.add(completion_id)
        if not _is_nonblank(completion.get('text')):
            raise DatasetValidationError(f'{context} completion text must not be blank')
        completion_context = f'{context} completion {completion_id}'
        reward_status: Any = None
        if is_v9:
            reward_status = completion.get('reward_status')
            if not _is_nonblank(reward_status):
                raise DatasetValidationError(f'{context}: reward_status must not be blank')
            if reward_status not in GRPO_REWARD_STATUSES:
                raise DatasetValidationError(
                    f'{context}: reward_status must be valid, invalid, failed, or missing'
                )
        reward_payload = completion.get('reward')
        if reward_payload is None:
            if not is_v9:
                raise DatasetValidationError(f'{context} completion reward is required')
            if reward_status == GRPO_REWARD_STATUS_VALID:
                raise DatasetValidationError(
                    f'{completion_context}: reward_status valid requires a reward'
                )
            continue
        if not isinstance(reward_payload, Mapping):
            raise DatasetValidationError(f'{context} completion reward is required')
        if is_v9 and reward_status != GRPO_REWARD_STATUS_VALID:
            raise DatasetValidationError(
                f'{completion_context}: a present reward requires reward_status valid'
            )
        _validate_reward_mapping(
            reward_payload,
            expected_weights=normalized_weights,
            context=completion_context,
        )
        if is_v9:
            reward_completion_id = reward_payload.get('completion_id')
            if not _is_nonblank(reward_completion_id) or reward_completion_id != completion_id:
                raise DatasetValidationError(
                    f'{completion_context}: reward completion_id must match the completion'
                )
            reward_prompt = reward_payload.get('prompt')
            if not _is_nonblank(reward_prompt) or reward_prompt != row.get('prompt'):
                raise DatasetValidationError(
                    f'{completion_context}: reward prompt must match the record prompt'
                )
            reward_prompt_id = reward_payload.get('prompt_id')
            if not _is_nonblank(reward_prompt_id) or reward_prompt_id != sample_id:
                raise DatasetValidationError(
                    f'{completion_context}: reward prompt_id must match the record sample_id'
                )
            reward_rubric_id = reward_payload.get('rubric_id')
            if not _is_nonblank(reward_rubric_id) or reward_rubric_id != rubric_id:
                raise DatasetValidationError(
                    f'{completion_context}: reward rubric_id must match the record rubric'
                )
            reward_rubric_version = reward_payload.get('rubric_version')
            if not _is_nonblank(
                reward_rubric_version
            ) or reward_rubric_version != rubric_payload.get('version'):
                raise DatasetValidationError(
                    f'{completion_context}: reward rubric_version must match the record rubric'
                )
            reward_rubric_hash = reward_payload.get('rubric_hash')
            if not _is_nonblank(reward_rubric_hash) or reward_rubric_hash != rubric_hash:
                raise DatasetValidationError(
                    f'{completion_context}: reward rubric_hash must match the record rubric'
                )
            if reward_payload.get('status') != GRPO_REWARD_STATUS_VALID:
                raise DatasetValidationError(
                    f'{completion_context}: a present reward requires status valid'
                )
            raw_teacher_scoring = reward_payload.get('teacher_scoring')
            if raw_teacher_scoring is None:
                raise DatasetValidationError(
                    f'{completion_context}: reward teacher_scoring metadata is required'
                )
            teacher_scoring_payload = _mapping_from(
                raw_teacher_scoring,
                label=f'{completion_context}: reward teacher_scoring',
            )
            normalized_teacher_scoring = validate_teacher_scoring_provenance(
                teacher_scoring_payload,
                rubric_version=rubric_payload.get('version'),
                context=completion_context,
                label='reward teacher_scoring',
                expected_model_id=reward_payload.get('reward_model_version'),
                string_map=True,
            )
            if isinstance(reward_payload, dict):
                reward_payload['teacher_scoring'] = normalized_teacher_scoring
    _validate_evidence_refs(row.get('evidence_refs'), context=context)
    _validate_provenance_mapping(row.get('provenance'), context=context)


def read_grpo_parquet(content: bytes, *, require_approved: bool = True) -> list[dict[str, Any]]:
    """Read and validate the typed GRPO Parquet export."""

    try:
        import pyarrow as pa  # pyright: ignore[reportMissingImports]
        import pyarrow.parquet as parquet  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise RuntimeError(
            'GRPO Parquet validation requires the optional pyarrow dependency'
        ) from exc
    if len(content) > DATASET_MAX_INPUT_BYTES:
        raise DatasetValidationError(
            f'GRPO export exceeds the allowed input size of {DATASET_MAX_INPUT_BYTES} bytes'
        )
    try:
        parquet_file = parquet.ParquetFile(BytesIO(content))
    except Exception as exc:
        raise DatasetValidationError('GRPO export is not a readable Parquet file') from exc
    metadata = parquet_file.metadata
    # The footer is attacker-controlled input, so every declared size that can
    # drive the upcoming read is checked before ``ParquetFile.read()``. A row
    # group aggregate can understate a column chunk, so each group counts as
    # the larger of its aggregate and the sum of its column chunks. Compressed
    # bytes are already bounded by the input check above.
    declared_bytes = 0
    for group_index in range(metadata.num_row_groups):
        row_group = metadata.row_group(group_index)
        column_bytes = 0
        for column_index in range(row_group.num_columns):
            column_bytes += row_group.column(column_index).total_uncompressed_size
        declared_bytes += max(row_group.total_byte_size, column_bytes)
        if declared_bytes > DATASET_MAX_MATERIALIZED_BYTES:
            raise DatasetValidationError(
                'GRPO export exceeds the allowed materialized size of '
                f'{DATASET_MAX_MATERIALIZED_BYTES} bytes'
            )
    schema = parquet_file.schema_arrow
    actual_schema_version = (schema.metadata or {}).get(b'schema_version')
    schema_version = (
        actual_schema_version.decode('ascii', errors='replace')
        if actual_schema_version is not None
        else None
    )
    if schema_version not in GrpoExporter.readable_schema_versions:
        raise DatasetValidationError(
            f'GRPO export schema does not match {GrpoExporter.schema_version} '
            'or a supported historical schema version'
        )
    expected_schema = GrpoExporter.arrow_schema(pa, schema_version=schema_version)
    if not schema.equals(expected_schema):
        raise DatasetValidationError(
            f'GRPO export schema does not match {GrpoExporter.schema_version} '
            'or a supported historical schema version'
        )
    try:
        table = parquet_file.read()
    except Exception as exc:
        raise DatasetValidationError('GRPO export is not a readable Parquet file') from exc
    # The footer is advisory and PyArrow also sizes pages from headers inside
    # the column data while reading: a crafted file can declare larger page
    # buffers there than the footer does. Re-check the materialized Arrow
    # buffers before converting them into Python rows; this rejects the result
    # but cannot undo the allocation ``read()`` already made.
    if table.nbytes > DATASET_MAX_MATERIALIZED_BYTES:
        raise DatasetValidationError(
            'GRPO export exceeds the allowed materialized size of '
            f'{DATASET_MAX_MATERIALIZED_BYTES} bytes'
        )
    rows = table.to_pylist()
    if not rows:
        raise DatasetValidationError('GRPO export must contain at least one record')
    _validate_utf8_text(rows, context='GRPO export')
    seen_sample_ids: set[str] = set()
    for index, row in enumerate(rows, start=1):
        _validate_grpo_row(
            row,
            index=index,
            require_approved=require_approved,
            seen_sample_ids=seen_sample_ids,
            schema_version=schema_version,
        )
    return rows


def validate_export_content(format_name: str, content: bytes) -> None:
    """Validate serialized content using the corresponding target-format reader."""

    if format_name == 'alpaca':
        read_alpaca_jsonl(content)
    elif format_name == 'sharegpt':
        read_sharegpt_jsonl(content)
    elif format_name == 'grpo':
        read_grpo_parquet(content)
    elif format_name == 'dpo':
        read_dpo_jsonl(content)
    elif format_name == 'llamafactory_sft':
        read_llamafactory_sft_zip(content)
    elif format_name == 'llamafactory_dpo':
        read_llamafactory_dpo_zip(content)
    else:
        raise DatasetValidationError(f'unsupported dataset export format: {format_name}')


# Per-sample resource bounds for the dataset export working set.
#
# These bounds are enforced at the export boundary by
# ``validate_export_sample_limits`` (and by the stored payload cap on writes),
# not by the stored DTOs themselves: samples persisted before the bounds existed
# remain readable for history and review, while one selected export sample
# cannot grow without limit even when the caller controls its text, completion,
# evidence, or provenance payloads. The numbers are chosen from the surrounding
# contracts:
#
# - Text fields: review preference fields and scoring candidate answers are
#   already capped at 50,000 characters by ``request_limits``; 1 MiB leaves
#   ample headroom for generated answers while bounding every
#   ``_require_marker_free`` scan and join.
# - Completions: teacher scoring accepts at most 20 candidates of 50,000
#   characters each; 32 completions of 50,000 characters keeps headroom
#   without allowing an unbounded candidate list.
# - Evidence: ordinary samples carry a handful of references; 256 references
#   of at most 64 KiB each bound the list at roughly 16 MiB.
# - Metadata and provenance: 1 MiB each matches the largest request JSON maps
#   (256 KiB) with headroom for stored workflow and stage snapshots.
# - Stored payload: 8 MiB is 128 times the 64 KiB average implied by the
#   64 MiB artifact cap spread over 1,000 samples, so it only rejects
#   pathological samples while bounding every hydrated row.
MAX_SAMPLE_TEXT_CHARS = 1024 * 1024
MAX_SAMPLE_COMPLETION_COUNT = 32
MAX_SAMPLE_COMPLETION_TEXT_CHARS = 50_000
MAX_SAMPLE_EVIDENCE_COUNT = 256
MAX_SAMPLE_EVIDENCE_REF_BYTES = 64 * 1024
MAX_SAMPLE_COVERAGE_UNIT_COUNT = 256
MAX_SAMPLE_COVERAGE_UNIT_CHARS = 500
MAX_SAMPLE_METADATA_BYTES = 1024 * 1024
MAX_SAMPLE_PROVENANCE_BYTES = 1024 * 1024
MAX_SAMPLE_RUBRIC_BYTES = 256 * 1024
MAX_STORED_SAMPLE_PAYLOAD_BYTES = 8 * 1024 * 1024


class DatasetStatus(StrEnum):
    DRAFT = 'draft'
    NEEDS_REVIEW = 'needs_review'
    APPROVED = 'approved'
    REJECTED = 'rejected'


class GenerationStageProvenance(BaseModel):
    model_config = ConfigDict(extra='forbid')

    model_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)


CONVERSATION_SCHEMA_VERSION = 'conversation.multi-turn.v1'
ALPACA_MULTI_TURN_SCHEMA_VERSION = 'alpaca.multi-turn.v1'
SHAREGPT_MULTI_TURN_SCHEMA_VERSION = 'sharegpt.multi-turn.v1'
MULTI_TURN_SAMPLE_SCHEMA_VERSION = 'dataset.sample.v3'
MULTI_TURN_STEP_SCHEMA_VERSION = 'multi-turn-step.v1'
MAX_CONVERSATION_TURNS = 64
MAX_CONVERSATION_TOOLS = 32
MAX_CONVERSATION_STEPS = 16
MAX_CONVERSATION_TOOL_CALLS = 32
MAX_TOOL_CALLS_PER_TURN = 16
MAX_TOOL_CALL_ARGUMENTS_BYTES = 64 * 1024
MAX_SIMULATED_TOOL_RESPONSE_BYTES = 64 * 1024
MAX_MULTI_TURN_CONFIG_BYTES = 256 * 1024
MAX_MULTI_TURN_STEP_SYSTEM_CONTENT_CHARS = 50_000


class ConversationMode(StrEnum):
    SINGLE_TURN = 'single_turn'
    MULTI_TURN = 'multi_turn'


class ConversationTurnRole(StrEnum):
    SYSTEM = 'system'
    USER = 'user'
    ASSISTANT = 'assistant'
    TOOL = 'tool'


class ToolResultSourceKind(StrEnum):
    USER_PROVIDED = 'user_provided'
    CONTROLLED_SIMULATION = 'controlled_simulation'
    APPROVED_READ_ONLY = 'approved_read_only'


class MultiTurnStepKind(StrEnum):
    SYSTEM = 'system'
    ASSISTANT = 'assistant'
    TOOL_CALL = 'tool_call'


class AvailableContext(StrEnum):
    QUESTION = 'question'
    SCENARIO = 'scenario'
    EVIDENCE = 'evidence'
    HISTORY = 'history'
    TOOL_RESULTS = 'tool_results'


def _require_nonblank(value: str, *, field: str) -> str:
    if not value.strip():
        raise ValueError(f'{field} must not be blank')
    return value


def _require_unique_nonblank_items(values: list[str], *, field: str) -> list[str]:
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f'{field} items must not be blank')
    if len(set(values)) != len(values):
        raise ValueError(f'{field} must not contain duplicates')
    return values


class ToolResultSource(BaseModel):
    """Where a simulated tool response came from; the app never executes tools."""

    model_config = ConfigDict(extra='forbid')

    kind: ToolResultSourceKind
    source_ref: str = Field(min_length=1, max_length=500)
    note: str = Field(default='', max_length=2_000)

    @field_validator('source_ref')
    @classmethod
    def validate_source_ref(cls, value: str) -> str:
        return _require_nonblank(value, field='tool result source_ref')


class ConversationToolDefinition(BaseModel):
    """Versioned schema for one tool exposed in a training conversation."""

    model_config = ConfigDict(extra='forbid')

    name: str = Field(min_length=1, max_length=200)
    schema_version: str = Field(min_length=1, max_length=100)
    description: str = Field(default='', max_length=2_000)
    parameters_schema: dict[str, Any]
    response_schema: dict[str, Any]

    @field_validator('name', 'schema_version')
    @classmethod
    def validate_identifiers(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, field=f'tool {info.field_name}')

    @field_validator('parameters_schema', 'response_schema')
    @classmethod
    def validate_schemas(cls, value: dict[str, Any], info: Any) -> dict[str, Any]:
        try:
            validate_tool_schema_definition(value, context=f'tool {info.field_name}')
        except ToolSchemaError as error:
            raise ValueError(str(error)) from error
        return value


class MultiTurnTool(ConversationToolDefinition):
    """Request-level tool declaration with a controlled simulated response."""

    simulated_response: Any
    response_source: ToolResultSource

    @model_validator(mode='after')
    def validate_simulated_response(self) -> MultiTurnTool:
        try:
            validate_tool_payload(
                self.simulated_response,
                self.response_schema,
                context=f'tool {self.name} simulated_response',
            )
            encoded = canonical_json_text(
                self.simulated_response,
                context=f'tool {self.name} simulated_response',
            ).encode('utf-8')
        except ToolSchemaError as error:
            raise ValueError(str(error)) from error
        if len(encoded) > MAX_SIMULATED_TOOL_RESPONSE_BYTES:
            raise ValueError(
                f'tool simulated_response exceeds the allowed size of '
                f'{MAX_SIMULATED_TOOL_RESPONSE_BYTES} bytes'
            )
        return self


class ConversationToolCall(BaseModel):
    """Structured assistant tool call in ordered conversation data."""

    model_config = ConfigDict(extra='forbid')

    tool_call_id: str = Field(min_length=1, max_length=200)
    tool_name: str = Field(min_length=1, max_length=200)
    schema_version: str = Field(min_length=1, max_length=100)
    arguments: dict[str, Any]
    call_index: int = Field(ge=0)
    step_id: str | None = Field(default=None, max_length=200)
    decision_chain_step_ids: list[str] = Field(default_factory=list, max_length=256)

    @field_validator('tool_call_id', 'tool_name', 'schema_version')
    @classmethod
    def validate_identifiers(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, field=f'tool call {info.field_name}')

    @field_validator('step_id')
    @classmethod
    def validate_step_id(cls, value: str | None) -> str | None:
        if value is not None:
            _require_nonblank(value, field='tool call step_id')
        return value

    @field_validator('decision_chain_step_ids')
    @classmethod
    def validate_chain_ids(cls, value: list[str]) -> list[str]:
        return _require_unique_nonblank_items(value, field='tool call decision_chain_step_ids')

    @field_validator('arguments')
    @classmethod
    def validate_arguments(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            encoded = canonical_json_text(value, context='tool call arguments').encode('utf-8')
        except ToolSchemaError as error:
            raise ValueError(str(error)) from error
        if len(encoded) > MAX_TOOL_CALL_ARGUMENTS_BYTES:
            raise ValueError(
                f'tool call arguments exceed the allowed size of '
                f'{MAX_TOOL_CALL_ARGUMENTS_BYTES} bytes'
            )
        return value


class MultiTurnStep(BaseModel):
    """One explicit configured dialogue step in a multi-turn template."""

    model_config = ConfigDict(extra='forbid')

    step_id: str = Field(min_length=1, max_length=200)
    kind: MultiTurnStepKind
    purpose: str = Field(min_length=1, max_length=2_000)
    available_context: list[AvailableContext] = Field(
        default_factory=lambda: [
            AvailableContext.QUESTION,
            AvailableContext.SCENARIO,
            AvailableContext.EVIDENCE,
            AvailableContext.HISTORY,
        ],
        max_length=16,
    )
    evidence_required: bool = True
    allowed_roles: list[ConversationTurnRole] = Field(default_factory=list, max_length=4)
    continue_condition: str = Field(default='step completed', min_length=1, max_length=1_000)
    stop_condition: str = Field(
        default='final assistant answer completes the conversation',
        min_length=1,
        max_length=1_000,
    )
    tool_name: str | None = Field(default=None, max_length=200)
    tool_arguments: dict[str, Any] | None = None
    system_content: str | None = Field(
        default=None, max_length=MAX_MULTI_TURN_STEP_SYSTEM_CONTENT_CHARS
    )
    decision_chain_step_ids: list[str] = Field(default_factory=list, max_length=256)

    @field_validator('step_id', 'purpose', 'continue_condition', 'stop_condition')
    @classmethod
    def validate_text(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, field=f'multi-turn step {info.field_name}')

    @field_validator('available_context')
    @classmethod
    def validate_context(cls, value: list[AvailableContext]) -> list[AvailableContext]:
        if not value:
            raise ValueError('multi-turn step available_context must not be empty')
        if len(set(value)) != len(value):
            raise ValueError('multi-turn step available_context must not contain duplicates')
        return value

    @field_validator('tool_name')
    @classmethod
    def validate_tool_name(cls, value: str | None) -> str | None:
        if value is not None:
            _require_nonblank(value, field='multi-turn step tool_name')
        return value

    @field_validator('decision_chain_step_ids')
    @classmethod
    def validate_chain_ids(cls, value: list[str]) -> list[str]:
        return _require_unique_nonblank_items(
            value, field='multi-turn step decision_chain_step_ids'
        )

    @field_validator('tool_arguments')
    @classmethod
    def validate_tool_arguments(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            try:
                encoded = canonical_json_text(
                    value, context='multi-turn step tool_arguments'
                ).encode('utf-8')
            except ToolSchemaError as error:
                raise ValueError(str(error)) from error
            if len(encoded) > MAX_TOOL_CALL_ARGUMENTS_BYTES:
                raise ValueError(
                    f'multi-turn step tool_arguments exceed the allowed size of '
                    f'{MAX_TOOL_CALL_ARGUMENTS_BYTES} bytes'
                )
        return value

    @model_validator(mode='after')
    def validate_step(self) -> MultiTurnStep:
        expected_roles = {
            MultiTurnStepKind.SYSTEM: [ConversationTurnRole.SYSTEM],
            MultiTurnStepKind.ASSISTANT: [ConversationTurnRole.ASSISTANT],
            MultiTurnStepKind.TOOL_CALL: [
                ConversationTurnRole.ASSISTANT,
                ConversationTurnRole.TOOL,
            ],
        }[self.kind]
        if self.allowed_roles:
            if set(self.allowed_roles) != set(expected_roles):
                raise ValueError(
                    'multi-turn step allowed_roles must match its configured step kind'
                )
            if len(self.allowed_roles) != len(set(self.allowed_roles)):
                raise ValueError('multi-turn step allowed_roles must not contain duplicates')
        else:
            self.allowed_roles = expected_roles

        if self.evidence_required and AvailableContext.EVIDENCE not in self.available_context:
            raise ValueError(
                'multi-turn step with evidence_required must include evidence in available_context'
            )

        if self.kind is MultiTurnStepKind.SYSTEM:
            if not _is_nonblank(self.system_content):
                raise ValueError('system step requires nonblank system_content')
            if self.tool_name is not None or self.tool_arguments is not None:
                raise ValueError('system step must not configure tools')
        elif self.kind is MultiTurnStepKind.ASSISTANT:
            if (
                self.tool_name is not None
                or self.tool_arguments is not None
                or self.system_content is not None
            ):
                raise ValueError('assistant step must not configure tools or system')
        elif self.kind is MultiTurnStepKind.TOOL_CALL:
            if not _is_nonblank(self.tool_name):
                raise ValueError('tool_call step requires tool_name')
            if self.system_content is not None:
                raise ValueError('tool_call step must not configure system content')
        return self


class DatasetConversationTurn(BaseModel):
    """One ordered message in a multi-turn dataset conversation.

    User turns carry the initial question, assistant turns carry optional
    template reasoning plus visible answer or structured tool calls, and
    system/tool turns carry their text in ``content``. Every generated turn keeps its own evidence references,
    generation provenance, configured step link, and decision-chain references
    instead of relying on the sample-level summary alone.
    """

    model_config = ConfigDict(extra='forbid')

    turn_index: int = Field(ge=0)
    turn_id: str = Field(min_length=1, max_length=200)
    role: ConversationTurnRole
    question: str | None = None
    think: str | None = None
    answer: str | None = None
    content: str | None = None
    evidence: list[EvidenceRef] = Field(default_factory=list)
    depends_on: list[int] = Field(default_factory=list)
    think_provenance: GenerationStageProvenance | None = None
    answer_provenance: GenerationStageProvenance | None = None
    step_id: str | None = Field(default=None, max_length=200)
    decision_chain_step_ids: list[str] = Field(default_factory=list, max_length=256)
    tool_calls: list[ConversationToolCall] = Field(
        default_factory=list, max_length=MAX_TOOL_CALLS_PER_TURN
    )
    tool_call_id: str | None = Field(default=None, max_length=200)
    tool_name: str | None = Field(default=None, max_length=200)
    schema_version: str | None = Field(default=None, max_length=100)
    call_index: int | None = Field(default=None, ge=0)
    tool_result_source: ToolResultSource | None = None
    clarification_trigger_id: str | None = Field(default=None, max_length=200)
    clarification: ClarificationTurnContext | None = None
    user_source: UserTurnSource | None = None

    @field_validator('step_id')
    @classmethod
    def validate_step_id(cls, value: str | None) -> str | None:
        if value is not None:
            _require_nonblank(value, field='conversation turn step_id')
        return value

    @field_validator('clarification_trigger_id')
    @classmethod
    def validate_clarification_trigger_id(cls, value: str | None) -> str | None:
        if value is not None:
            _require_nonblank(value, field='conversation turn clarification_trigger_id')
        return value

    @field_validator('decision_chain_step_ids')
    @classmethod
    def validate_chain_ids(cls, value: list[str]) -> list[str]:
        return _require_unique_nonblank_items(
            value, field='conversation turn decision_chain_step_ids'
        )

    @model_validator(mode='after')
    def validate_turn(self) -> DatasetConversationTurn:
        if not self.turn_id.strip():
            raise ValueError('conversation turn id must not be blank')
        if len(self.depends_on) != len(set(self.depends_on)):
            raise ValueError('conversation turn depends_on must not contain duplicates')
        if self.depends_on != sorted(self.depends_on):
            raise ValueError('conversation turn depends_on must be ordered')
        if any(index < 0 or index >= self.turn_index for index in self.depends_on):
            raise ValueError('conversation turn depends_on must reference earlier turns')

        role = self.role
        if role is not ConversationTurnRole.TOOL and any(
            value is not None
            for value in (
                self.tool_call_id,
                self.tool_name,
                self.schema_version,
                self.call_index,
                self.tool_result_source,
            )
        ):
            raise ValueError('only tool turns may include tool result fields')
        if role is not ConversationTurnRole.ASSISTANT and self.tool_calls:
            raise ValueError('only assistant turns may include tool_calls')
        if role not in (ConversationTurnRole.USER, ConversationTurnRole.ASSISTANT) and (
            self.clarification_trigger_id is not None
        ):
            raise ValueError('only assistant or user turns may include clarification_trigger_id')
        if role is not ConversationTurnRole.USER and (
            self.clarification is not None or self.user_source is not None
        ):
            raise ValueError('only user turns may include clarification context or user source')

        if role is ConversationTurnRole.USER:
            if not _is_nonblank(self.question):
                raise ValueError('user turn requires a nonblank question')
            if self.think is not None or self.answer is not None or self.content is not None:
                raise ValueError('user turn must not include think, answer, or content')
            if self.think_provenance is not None or self.answer_provenance is not None:
                raise ValueError('user turn must not include generation provenance')
            clarification_values = (
                self.clarification is not None,
                self.user_source is not None,
                self.clarification_trigger_id is not None,
            )
            if any(clarification_values) and not all(clarification_values):
                raise ValueError(
                    'clarification user turn requires clarification, user_source and '
                    'clarification_trigger_id together'
                )
            if self.clarification is not None and (
                self.clarification.trigger_id != self.clarification_trigger_id
            ):
                raise ValueError(
                    'clarification user turn trigger id must match clarification_trigger_id'
                )
            if self.clarification is not None and self.user_source is not None:
                expected_context_update = clarification_context_update_for(
                    trigger_id=self.clarification.trigger_id,
                    kind=self.clarification.kind,
                    pending_fields=self.clarification.pending_fields,
                    source_kind=self.user_source.kind,
                )
                if self.clarification.context_update != expected_context_update:
                    raise ValueError(
                        'clarification user turn context_update must match its deterministic '
                        'trigger and source'
                    )
        elif role is ConversationTurnRole.ASSISTANT:
            if self.clarification_trigger_id is not None and self.tool_calls:
                raise ValueError('clarification request turn must not include tool_calls')
            if self.tool_calls:
                if self.answer is not None and not self.answer.strip():
                    raise ValueError('assistant turn answer must not be blank when provided')
                if self.answer is None and not self.tool_calls:
                    raise ValueError('assistant turn requires a nonblank answer')
                call_ids = [call.tool_call_id for call in self.tool_calls]
                if len(set(call_ids)) != len(call_ids):
                    raise ValueError('assistant tool_calls ids must be unique within a turn')
                call_indices = [call.call_index for call in self.tool_calls]
                if call_indices != sorted(call_indices) or len(set(call_indices)) != len(
                    call_indices
                ):
                    raise ValueError('assistant tool_calls must be ordered by unique call_index')
                for call in self.tool_calls:
                    if call.step_id != self.step_id:
                        raise ValueError('assistant tool_calls step_id must match the turn step_id')
                    if call.decision_chain_step_ids != self.decision_chain_step_ids:
                        raise ValueError(
                            'assistant tool_calls decision_chain_step_ids must match the turn'
                        )
            elif not _is_nonblank(self.answer):
                raise ValueError('assistant turn requires a nonblank answer')
            if self.question is not None or self.content is not None:
                raise ValueError('assistant turn must not include question or content')
            if self.tool_call_id is not None or self.tool_result_source is not None:
                raise ValueError('assistant turn must not include tool result fields')
            if self.think is not None and not self.think.strip():
                raise ValueError('assistant turn think must not be blank when provided')
            if self.answer_provenance is None:
                raise ValueError('assistant turn requires answer_provenance')
            if (self.think is None) != (self.think_provenance is None):
                raise ValueError('assistant think and think_provenance must be provided together')
        elif role is ConversationTurnRole.SYSTEM:
            if not _is_nonblank(self.content):
                raise ValueError('system turn requires nonblank content')
            if self.question is not None or self.think is not None or self.answer is not None:
                raise ValueError('system turn must only provide content')
            if self.think_provenance is not None or self.answer_provenance is not None:
                raise ValueError('system turn must not include generation provenance')
        else:
            if not _is_nonblank(self.content):
                raise ValueError('tool turn requires nonblank content')
            if len(self.content.encode('utf-8')) > MAX_SIMULATED_TOOL_RESPONSE_BYTES:
                raise ValueError(
                    'tool turn content exceeds the allowed simulated response size of '
                    f'{MAX_SIMULATED_TOOL_RESPONSE_BYTES} bytes'
                )
            if self.question is not None or self.think is not None or self.answer is not None:
                raise ValueError('tool turn must only provide content')
            if self.think_provenance is not None or self.answer_provenance is not None:
                raise ValueError('tool turn must not include model provenance')
            if (
                self.tool_call_id is None
                or self.tool_name is None
                or self.schema_version is None
                or self.call_index is None
                or self.tool_result_source is None
            ):
                raise ValueError('tool turn requires tool call pairing and result source')
            for label, value in (
                ('tool_call_id', self.tool_call_id),
                ('tool_name', self.tool_name),
                ('schema_version', self.schema_version),
            ):
                if not value.strip():
                    raise ValueError(f'tool turn {label} must not be blank')
            if self.tool_calls:
                raise ValueError('tool turn must not include tool_calls')
        return self


class DatasetConversation(BaseModel):
    """Versioned conversation contract carried by a multi-turn dataset sample."""

    model_config = ConfigDict(extra='forbid')

    schema_version: str = Field(default=CONVERSATION_SCHEMA_VERSION, min_length=1)
    conversation_id: str = Field(min_length=1, max_length=200)
    mode: ConversationMode = ConversationMode.MULTI_TURN
    scenario_id: str = Field(min_length=1, max_length=200)
    scenario_version: str = Field(min_length=1, max_length=100)
    scenario_snapshot_id: str = Field(min_length=1, max_length=300)
    graph_scope: str = Field(min_length=1, max_length=200)
    include_think: bool
    clarification_enabled: bool = False
    decision_chain_id: str | None = Field(default=None, max_length=200)
    decision_chain_version: int | None = Field(default=None, ge=1)
    scenario_chain_pair_id: str | None = Field(default=None, max_length=300)
    tools: list[ConversationToolDefinition] = Field(
        default_factory=list, max_length=MAX_CONVERSATION_TOOLS
    )
    steps: list[MultiTurnStep] = Field(default_factory=list, max_length=MAX_CONVERSATION_STEPS)
    turns: list[DatasetConversationTurn] = Field(min_length=2, max_length=MAX_CONVERSATION_TURNS)

    @model_validator(mode='after')
    def validate_conversation(self) -> DatasetConversation:
        if self.schema_version != CONVERSATION_SCHEMA_VERSION:
            raise ValueError(f'conversation schema_version must be {CONVERSATION_SCHEMA_VERSION}')
        if not self.conversation_id.strip():
            raise ValueError('conversation id must not be blank')
        if self.mode is not ConversationMode.MULTI_TURN:
            raise ValueError('conversation mode must be multi_turn')
        for label, value in (
            ('scenario_id', self.scenario_id),
            ('scenario_version', self.scenario_version),
            ('scenario_snapshot_id', self.scenario_snapshot_id),
            ('graph_scope', self.graph_scope),
        ):
            if not value.strip():
                raise ValueError(f'conversation {label} must not be blank')
        expected_snapshot_id = f'{self.scenario_id}:{self.scenario_version}'
        if self.scenario_snapshot_id != expected_snapshot_id:
            raise ValueError('conversation scenario_snapshot_id must match scenario id and version')
        if (self.decision_chain_id is None) != (self.decision_chain_version is None):
            raise ValueError(
                'conversation decision_chain_id and decision_chain_version must be paired'
            )
        if self.decision_chain_id is not None and not self.decision_chain_id.strip():
            raise ValueError('conversation decision_chain_id must not be blank')
        if self.scenario_chain_pair_id is not None and not self.scenario_chain_pair_id.strip():
            raise ValueError('conversation scenario_chain_pair_id must not be blank')

        tool_names = [tool.name for tool in self.tools]
        if len(set(tool_names)) != len(tool_names):
            raise ValueError('conversation tool names must be unique')
        tools_by_name = {tool.name: tool for tool in self.tools}
        step_ids = [step.step_id for step in self.steps]
        if len(set(step_ids)) != len(step_ids):
            raise ValueError('conversation step ids must be unique')
        if self.tools or self.steps:
            try:
                config_size = len(
                    canonical_json_text(
                        {
                            'tools': [tool.model_dump(mode='json') for tool in self.tools],
                            'steps': [step.model_dump(mode='json') for step in self.steps],
                        },
                        context='conversation configuration',
                    ).encode('utf-8')
                )
            except ToolSchemaError as error:
                raise ValueError(str(error)) from error
            if config_size > MAX_MULTI_TURN_CONFIG_BYTES:
                raise ValueError(
                    'conversation tools and steps exceed the allowed configuration size of '
                    f'{MAX_MULTI_TURN_CONFIG_BYTES} bytes'
                )
        step_index_by_id = {step.step_id: index for index, step in enumerate(self.steps)}
        if self.steps:
            system_steps = [step for step in self.steps if step.kind is MultiTurnStepKind.SYSTEM]
            if len(system_steps) > 1 or (
                system_steps and self.steps[0].kind is not MultiTurnStepKind.SYSTEM
            ):
                raise ValueError('configured system step is only allowed once at the start')
            if self.steps[-1].kind is not MultiTurnStepKind.ASSISTANT:
                raise ValueError('configured conversation steps must end with an assistant step')
            for step in self.steps:
                if step.kind is MultiTurnStepKind.TOOL_CALL:
                    if not step.tool_name or step.tool_name not in tools_by_name:
                        raise ValueError(
                            f'configured tool_call step {step.step_id} references unknown tool'
                        )
                    tool = tools_by_name[step.tool_name]
                    if step.tool_arguments is not None:
                        try:
                            validate_tool_payload(
                                step.tool_arguments,
                                tool.parameters_schema,
                                context=f'configured step {step.step_id} tool_arguments',
                            )
                        except ToolSchemaError as error:
                            raise ValueError(str(error)) from error

        seen_ids: set[str] = set()
        for position, turn in enumerate(self.turns):
            if turn.turn_index != position:
                raise ValueError(
                    'conversation turns must be ordered with contiguous turn_index values from 0'
                )
            if turn.turn_id in seen_ids:
                raise ValueError('conversation turn ids must be unique')
            seen_ids.add(turn.turn_id)
            if turn.turn_index == 0 and turn.depends_on:
                raise ValueError('initial conversation turn must not depend on earlier turns')
            if turn.turn_index > 0 and turn.turn_index - 1 not in turn.depends_on:
                raise ValueError('conversation turn must depend on the immediately preceding turn')

        roles = [turn.role for turn in self.turns]
        if roles.count(ConversationTurnRole.SYSTEM) > 1 or (
            ConversationTurnRole.SYSTEM in roles and roles[0] is not ConversationTurnRole.SYSTEM
        ):
            raise ValueError('system turn is only allowed once at the start of a conversation')
        non_system_positions = [
            index for index, role in enumerate(roles) if role is not ConversationTurnRole.SYSTEM
        ]
        if not non_system_positions:
            raise ValueError('conversation requires user and assistant turns')
        first_dialogue_position = non_system_positions[0]
        if roles[first_dialogue_position] is not ConversationTurnRole.USER:
            raise ValueError('conversation must start with a user turn')
        if roles[-1] is not ConversationTurnRole.ASSISTANT:
            raise ValueError('conversation must end with an assistant turn')
        if ConversationTurnRole.ASSISTANT not in roles:
            raise ValueError('conversation requires at least one assistant turn')
        final_turn = self.turns[-1]
        if final_turn.tool_calls or not _is_nonblank(final_turn.answer):
            raise ValueError('conversation must end with a final assistant answer')

        user_positions = [
            index for index, role in enumerate(roles) if role is ConversationTurnRole.USER
        ]
        initial_user_turn = self.turns[first_dialogue_position]
        if (
            initial_user_turn.clarification is not None
            or initial_user_turn.user_source is not None
            or initial_user_turn.clarification_trigger_id is not None
        ):
            raise ValueError('initial user turn must not include clarification metadata')
        if not self.clarification_enabled:
            if len(user_positions) != 1 or user_positions[0] != first_dialogue_position:
                raise ValueError(
                    'extra user turns are not allowed when clarification_enabled is false'
                )
        else:
            for position in user_positions:
                if position == first_dialogue_position:
                    continue
                if position == 0 or roles[position - 1] is not ConversationTurnRole.ASSISTANT:
                    raise ValueError('clarification user turn must follow an assistant turn')
                turn = self.turns[position]
                if (
                    turn.clarification is None
                    or turn.user_source is None
                    or turn.clarification_trigger_id is None
                ):
                    raise ValueError(
                        'clarification user turn requires explicit trigger and source metadata'
                    )
                previous_turn = self.turns[position - 1]
                if (
                    previous_turn.clarification_trigger_id != turn.clarification_trigger_id
                    or previous_turn.clarification_trigger_id != turn.clarification.trigger_id
                ):
                    raise ValueError(
                        'clarification user turn must match the preceding assistant trigger'
                    )
        for position, turn in enumerate(self.turns):
            if turn.role is ConversationTurnRole.ASSISTANT and (
                turn.clarification_trigger_id is not None
            ):
                if position + 1 >= len(self.turns):
                    raise ValueError('clarification request turn must be followed by a user turn')
                next_turn = self.turns[position + 1]
                if (
                    next_turn.role is not ConversationTurnRole.USER
                    or next_turn.clarification is None
                    or next_turn.clarification.trigger_id != turn.clarification_trigger_id
                ):
                    raise ValueError(
                        'clarification request turn must be followed by its matching user turn'
                    )
            if turn.role is ConversationTurnRole.TOOL and (
                position == 0
                or roles[position - 1]
                not in (ConversationTurnRole.ASSISTANT, ConversationTurnRole.TOOL)
            ):
                raise ValueError('tool turn must follow an assistant turn')

        expected_call_index = 0
        seen_call_ids: set[str] = set()
        turn_position = 0
        while turn_position < len(self.turns):
            turn = self.turns[turn_position]
            if turn.role is ConversationTurnRole.TOOL:
                raise ValueError('tool turn must match a preceding assistant tool call')
            if turn.role is not ConversationTurnRole.ASSISTANT or not turn.tool_calls:
                turn_position += 1
                continue
            pending_calls = list(turn.tool_calls)
            result_position = turn_position + 1
            for call in pending_calls:
                if call.call_index != expected_call_index:
                    raise ValueError('tool call order must use contiguous call_index values from 0')
                if call.tool_call_id in seen_call_ids:
                    raise ValueError('tool call ids must be unique across the conversation')
                seen_call_ids.add(call.tool_call_id)
                if result_position >= len(self.turns):
                    raise ValueError('assistant tool call has no matching tool result')
                result = self.turns[result_position]
                if result.role is not ConversationTurnRole.TOOL:
                    raise ValueError('assistant tool call has no matching tool result')
                if (
                    result.tool_call_id != call.tool_call_id
                    or result.tool_name != call.tool_name
                    or result.schema_version != call.schema_version
                    or result.call_index != call.call_index
                ):
                    raise ValueError('tool turn must match its preceding assistant tool call')
                if result.step_id != call.step_id or result.step_id != turn.step_id:
                    raise ValueError(
                        'tool turn step_id must match its preceding assistant tool call'
                    )
                if result.decision_chain_step_ids != call.decision_chain_step_ids:
                    raise ValueError(
                        'tool turn decision_chain_step_ids must match its preceding assistant '
                        'tool call'
                    )
                if self.steps:
                    configured_step = step_index_by_id.get(call.step_id or '')
                    if configured_step is None:
                        raise ValueError(
                            'assistant tool call step_id must reference a configured step'
                        )
                    configured = self.steps[configured_step]
                    if configured.kind is not MultiTurnStepKind.TOOL_CALL:
                        raise ValueError('assistant tool call step must be a tool_call step')
                    if configured.tool_name != call.tool_name:
                        raise ValueError(
                            'assistant tool call tool_name does not match its configured step'
                        )
                    if configured.tool_arguments is not None:
                        try:
                            configured_arguments = canonical_json_text(
                                configured.tool_arguments,
                                context=f'configured step {configured.step_id} tool_arguments',
                            )
                            call_arguments = canonical_json_text(
                                call.arguments,
                                context=f'tool call {call.tool_call_id} arguments',
                            )
                        except ToolSchemaError as error:
                            raise ValueError(str(error)) from error
                        if configured_arguments != call_arguments:
                            raise ValueError(
                                'assistant tool call arguments do not match its configured step'
                            )
                tool = tools_by_name.get(call.tool_name)
                if tool is None:
                    raise ValueError(f'tool call references unknown tool {call.tool_name!r}')
                if tool.schema_version != call.schema_version:
                    raise ValueError('tool call schema_version does not match the declared tool')
                try:
                    validate_tool_payload(
                        call.arguments,
                        tool.parameters_schema,
                        context=f'tool call {call.tool_call_id} arguments',
                    )
                except ToolSchemaError as error:
                    raise ValueError(str(error)) from error
                try:
                    parsed_result = _strict_json_loads(
                        result.content,
                        context=f'tool result {result.tool_call_id}',
                    )
                except (json.JSONDecodeError, DatasetValidationError) as error:
                    raise ValueError(
                        f'tool result {result.tool_call_id} must be valid JSON: {error}'
                    ) from error
                try:
                    validate_tool_payload(
                        parsed_result,
                        tool.response_schema,
                        context=f'tool result {result.tool_call_id}',
                    )
                except ToolSchemaError as error:
                    raise ValueError(str(error)) from error
                expected_call_index += 1
                result_position += 1
            turn_position = result_position

        if self.steps:
            used_steps: set[str] = set()
            previous_step_index = -1
            for position, turn in enumerate(self.turns):
                if turn.step_id is None:
                    if (
                        position == first_dialogue_position
                        and turn.role is ConversationTurnRole.USER
                    ):
                        continue
                    if turn.role is ConversationTurnRole.USER and turn.clarification is not None:
                        continue
                    if (
                        turn.role is ConversationTurnRole.ASSISTANT
                        and turn.clarification_trigger_id is not None
                    ):
                        continue
                    raise ValueError('conversation turn requires a configured step_id')
                if turn.step_id not in step_index_by_id:
                    raise ValueError(
                        f'conversation turn references unknown configured step {turn.step_id!r}'
                    )
                step_index = step_index_by_id[turn.step_id]
                if step_index < previous_step_index:
                    raise ValueError('conversation turns must preserve configured step order')
                previous_step_index = step_index
                used_steps.add(turn.step_id)
                step = self.steps[step_index]
                expected_kinds = {
                    ConversationTurnRole.SYSTEM: {MultiTurnStepKind.SYSTEM},
                    ConversationTurnRole.USER: set(),
                    ConversationTurnRole.TOOL: {MultiTurnStepKind.TOOL_CALL},
                    ConversationTurnRole.ASSISTANT: (
                        {MultiTurnStepKind.TOOL_CALL}
                        if turn.tool_calls
                        else {MultiTurnStepKind.ASSISTANT}
                    ),
                }[turn.role]
                if (
                    turn.role is ConversationTurnRole.ASSISTANT
                    and not turn.tool_calls
                    and any(
                        next_turn.step_id == turn.step_id
                        and next_turn.role is ConversationTurnRole.TOOL
                        for next_turn in self.turns[position + 1 :]
                    )
                ):
                    expected_kinds = {MultiTurnStepKind.TOOL_CALL}
                if step.kind not in expected_kinds:
                    raise ValueError(
                        f'conversation turn role does not match configured step {turn.step_id!r}'
                    )
                if turn.decision_chain_step_ids != step.decision_chain_step_ids:
                    raise ValueError(
                        'conversation turn decision chain steps must match its step config'
                    )
            missing_steps = [step_id for step_id in step_ids if step_id not in used_steps]
            if missing_steps:
                raise ValueError('configured conversation steps must all be represented')
        else:
            for turn in self.turns:
                if turn.step_id is not None:
                    raise ValueError('conversation turn step_id requires configured steps')

        any_step_requires_evidence = any(step.evidence_required for step in self.steps)
        for position, turn in enumerate(self.turns):
            if self.steps and turn.step_id is not None:
                step = self.steps[step_index_by_id[turn.step_id]]
                if step.evidence_required and not turn.evidence:
                    raise ValueError(
                        f'conversation turn for configured step {step.step_id!r} requires '
                        'at least one evidence reference'
                    )
                continue
            if turn.role is ConversationTurnRole.USER:
                if (
                    self.steps
                    and not any_step_requires_evidence
                    and position == first_dialogue_position
                ):
                    continue
                if not turn.evidence:
                    raise ValueError('user turn requires at least one evidence reference')
            elif turn.role in (
                ConversationTurnRole.ASSISTANT,
                ConversationTurnRole.TOOL,
            ):
                if not turn.evidence:
                    raise ValueError(
                        f'{turn.role.value} turn requires at least one evidence reference'
                    )

        for turn in self.turns:
            if turn.role is not ConversationTurnRole.ASSISTANT:
                if turn.think is not None or turn.think_provenance is not None:
                    raise ValueError('think content is only allowed on assistant turns')
                continue
            if self.include_think:
                if not _is_nonblank(turn.think):
                    raise ValueError(
                        'assistant turn think is required when include_think is enabled'
                    )
                if turn.think_provenance is None:
                    raise ValueError(
                        'assistant turn think_provenance is required when include_think is enabled'
                    )
            else:
                if turn.think is not None or turn.think_provenance is not None:
                    raise ValueError(
                        'assistant turn think must be omitted when include_think is disabled'
                    )
        return self


def conversation_metadata_validation_errors(sample: Any) -> list[str]:
    """Validate persisted multi-turn metadata against the normalized conversation."""

    conversation = sample.conversation
    if conversation is None:
        return []
    metadata = sample.metadata if isinstance(sample.metadata, Mapping) else {}
    errors: list[str] = []
    metadata_clarification = metadata.get('clarification_enabled')
    if metadata_clarification is not None:
        if not isinstance(metadata_clarification, bool):
            errors.append('multi_turn sample metadata clarification_enabled must be boolean')
        elif metadata_clarification != conversation.clarification_enabled:
            errors.append('conversation clarification_enabled must match sample metadata')
    for field_name in ('decision_chain_id', 'decision_chain_version', 'scenario_chain_pair_id'):
        metadata_value = metadata.get(field_name)
        conversation_value = getattr(conversation, field_name)
        if metadata_value != conversation_value:
            errors.append(f'conversation {field_name} must match sample metadata')
    metadata_schema_version = metadata.get('conversation_schema_version')
    if (
        metadata_schema_version is not None
        and metadata_schema_version != conversation.schema_version
    ):
        errors.append('conversation_schema_version must match the conversation schema')
    if 'multi_turn_assistant_turns' in metadata:
        metadata_assistant_turns = metadata.get('multi_turn_assistant_turns')
        expected_assistant_turns = sum(
            1
            for turn in conversation.turns
            if turn.role is ConversationTurnRole.ASSISTANT and not turn.tool_calls
        )
        if (
            isinstance(metadata_assistant_turns, bool)
            or not isinstance(metadata_assistant_turns, int)
            or metadata_assistant_turns != expected_assistant_turns
        ):
            errors.append('multi_turn_assistant_turns metadata must match assistant turns')
    if conversation.steps:
        if metadata.get('multi_turn_step_schema_version') != MULTI_TURN_STEP_SCHEMA_VERSION:
            errors.append('multi_turn_step_schema_version metadata is required and must match')
        stored_steps = metadata.get('multi_turn_steps')
        if not isinstance(stored_steps, list):
            errors.append('multi_turn_steps metadata must match conversation steps')
        else:
            try:
                normalized_steps = [
                    MultiTurnStep.model_validate(item).model_dump(mode='json')
                    for item in stored_steps
                ]
            except ValueError:
                errors.append('multi_turn_steps metadata is invalid')
            else:
                if normalized_steps != [
                    step.model_dump(mode='json') for step in conversation.steps
                ]:
                    errors.append('multi_turn_steps metadata must match conversation steps')
    else:
        if metadata.get('multi_turn_step_schema_version') is not None:
            errors.append('multi_turn_step_schema_version metadata requires conversation steps')
        if metadata.get('multi_turn_steps') not in (None, []):
            errors.append('multi_turn_steps metadata requires conversation steps')
    if conversation.tools:
        stored_tools = metadata.get('multi_turn_tool_schemas')
        if not isinstance(stored_tools, list):
            errors.append('multi_turn_tool_schemas metadata must match conversation tools')
        else:
            try:
                normalized_tools = [
                    ConversationToolDefinition.model_validate(item).model_dump(mode='json')
                    for item in stored_tools
                ]
            except ValueError:
                errors.append('multi_turn_tool_schemas metadata is invalid')
            else:
                if normalized_tools != [
                    tool.model_dump(mode='json') for tool in conversation.tools
                ]:
                    errors.append('multi_turn_tool_schemas metadata must match conversation tools')
    else:
        if metadata.get('multi_turn_tool_schemas') not in (None, []):
            errors.append('multi_turn_tool_schemas metadata requires conversation tools')
    return errors


def _conversation_consistency_errors(sample: Any) -> list[str]:
    conversation = sample.conversation
    if sample.output_mode == ConversationMode.SINGLE_TURN:
        if conversation is not None:
            return ['single_turn dataset samples must not include a conversation']
        return []
    if conversation is None:
        return ['multi_turn dataset samples require a conversation']

    errors: list[str] = []
    if conversation.mode != ConversationMode.MULTI_TURN:
        errors.append('conversation mode must be multi_turn')
    if (
        conversation.scenario_id != sample.scenario_id
        or conversation.scenario_version != sample.scenario_version
    ):
        errors.append('conversation scenario version must match the sample')
    if conversation.scenario_snapshot_id != sample.provenance.scenario_snapshot_id:
        errors.append('conversation scenario snapshot must match sample provenance')
    graph_scope = sample.metadata.get('graph_scope')
    if not isinstance(graph_scope, str) or not graph_scope.strip():
        errors.append('multi_turn sample metadata requires graph_scope')
    elif graph_scope != conversation.graph_scope:
        errors.append('conversation graph_scope must match sample metadata')
    include_think = sample.metadata.get('include_think')
    if not isinstance(include_think, bool):
        errors.append('multi_turn sample metadata requires boolean include_think')
    elif include_think != conversation.include_think:
        errors.append('conversation include_think must match sample metadata')
    metadata_mode = sample.metadata.get('output_mode')
    if metadata_mode is not None and metadata_mode != sample.output_mode.value:
        errors.append('sample metadata output_mode must match output_mode')
    errors.extend(conversation_metadata_validation_errors(sample))

    turns = conversation.turns
    user_turns = [turn for turn in turns if turn.role == ConversationTurnRole.USER]
    if not user_turns:
        errors.append('conversation requires an initial user turn')
    elif user_turns[0].question != sample.question:
        errors.append('sample question must match the initial user turn')
    if not turns or turns[-1].role != ConversationTurnRole.ASSISTANT:
        errors.append('conversation must end with an assistant turn')
    else:
        final_turn = turns[-1]
        if final_turn.tool_calls:
            errors.append('final assistant turn must be a final answer without tool_calls')
        if final_turn.answer != sample.answer:
            errors.append('sample answer must match the final assistant turn')
        if conversation.include_think:
            if not _is_nonblank(final_turn.think):
                errors.append(
                    'final assistant turn think is required when include_think is enabled'
                )
            elif sample.think != final_turn.think:
                errors.append('sample think must match the final assistant turn')
        else:
            if final_turn.think is not None:
                errors.append(
                    'final assistant turn think must be omitted when include_think is disabled'
                )
            if sample.think is not None:
                errors.append('sample think must be omitted when include_think is disabled')

    declared = {(reference.kind, reference.source_id): reference for reference in sample.evidence}
    for turn in turns:
        missing = False
        for reference in turn.evidence:
            expected = declared.get((reference.kind, reference.source_id))
            if expected is None or expected != reference:
                missing = True
                break
        if missing:
            errors.append('conversation turn evidence must match declared sample evidence')
            break
    return errors


class GenerationProvenance(BaseModel):
    model_config = ConfigDict(extra='forbid')

    graph_version: str = Field(min_length=1)
    scenario_snapshot_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    generator_version: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    generation_stages: dict[Literal['question', 'think', 'answer'], GenerationStageProvenance] = (
        Field(default_factory=dict)
    )

    @field_validator('generation_stages')
    @classmethod
    def validate_generation_stages(
        cls, value: dict[Literal['question', 'think', 'answer'], GenerationStageProvenance]
    ) -> dict[Literal['question', 'think', 'answer'], GenerationStageProvenance]:
        if not _valid_generation_stage_names(value):
            raise ValueError(
                'generation_stages must include question and answer, with think optional'
            )
        return value


class RewardScore(BaseModel):
    model_config = ConfigDict(extra='forbid')

    total: float
    dimensions: dict[str, float] = Field(default_factory=dict)
    rationale: str = ''
    reward_model_version: str = Field(min_length=1)
    completion_id: str | None = None
    prompt: str | None = None
    prompt_id: str | None = None
    rubric_id: str | None = None
    rubric_version: str | None = None
    rubric_hash: str | None = None
    teacher_scoring: dict[str, str] | None = None
    status: str | None = None

    @field_validator('total', mode='before')
    @classmethod
    def reject_bool_total(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError('reward total must be finite and between 0 and 1')
        return value

    @field_validator('total')
    @classmethod
    def validate_total(cls, value: float) -> float:
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('reward total must be finite and between 0 and 1')
        return value

    @field_validator('dimensions', mode='before')
    @classmethod
    def reject_bool_dimensions(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and any(isinstance(score, bool) for score in value.values()):
            raise ValueError('reward dimensions must be finite and between 0 and 1')
        return value

    @field_validator('dimensions')
    @classmethod
    def validate_dimensions(cls, value: dict[str, float]) -> dict[str, float]:
        for name, score in value.items():
            if not name.strip() or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError('reward dimensions must be finite and between 0 and 1')
        return value

    @field_validator('reward_model_version')
    @classmethod
    def validate_reward_model_version(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('reward_model_version must not be blank')
        return value

    @field_validator(
        'completion_id',
        'prompt',
        'prompt_id',
        'rubric_id',
        'rubric_version',
        'rubric_hash',
        'status',
    )
    @classmethod
    def validate_optional_link_fields(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError('reward link fields must not be blank')
        return value

    @field_validator('status')
    @classmethod
    def validate_status(cls, value: str | None) -> str | None:
        if value is not None and value not in GRPO_REWARD_STATUSES:
            raise ValueError('reward status must be valid, invalid, failed, or missing')
        return value

    @field_validator('teacher_scoring', mode='before')
    @classmethod
    def validate_teacher_scoring_mapping(cls, value: Any) -> dict[str, str] | None:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise ValueError('teacher_scoring must be a string key/value mapping')
        result: dict[str, str] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not isinstance(item, str):
                raise ValueError('teacher_scoring entries must be string key/value pairs')
            result[key] = item
        return result


class CandidateCompletion(BaseModel):
    model_config = ConfigDict(extra='forbid')

    completion_id: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    think: str | None = None
    reward: RewardScore | None = None
    reward_status: str | None = None

    @field_validator('completion_id')
    @classmethod
    def validate_completion_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('completion_id must not be blank')
        return value

    @field_validator('answer')
    @classmethod
    def validate_answer(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('candidate answer must not be blank')
        return value

    @field_validator('reward_status')
    @classmethod
    def validate_reward_status(cls, value: str | None) -> str | None:
        if value is not None and value not in GRPO_REWARD_STATUSES:
            raise ValueError('reward_status must be valid, invalid, failed, or missing')
        return value

    @model_validator(mode='after')
    def validate_reward_coherence(self) -> CandidateCompletion:
        if self.reward is None:
            if self.reward_status == GRPO_REWARD_STATUS_VALID:
                raise ValueError('reward_status valid requires a reward')
        else:
            if self.reward_status is not None and self.reward_status != GRPO_REWARD_STATUS_VALID:
                raise ValueError('a present reward requires reward_status valid')
            if self.reward.status is not None and self.reward.status != GRPO_REWARD_STATUS_VALID:
                raise ValueError('a present reward requires status valid')
        return self


class Rubric(BaseModel):
    model_config = ConfigDict(extra='forbid')

    version: str = Field(min_length=1)
    rubric_id: str | None = None
    rubric_hash: str | None = None
    dimensions: dict[str, str] = Field(min_length=1)
    weights: dict[str, float] = Field(default_factory=dict)
    minimum_score: float | None = None

    @field_validator('version')
    @classmethod
    def validate_version(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('rubric version must not be blank')
        return value

    @field_validator('rubric_id', 'rubric_hash')
    @classmethod
    def validate_optional_link_fields(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError('rubric link fields must not be blank')
        return value

    @field_validator('dimensions')
    @classmethod
    def validate_dimensions(cls, value: dict[str, str]) -> dict[str, str]:
        if any(not name.strip() or not description.strip() for name, description in value.items()):
            raise ValueError('rubric dimensions must have nonblank names and definitions')
        return value

    @field_validator('weights', mode='before')
    @classmethod
    def reject_bool_weights(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and any(
            isinstance(weight, bool) for weight in value.values()
        ):
            raise ValueError('rubric weights must be finite and non-negative')
        return value

    @field_validator('weights')
    @classmethod
    def validate_weights(cls, value: dict[str, float]) -> dict[str, float]:
        if any(not name.strip() for name in value):
            raise ValueError('rubric weight dimensions must not be blank')
        if any(not math.isfinite(weight) or weight < 0 for weight in value.values()):
            raise ValueError('rubric weights must be finite and non-negative')
        return value

    @field_validator('minimum_score', mode='before')
    @classmethod
    def reject_bool_minimum_score(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError('rubric minimum_score must be between 0 and 1')
        return value

    @field_validator('minimum_score')
    @classmethod
    def validate_minimum_score(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError('rubric minimum_score must be between 0 and 1')
        return value

    @model_validator(mode='after')
    def validate_weight_dimensions(self) -> Rubric:
        if self.weights and set(self.weights) != set(self.dimensions):
            raise ValueError('rubric weights must match all rubric dimensions')
        if self.weights and sum(self.weights.values()) <= 0:
            raise ValueError('rubric weights must have a positive total')
        return self


class DatasetSample(BaseModel):
    """Format-neutral dataset sample supporting single- and multi-turn output."""

    model_config = ConfigDict(extra='forbid')

    sample_id: str = Field(min_length=1, max_length=200)
    task_id: str = Field(min_length=1, max_length=200)
    scenario_id: str = Field(min_length=1, max_length=200)
    scenario_version: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1)
    think: str | None = None
    answer: str = ''
    instruction: str = ''
    scenario_context: str = ''
    evidence: list[EvidenceRef] = Field(default_factory=list)
    coverage_units: list[str] = Field(default_factory=list)
    completions: list[CandidateCompletion] = Field(default_factory=list)
    rubric: Rubric | None = None
    status: DatasetStatus = DatasetStatus.DRAFT
    provenance: GenerationProvenance
    chosen: str | None = None
    rejected: str | None = None
    review_reason: str | None = Field(default=None, max_length=2_000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    output_mode: ConversationMode = ConversationMode.SINGLE_TURN
    conversation: DatasetConversation | None = None

    @field_validator('sample_id', 'task_id', 'scenario_id', 'scenario_version')
    @classmethod
    def validate_identifiers(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('dataset sample identifiers must not be blank')
        return value

    @model_validator(mode='after')
    def validate_preference_pair(self) -> DatasetSample:
        if (self.chosen is None) != (self.rejected is None):
            raise ValueError('chosen and rejected must be provided together')
        return self

    @model_validator(mode='after')
    def validate_conversation_contract(self) -> DatasetSample:
        errors = _conversation_consistency_errors(self)
        if errors:
            raise ValueError('; '.join(errors))
        return self


def validate_sample(
    sample: DatasetSample,
    *,
    require_approved: bool = True,
    require_evidence: bool = True,
    require_answer: bool = True,
) -> None:
    """Apply the deterministic checks shared by all exporters."""

    failures: list[str] = []
    if require_approved and sample.status is not DatasetStatus.APPROVED:
        failures.append(f'status must be approved, got {sample.status.value}')
    for field_name in ('sample_id', 'task_id', 'scenario_id', 'scenario_version'):
        value = getattr(sample, field_name)
        if not _is_nonblank(value):
            failures.append(f'{field_name} must not be blank')
    if require_evidence and not sample.evidence:
        failures.append('at least one evidence reference is required')
    if require_evidence and sample.evidence:
        for reference in sample.evidence:
            try:
                _validate_evidence_reference_payload(
                    reference.model_dump(mode='json'), context='evidence'
                )
            except DatasetValidationError as error:
                failures.append(str(error).removeprefix('evidence: '))
                break
    if require_answer and not sample.answer.strip():
        failures.append('answer must not be empty')
    if not sample.question.strip():
        failures.append('question must not be empty')
    failures.extend(_conversation_consistency_errors(sample))
    if sample.conversation is not None:
        try:
            conversation = DatasetConversation.model_validate(
                sample.conversation.model_dump(mode='python')
            )
        except ValueError as error:
            failures.append(f'conversation is invalid: {error}')
        else:
            for turn in conversation.turns:
                for reference in turn.evidence:
                    try:
                        _validate_evidence_reference_payload(
                            reference.model_dump(mode='json'),
                            context=f'conversation turn {turn.turn_id} evidence',
                        )
                    except DatasetValidationError as error:
                        failures.append(
                            str(error).removeprefix(f'conversation turn {turn.turn_id} evidence: ')
                        )
                        break
                for label, stage in (
                    ('think_provenance', turn.think_provenance),
                    ('answer_provenance', turn.answer_provenance),
                ):
                    if stage is not None and (
                        not _is_nonblank(stage.model_id) or not _is_nonblank(stage.prompt_version)
                    ):
                        failures.append(
                            f'conversation turn {turn.turn_id} {label} requires nonblank '
                            'model_id and prompt_version'
                        )
                    elif stage is not None and _has_non_finite_json_number(stage.parameters):
                        failures.append(
                            f'conversation turn {turn.turn_id} {label} parameters must not '
                            'contain non-finite JSON numbers (NaN or Infinity)'
                        )
    seen_completion_ids: set[str] = set()
    for completion in sample.completions:
        if not _is_nonblank(completion.completion_id):
            failures.append('completion_id values must not be blank')
            break
        if completion.completion_id in seen_completion_ids:
            failures.append('completion_id values must be unique')
            break
        seen_completion_ids.add(completion.completion_id)
    for field_name in PROVENANCE_REQUIRED_FIELDS:
        if not _is_nonblank(getattr(sample.provenance, field_name)):
            failures.append(f'provenance {field_name} must not be blank')
            break
    if _has_non_finite_json_number(sample.metadata):
        failures.append('metadata must not contain non-finite JSON numbers (NaN or Infinity)')
    for stage_name, stage in sample.provenance.generation_stages.items():
        if not _is_nonblank(stage.model_id) or not _is_nonblank(stage.prompt_version):
            failures.append(
                f'provenance generation stage {stage_name} requires model_id and prompt_version'
            )
            break
        if _has_non_finite_json_number(stage.parameters):
            failures.append(
                f'provenance {stage_name} parameters must not contain '
                'non-finite JSON numbers (NaN or Infinity)'
            )
            break
    if failures:
        raise DatasetValidationError('; '.join(failures))


def validate_export_sample_limits(sample: DatasetSample) -> None:
    """Enforce the per-sample working-set bounds for one selected export sample.

    The stored DTOs stay lenient so samples persisted before these bounds remain
    readable for history and review outside an export. The export boundary uses
    this check so one selected sample cannot make request memory, the rendered
    artifact, or a retained export unbounded.
    """

    failures: list[str] = []
    for field_name in (
        'question',
        'think',
        'answer',
        'instruction',
        'scenario_context',
        'chosen',
        'rejected',
    ):
        value = getattr(sample, field_name)
        if value is not None and len(value) > MAX_SAMPLE_TEXT_CHARS:
            failures.append(f'{field_name} exceeds the export text bound')
    if len(sample.completions) > MAX_SAMPLE_COMPLETION_COUNT:
        failures.append('completions exceed the export completion count bound')
    for completion in sample.completions:
        if len(completion.completion_id) > 200:
            failures.append('completion_id exceeds the export identifier bound')
            break
        completion_text = [completion.answer]
        if completion.think is not None:
            completion_text.append(completion.think)
        if any(len(value) > MAX_SAMPLE_COMPLETION_TEXT_CHARS for value in completion_text):
            failures.append('completion text exceeds the export text bound')
            break
        if completion.reward is not None:
            if len(completion.reward.rationale) > MAX_SAMPLE_COMPLETION_TEXT_CHARS:
                failures.append('reward rationale exceeds the export text bound')
                break
            if len(completion.reward.reward_model_version) > 500:
                failures.append('reward_model_version exceeds the export identifier bound')
                break
    if len(sample.evidence) > MAX_SAMPLE_EVIDENCE_COUNT:
        failures.append('evidence exceeds the export evidence count bound')
    else:
        for reference in sample.evidence:
            if len(reference.model_dump_json().encode('utf-8')) > MAX_SAMPLE_EVIDENCE_REF_BYTES:
                failures.append('evidence reference exceeds the export byte bound')
                break
    if len(sample.coverage_units) > MAX_SAMPLE_COVERAGE_UNIT_COUNT:
        failures.append('coverage_units exceed the export count bound')
    elif any(len(unit) > MAX_SAMPLE_COVERAGE_UNIT_CHARS for unit in sample.coverage_units):
        failures.append('coverage unit exceeds the export text bound')
    if sample.conversation is not None:
        if len(sample.conversation.turns) > MAX_CONVERSATION_TURNS:
            failures.append('conversation turns exceed the export count bound')
        if len(sample.conversation.tools) > MAX_CONVERSATION_TOOLS:
            failures.append('conversation tools exceed the export count bound')
        if len(sample.conversation.steps) > MAX_CONVERSATION_STEPS:
            failures.append('conversation steps exceed the export count bound')
        if len(sample.conversation.tools) + len(sample.conversation.steps) > 0:
            try:
                size = _json_payload_size(
                    {
                        'tools': [
                            tool.model_dump(mode='json') for tool in sample.conversation.tools
                        ],
                        'steps': [
                            step.model_dump(mode='json') for step in sample.conversation.steps
                        ],
                    }
                )
            except (TypeError, ValueError):
                failures.append('conversation configuration must serialize to finite JSON')
            else:
                if size > MAX_MULTI_TURN_CONFIG_BYTES:
                    failures.append('conversation configuration exceeds the export byte bound')
        for tool in sample.conversation.tools:
            for schema_name in ('parameters_schema', 'response_schema'):
                try:
                    schema_size = _json_payload_size(getattr(tool, schema_name))
                except (TypeError, ValueError):
                    failures.append('conversation tool schema must serialize to finite JSON')
                    break
                if schema_size > MAX_TOOL_SCHEMA_BYTES:
                    failures.append('conversation tool schema exceeds the export byte bound')
                    break
        for step in sample.conversation.steps:
            if (
                step.system_content is not None
                and len(step.system_content) > MAX_MULTI_TURN_STEP_SYSTEM_CONTENT_CHARS
            ):
                failures.append('conversation step text exceeds the export text bound')
                break
        total_calls = 0
        for turn in sample.conversation.turns:
            turn_text = [
                value
                for value in (turn.question, turn.think, turn.answer, turn.content)
                if value is not None
            ]
            if any(len(value) > MAX_SAMPLE_TEXT_CHARS for value in turn_text):
                failures.append('conversation turn text exceeds the export text bound')
                break
            if len(turn.evidence) > MAX_SAMPLE_EVIDENCE_COUNT:
                failures.append(
                    'conversation turn evidence exceeds the export evidence count bound'
                )
                break
            if any(
                len(reference.model_dump_json().encode('utf-8')) > MAX_SAMPLE_EVIDENCE_REF_BYTES
                for reference in turn.evidence
            ):
                failures.append('conversation turn evidence exceeds the export byte bound')
                break
            if (
                turn.role is ConversationTurnRole.TOOL
                and turn.content is not None
                and len(turn.content.encode('utf-8')) > MAX_SIMULATED_TOOL_RESPONSE_BYTES
            ):
                failures.append('conversation tool response exceeds the export byte bound')
                break
            total_calls += len(turn.tool_calls)
            if len(turn.tool_calls) > MAX_TOOL_CALLS_PER_TURN:
                failures.append('conversation tool calls exceed the per-turn count bound')
                break
            arguments_invalid = False
            for call in turn.tool_calls:
                try:
                    arguments_text = canonical_json_text(
                        call.arguments, context='tool call arguments'
                    )
                except ToolSchemaError:
                    failures.append('conversation tool call arguments must serialize to JSON')
                    arguments_invalid = True
                    break
                if len(arguments_text.encode('utf-8')) > MAX_TOOL_CALL_ARGUMENTS_BYTES:
                    failures.append('conversation tool call arguments exceed the export byte bound')
                    arguments_invalid = True
                    break
            if arguments_invalid:
                break
        if total_calls > MAX_CONVERSATION_TOOL_CALLS:
            failures.append('conversation tool calls exceed the export count bound')
    for label, value, limit in (
        ('metadata', sample.metadata, MAX_SAMPLE_METADATA_BYTES),
        (
            'provenance',
            sample.provenance.model_dump(mode='json'),
            MAX_SAMPLE_PROVENANCE_BYTES,
        ),
        (
            'rubric',
            sample.rubric.model_dump(mode='json') if sample.rubric is not None else None,
            MAX_SAMPLE_RUBRIC_BYTES,
        ),
    ):
        if value is None:
            continue
        try:
            size = _json_payload_size(value)
        except (TypeError, ValueError):
            failures.append(f'{label} must serialize to finite JSON')
            continue
        if size > limit:
            failures.append(f'{label} exceeds the export byte bound')
    provenance = sample.provenance
    provenance_strings = [
        provenance.graph_version,
        provenance.scenario_snapshot_id,
        provenance.model_id,
        provenance.prompt_version,
        provenance.generator_version,
        provenance.schema_version,
    ]
    for stage in provenance.generation_stages.values():
        provenance_strings.extend((stage.model_id, stage.prompt_version))
    if any(len(value) > 500 for value in provenance_strings):
        failures.append('provenance identifier exceeds the export text bound')
    if failures:
        raise DatasetValidationError(
            'export sample exceeds resource bounds: ' + '; '.join(failures)
        )


def _resolve_dpo_preference(
    sample: DatasetSample,
) -> tuple[CandidateCompletion, CandidateCompletion, Rubric]:
    context = sample.sample_id or 'DPO sample'
    if not _is_nonblank(sample.chosen) or not _is_nonblank(sample.rejected):
        raise DatasetValidationError(f'{context}: chosen and rejected are required for DPO')
    if sample.chosen == sample.rejected:
        raise DatasetValidationError(f'{context}: DPO preferences must be different')
    rubric = sample.rubric
    if rubric is None or not sample.completions:
        raise DatasetValidationError(
            f'{context}: DPO preferences must come from teacher-scored candidates'
        )
    normalized_weights = _validate_rubric_model(rubric, sample_id=context)
    _validate_completion_ids(sample.completions, sample_id=context)
    for completion in sample.completions:
        _validate_completion_reward(
            sample,
            completion,
            normalized_weights=normalized_weights,
            context=f'{context} completion {completion.completion_id}',
        )
    chosen_id, rejected_id = _validate_dpo_review_metadata(sample.metadata, context=context)
    _validate_teacher_scoring_metadata(
        sample.metadata, rubric_version=rubric.version, context=context
    )
    by_id = {completion.completion_id: completion for completion in sample.completions}
    chosen = by_id.get(chosen_id)
    rejected = by_id.get(rejected_id)
    if chosen is None or rejected is None or chosen.completion_id == rejected.completion_id:
        raise DatasetValidationError(
            f'{context}: DPO preference completion identifiers must identify distinct '
            'scored completions'
        )
    if chosen.answer != sample.chosen or rejected.answer != sample.rejected:
        raise DatasetValidationError(
            f'{context}: DPO preference completion identifiers are inconsistent '
            'with chosen and rejected'
        )
    return chosen, rejected, rubric


def validate_dpo_preference(sample: DatasetSample) -> None:
    """Require a human-selected pair of distinct, teacher-scored completions."""

    _resolve_dpo_preference(sample)


MAX_DUPLICATE_CONTENT_GROUPS = 10
MAX_DUPLICATE_CONTENT_IDS_PER_GROUP = 10


def _training_content_sha256(
    sample: DatasetSample,
    *,
    format_name: str,
    include_think: bool,
    instruction: str | None = None,
) -> str:
    """Hash the model-visible training projection for one export format.

    Identity, review state, provenance, evidence, generation metadata, and
    format-specific trace details are excluded from the projection because rows
    that differ only there still produce the same training example. ``think``
    text is included only when the request renders it.
    """

    payload = training_content_projection(
        sample,
        format_name=format_name,
        include_think=include_think,
        instruction=instruction,
    )
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    )
    _validate_utf8_text(canonical, context='training content')
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def duplicate_training_content_groups(
    samples: Iterable[DatasetSample],
    *,
    format_name: str,
    include_think: bool,
    instruction: str | None = None,
) -> list[tuple[str, list[str]]]:
    """Return ``(content sha256, sample ids)`` groups that train identically.

    Each sample is projected through the same format-specific field rendering
    the exporters use, so SFT ignores scoring-only fields, DPO ignores unused
    candidates and trace data, and GRPO keeps its prompt, rubric, rendered text,
    and reward semantics. Groups keep first-occurrence order and contain at
    least two sample IDs.
    """

    sample_ids_by_content: dict[str, list[str]] = {}
    for sample in samples:
        digest = _training_content_sha256(
            sample,
            format_name=format_name,
            include_think=include_think,
            instruction=instruction,
        )
        sample_ids_by_content.setdefault(digest, []).append(sample.sample_id)
    return [
        (digest, sample_ids)
        for digest, sample_ids in sample_ids_by_content.items()
        if len(sample_ids) > 1
    ]


def duplicate_training_content_message(
    duplicates: list[tuple[str, list[str]]],
) -> str:
    reported_groups = []
    for digest, sample_ids in duplicates[:MAX_DUPLICATE_CONTENT_GROUPS]:
        reported_ids = ', '.join(
            repr(sample_id) for sample_id in sample_ids[:MAX_DUPLICATE_CONTENT_IDS_PER_GROUP]
        )
        if len(sample_ids) > MAX_DUPLICATE_CONTENT_IDS_PER_GROUP:
            reported_ids += (
                f' and {len(sample_ids) - MAX_DUPLICATE_CONTENT_IDS_PER_GROUP} more samples'
            )
        reported_groups.append(f'sha256 {digest}: {reported_ids}')
    reported = '; '.join(reported_groups)
    if len(duplicates) > MAX_DUPLICATE_CONTENT_GROUPS:
        reported += f'; and {len(duplicates) - MAX_DUPLICATE_CONTENT_GROUPS} more groups'
    return (
        'duplicate training content across exported samples: '
        f'{reported}. Reject or revise all but one sample in each group.'
    )


_EXPORT_FORMAT_LABELS = {
    'alpaca': 'Alpaca JSONL',
    'sharegpt': 'ShareGPT JSONL',
    'grpo': 'GRPO Parquet',
    'dpo': 'DPO JSONL',
    'llamafactory_sft': 'LLaMA-Factory SFT ZIP',
    'llamafactory_dpo': 'LLaMA-Factory DPO ZIP',
}


def _is_multi_turn_export_sample(sample: DatasetSample) -> bool:
    return sample.output_mode is ConversationMode.MULTI_TURN or sample.conversation is not None


def validate_export_sample_format(sample: DatasetSample, *, format_name: str) -> None:
    """Reject multi-turn samples for formats without a versioned mapping."""

    if format_name not in _EXPORT_FORMAT_LABELS:
        raise DatasetValidationError(f'unsupported dataset export format: {format_name}')
    if not _is_multi_turn_export_sample(sample):
        return
    if format_name in {'alpaca', 'sharegpt'}:
        return
    label = _EXPORT_FORMAT_LABELS[format_name]
    raise DatasetValidationError(
        f'{sample.sample_id}: {label} export does not support multi-turn conversation '
        'samples; use the versioned Alpaca or ShareGPT multi-turn schema or export '
        'single-turn samples'
    )


_MIXED_EXPORT_MODE_ERRORS = {
    'alpaca': (
        'Alpaca export cannot mix single-turn and multi-turn samples in one '
        'artifact; export single-turn and multi-turn samples separately'
    ),
    'sharegpt': (
        'ShareGPT export cannot mix single-turn and multi-turn samples in one '
        'artifact; export single-turn and multi-turn samples separately'
    ),
}


def export_selection_mode_error(
    samples: Iterable[DatasetSample], *, format_name: str
) -> str | None:
    message = _MIXED_EXPORT_MODE_ERRORS.get(format_name)
    if message is None:
        return None
    modes = {_is_multi_turn_export_sample(sample) for sample in samples}
    if len(modes) > 1:
        return message
    return None


def validate_export_selection_format(
    samples: Iterable[DatasetSample], *, format_name: str
) -> list[DatasetSample]:
    """Validate per-sample format support and one consistent schema per artifact."""

    checked = list(samples)
    for sample in checked:
        validate_export_sample_format(sample, format_name=format_name)
    mode_error = export_selection_mode_error(checked, format_name=format_name)
    if mode_error is not None:
        raise DatasetValidationError(mode_error)
    return checked


def dataset_export_schema_version(format_name: str, samples: Iterable[DatasetSample] = ()) -> str:
    """Return the artifact schema version for the selected format and samples."""

    mapping = {
        'alpaca': SftAlpacaExporter.schema_version,
        'sharegpt': SftShareGptExporter.schema_version,
        'grpo': GrpoExporter.schema_version,
        'dpo': DpoExporter.schema_version,
        'llamafactory_sft': LlamaFactorySftExporter.schema_version,
        'llamafactory_dpo': LlamaFactoryDpoExporter.schema_version,
    }
    if format_name not in mapping:
        raise DatasetValidationError(f'unsupported dataset export format: {format_name}')
    if format_name == 'sharegpt' and any(
        _is_multi_turn_export_sample(sample) for sample in samples
    ):
        return SHAREGPT_MULTI_TURN_SCHEMA_VERSION
    if format_name == 'alpaca' and any(_is_multi_turn_export_sample(sample) for sample in samples):
        return ALPACA_MULTI_TURN_SCHEMA_VERSION
    return mapping[format_name]


def _checked_samples(
    samples: Iterable[DatasetSample],
    *,
    require_approved: bool,
    format_name: str,
) -> list[DatasetSample]:
    checked = list(samples)
    if not checked:
        raise DatasetValidationError('export must contain at least one sample')
    seen_sample_ids: set[str] = set()
    for sample in checked:
        validate_sample(sample, require_approved=require_approved)
        validate_export_sample_format(sample, format_name=format_name)
        if sample.sample_id in seen_sample_ids:
            raise DatasetValidationError('sample_id values must be unique within an export')
        seen_sample_ids.add(sample.sample_id)
    mode_error = export_selection_mode_error(checked, format_name=format_name)
    if mode_error is not None:
        raise DatasetValidationError(mode_error)
    return checked


def _canonical_jsonl_text(record: Mapping[str, Any], *, context: str) -> str:
    """Serialize one JSONL export record with recursively sorted object keys.

    Object key order depends only on how a record's mappings were assembled, so
    two semantically equivalent records can otherwise render different bytes and
    different manifest hashes. ``sort_keys`` recurses into nested objects while
    list order is preserved. ``_strict_json_dumps`` validates coerced non-string
    keys before sorting, so mixed key types cannot make the sort itself raise.
    """

    return _strict_json_dumps(record, context=context, ensure_ascii=False, sort_keys=True)


def iter_jsonl_export_records(
    exporter: Any,
    samples: Iterable[DatasetSample],
    *,
    include_think: bool = True,
    require_approved: bool = True,
    instruction: str | None = None,
) -> Iterator[str]:
    """Yield one strict JSONL record text at a time from an established writer.

    ``exporter`` is a JSONL writer class (``SftAlpacaExporter``,
    ``SftShareGptExporter`` or ``DpoExporter``). Each record is rendered from a
    single sample through the exporter's own ``to_records`` logic and encoded
    exactly as ``to_jsonl`` does, so joined output is byte-identical while a
    caller can enforce a byte budget before the whole artifact exists.

    ``instruction`` is forwarded only to the Alpaca writer, the one JSONL
    exporter with an instruction override.
    """

    for sample in _checked_samples(
        samples,
        require_approved=require_approved,
        format_name=exporter.export_format,
    ):
        options: dict[str, Any] = {
            'include_think': include_think,
            'require_approved': require_approved,
        }
        if exporter is SftAlpacaExporter:
            options['instruction'] = instruction
        records = exporter.to_records([sample], **options)
        for record in records:
            yield _canonical_jsonl_text(record, context=f'{exporter.__name__} export')


# Canonical think boundary contract for the dataset writers.
#
# The canonical writers are SftAlpacaExporter, SftShareGptExporter, DpoExporter,
# GrpoExporter, and the LLaMA-Factory ZIP exporters built on the Alpaca and DPO
# writers. ``think`` is explicit structure: with ``include_think=True`` a writer
# renders exactly one leading think block from the think property and validates
# every other text field where it is rendered. With ``include_think=False`` the
# think property is omitted, explicit think metadata keys are scrubbed, and each
# fully assembled row is scanned once before serialization. The omission scan is
# marker-only: it matches the reserved boundary markers in exported values, not
# ordinary angle brackets, and it never inspects unexported sample fields.
# Readers check the same boundary shape against the recorded ``include_think``
# flag while still accepting historical artifacts without a block. Arbitrary
# metadata governance remains out of scope.


def _reserved_think_markers(text: str) -> list[str]:
    """Return the reserved think boundary markers present in a text value."""

    return list(dict.fromkeys(_THINK_MARKER_PATTERN.findall(text)))


def _require_marker_free(text: str, *, context: str, field: str) -> str:
    """Reject reserved think boundaries in a field the format renders as text.

    ``think`` is an explicit structural property: exporters add exactly one
    ``<think>...</think>`` block around it. A reserved marker anywhere else
    makes the serialized record ambiguous on readback, so the contract rejects
    it with a fixed, actionable error instead of guessing which part is
    reasoning.
    """

    markers = _reserved_think_markers(text)
    if markers:
        rendered = ', '.join(repr(marker) for marker in markers)
        raise DatasetValidationError(
            f'{context}: {field} must not contain reserved think boundary markers '
            f'({rendered}); keep reasoning in the think field and remove the '
            'markers from ordinary content'
        )
    return text


def _render_think_block(think: str, answer: str, *, context: str) -> str:
    """Render one leading think block from the explicit think property."""

    rendered_think = _require_marker_free(think, context=context, field='think')
    return f'{THINK_OPEN_MARKER}{rendered_think}{THINK_CLOSE_MARKER}\n{answer}'


def _render_output(sample: DatasetSample, include_think: bool) -> str:
    answer = _require_marker_free(sample.answer, context=sample.sample_id, field='answer')
    if include_think and _is_nonblank(sample.think):
        return _render_think_block(sample.think, answer, context=sample.sample_id)
    return answer


def _render_candidate(completion: CandidateCompletion, include_think: bool, *, context: str) -> str:
    field_context = f'{context} completion {completion.completion_id}'
    answer = _require_marker_free(completion.answer, context=field_context, field='answer')
    if include_think and _is_nonblank(completion.think):
        return _render_think_block(completion.think, answer, context=field_context)
    return answer


def _instruction_text(sample: DatasetSample, *, override: str | None = None) -> str:
    instruction = sample.instruction if override is None else override
    if not instruction.strip():
        if override is not None:
            raise DatasetValidationError(
                f'{sample.sample_id}: instruction override must not be empty'
            )
        return ''
    return _require_marker_free(instruction, context=sample.sample_id, field='instruction')


def _alpaca_training_fields(
    sample: DatasetSample, include_think: bool, *, instruction: str | None = None
) -> dict[str, str]:
    """Render the Alpaca SFT fields that trainers actually consume.

    Without an explicit override the record keeps the sample's own instruction
    and never injects a language-specific default: a sample without an
    instruction exports an empty instruction, matching ShareGPT's optional
    system turn. The Alpaca reader accepts that when ``input`` carries the task.
    """

    return {
        'instruction': _instruction_text(sample, override=instruction),
        'input': _join_input(sample),
        'output': _render_output(sample, include_think),
    }


def _sharegpt_training_fields(
    sample: DatasetSample, include_think: bool
) -> dict[str, list[dict[str, str]]]:
    """Render the ShareGPT conversation that trainers actually consume."""

    conversations: list[dict[str, str]] = []
    instruction = _instruction_text(sample)
    if instruction:
        conversations.append({'from': 'system', 'value': instruction})
    conversations.append({'from': 'human', 'value': _join_input(sample)})
    conversations.append({'from': 'gpt', 'value': _render_output(sample, include_think)})
    return {'conversations': conversations}


def _render_dpo_fields(
    sample: DatasetSample,
    chosen: CandidateCompletion,
    rejected: CandidateCompletion,
    include_think: bool,
) -> dict[str, str | None]:
    # ShareGPT omits a blank system turn. DPO keeps the field nullable, so a
    # blank instruction (empty or whitespace-only) becomes null instead of an
    # empty system string that a trainer would inject as a real turn.
    system = _instruction_text(sample) or None
    return {
        'prompt': _join_input(sample),
        'chosen': _render_candidate(chosen, include_think, context=sample.sample_id),
        'rejected': _render_candidate(rejected, include_think, context=sample.sample_id),
        'system': system,
    }


def _dpo_training_fields(sample: DatasetSample, include_think: bool) -> dict[str, str | None]:
    """Render the preference fields that DPO trainers actually consume.

    The exported metadata carries rubric, reward, and identity details, but DPO
    training only reads the prompt, optional system turn, and the rendered
    chosen/rejected continuations.
    """

    chosen, rejected, _ = _resolve_dpo_preference(sample)
    return _render_dpo_fields(sample, chosen, rejected, include_think)


def _grpo_training_fields(sample: DatasetSample, include_think: bool) -> dict[str, Any]:
    """Render the fields that GRPO training and reward computation consume.

    GRPO reads the prompt, the rubric used to normalize rewards, and each
    candidate's rendered text with its reward total, dimension scores, and
    explicit reward status. Invalid or missing rewards stay absent instead of
    being coerced to zero. Completion identifiers, reward rationale, the reward
    model version, row identity, provenance, evidence, and review state are
    trace or bookkeeping details and are intentionally excluded.
    """

    completions: list[dict[str, Any]] = []
    for completion in sample.completions:
        reward_value: dict[str, Any] | None = None
        if completion.reward is not None:
            reward_value = {
                'total': completion.reward.total,
                'dimensions': dict(completion.reward.dimensions),
            }
        completions.append(
            {
                'text': _render_candidate(completion, include_think, context=sample.sample_id),
                'reward': reward_value,
                'reward_status': completion.reward_status
                or (
                    GRPO_REWARD_STATUS_VALID
                    if completion.reward is not None
                    else GRPO_REWARD_STATUS_MISSING
                ),
            }
        )
    return {
        'prompt': _join_input(sample),
        'rubric': sample.rubric.model_dump(mode='json') if sample.rubric is not None else None,
        'completions': completions,
    }


def _prepared_multi_turn_conversation(
    sample: DatasetSample, *, include_think: bool
) -> DatasetConversation:
    """Return the conversation to export under the selected think policy.

    Exporting with ``include_think=False`` explicitly removes per-turn think
    text and provenance, matching the single-turn exporters' opt-out. The
    conversation is revalidated so the stripped payload cannot violate the
    canonical contract. ``include_think=True`` keeps the source conversation
    unchanged, including a no-think conversation generated earlier.
    """

    conversation = sample.conversation
    if conversation is None:
        raise DatasetValidationError(
            f'{sample.sample_id}: multi-turn export requires a conversation'
        )
    if include_think:
        return conversation
    has_think = conversation.include_think or any(
        turn.think is not None or turn.think_provenance is not None for turn in conversation.turns
    )
    if not has_think:
        return conversation
    try:
        payload = conversation.model_dump(mode='python')
        payload['include_think'] = False
        for turn_payload in payload['turns']:
            turn_payload['think'] = None
            turn_payload['think_provenance'] = None
        return DatasetConversation.model_validate(payload)
    except (ValidationError, ValueError) as error:
        raise DatasetValidationError(
            f'{sample.sample_id}: multi-turn think omission produced an invalid '
            f'conversation: {error}'
        ) from error


def _render_multi_turn_assistant_value(
    turn: DatasetConversationTurn, *, include_think: bool, context: str
) -> str:
    answer = turn.answer
    if answer is not None:
        answer = _require_marker_free(
            answer, context=f'{context} turn {turn.turn_id}', field='answer'
        )
    if include_think and _is_nonblank(turn.think):
        rendered_think = _require_marker_free(
            turn.think, context=f'{context} turn {turn.turn_id}', field='think'
        )
        if answer is None:
            return f'{THINK_OPEN_MARKER}{rendered_think}{THINK_CLOSE_MARKER}'
        return f'{THINK_OPEN_MARKER}{rendered_think}{THINK_CLOSE_MARKER}\n{answer}'
    if answer is not None:
        return answer
    return ''


def _sharegpt_tool_call_payload(call: ConversationToolCall) -> dict[str, Any]:
    payload: dict[str, Any] = {
        'id': call.tool_call_id,
        'name': call.tool_name,
        'arguments': call.arguments,
        'schema_version': call.schema_version,
        'call_index': call.call_index,
        'decision_chain_step_ids': list(call.decision_chain_step_ids),
    }
    if call.step_id is not None:
        payload['step_id'] = call.step_id
    return payload


def _sharegpt_turn_binding_fields(turn: DatasetConversationTurn) -> dict[str, Any]:
    """Return explicit step and decision-chain bindings for one message."""

    bindings: dict[str, Any] = {}
    if turn.step_id is not None:
        bindings['step_id'] = turn.step_id
    if turn.decision_chain_step_ids:
        bindings['decision_chain_step_ids'] = list(turn.decision_chain_step_ids)
    return bindings


def _sharegpt_multi_turn_messages(
    conversation: DatasetConversation,
    *,
    instruction: str,
    include_think: bool,
    context: str,
) -> list[dict[str, Any]]:
    """Map ordered canonical turns to the versioned ShareGPT message array.

    Roles map system->system, user->human, assistant->gpt and tool->tool. The
    sample instruction becomes the leading system message only when the
    conversation does not already start with a system turn; otherwise the
    conversation system turn stays the single leading system message and the
    instruction remains in record metadata. Every turn is represented in order
    with no flattening: step/decision-chain bindings, tool calls/results with
    pairing and explicit result provenance, clarification trigger/source
    metadata, and assistant text with the explicit think block when requested.
    """

    messages: list[dict[str, Any]] = []
    turns = conversation.turns
    if instruction and (not turns or turns[0].role is not ConversationTurnRole.SYSTEM):
        messages.append(
            {
                'from': 'system',
                'value': _require_marker_free(instruction, context=context, field='instruction'),
            }
        )
    for turn in turns:
        turn_context = f'{context} turn {turn.turn_id}'
        if turn.role is ConversationTurnRole.SYSTEM:
            assert turn.content is not None
            message = {
                'from': 'system',
                'value': _require_marker_free(
                    turn.content, context=turn_context, field='system content'
                ),
            }
            message.update(_sharegpt_turn_binding_fields(turn))
            messages.append(message)
        elif turn.role is ConversationTurnRole.USER:
            assert turn.question is not None
            message = {
                'from': 'human',
                'value': _require_marker_free(
                    turn.question, context=turn_context, field='question'
                ),
            }
            if turn.clarification is not None:
                message['clarification'] = turn.clarification.model_dump(
                    mode='json', exclude_none=True
                )
            if turn.user_source is not None:
                message['user_source'] = turn.user_source.model_dump(mode='json', exclude_none=True)
            if turn.clarification_trigger_id is not None:
                message['clarification_trigger_id'] = turn.clarification_trigger_id
            message.update(_sharegpt_turn_binding_fields(turn))
            messages.append(message)
        elif turn.role is ConversationTurnRole.ASSISTANT:
            message = {
                'from': 'gpt',
                'value': _render_multi_turn_assistant_value(
                    turn, include_think=include_think, context=context
                ),
            }
            if turn.tool_calls:
                message['tool_calls'] = [
                    _sharegpt_tool_call_payload(call) for call in turn.tool_calls
                ]
            if turn.clarification_trigger_id is not None:
                message['clarification_trigger_id'] = turn.clarification_trigger_id
            message.update(_sharegpt_turn_binding_fields(turn))
            messages.append(message)
        else:
            assert turn.role is ConversationTurnRole.TOOL
            assert turn.content is not None
            message = {
                'from': 'tool',
                'value': turn.content,
                'tool_call_id': turn.tool_call_id,
                'tool_name': turn.tool_name,
                'schema_version': turn.schema_version,
                'call_index': turn.call_index,
                'tool_result_source': (
                    turn.tool_result_source.model_dump(mode='json', exclude_none=True)
                    if turn.tool_result_source is not None
                    else None
                ),
            }
            message.update(_sharegpt_turn_binding_fields(turn))
            messages.append(message)
    return messages


def _multi_turn_scenario_context(sample: DatasetSample) -> str:
    scenario_context = sample.scenario_context
    if scenario_context:
        return _require_marker_free(
            scenario_context, context=sample.sample_id, field='scenario_context'
        )
    return scenario_context


def _multi_turn_export_metadata(
    sample: DatasetSample,
    conversation: DatasetConversation,
    *,
    schema_version: str,
    include_think: bool,
    instruction: str | None = None,
) -> dict[str, Any]:
    metadata = _metadata(sample, schema_version, include_think=include_think)
    resolved_instruction = _instruction_text(sample, override=instruction)
    question = _require_marker_free(sample.question, context=sample.sample_id, field='question')
    answer = _require_marker_free(sample.answer, context=sample.sample_id, field='answer')
    scenario_context = _multi_turn_scenario_context(sample)
    metadata.update(
        {
            'output_mode': ConversationMode.MULTI_TURN.value,
            'conversation_schema_version': conversation.schema_version,
            'conversation': conversation.model_dump(mode='json', exclude_none=True),
            'clarification_enabled': conversation.clarification_enabled,
            'graph_scope': conversation.graph_scope,
            'instruction': resolved_instruction,
            'scenario_context': scenario_context,
            'question': question,
            'answer': answer,
        }
    )
    if include_think and sample.think is not None:
        metadata['think'] = _require_marker_free(
            sample.think, context=sample.sample_id, field='think'
        )
    for key in (
        'clarification_contract_version',
        'clarification_triggers',
        'clarification_evaluations',
    ):
        if key in sample.metadata:
            value = sample.metadata[key]
            if not include_think:
                value = _scrub_think_metadata(value)
            metadata[key] = value
    return metadata


def _sharegpt_multi_turn_metadata(
    sample: DatasetSample,
    conversation: DatasetConversation,
    *,
    include_think: bool,
) -> dict[str, Any]:
    return _multi_turn_export_metadata(
        sample,
        conversation,
        schema_version=SHAREGPT_MULTI_TURN_SCHEMA_VERSION,
        include_think=include_think,
    )


def _alpaca_multi_turn_fields(
    conversation: DatasetConversation,
    *,
    instruction: str,
    include_think: bool,
    scenario_context: str,
    context: str,
) -> dict[str, str]:
    """Project a canonical conversation to Alpaca instruction/input/output fields.

    Prior messages reuse the ordered ShareGPT turn projection exactly, including
    tool calls/results/provenance, clarification metadata, step and chain
    bindings, and the explicit think policy. They are carried with the scenario
    context as deterministic compact JSON in ``input``; the final assistant
    value becomes ``output``.
    """

    messages = _sharegpt_multi_turn_messages(
        conversation,
        instruction=instruction,
        include_think=include_think,
        context=context,
    )
    if not messages or messages[-1].get('from') != 'gpt':
        raise DatasetValidationError(
            f'{context}: multi-turn conversation must end with a final assistant message'
        )
    input_payload = {
        'messages': messages[:-1],
        'scenario_context': scenario_context,
    }
    input_text = _strict_json_dumps(
        input_payload,
        context=f'{context}: Alpaca multi-turn input',
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    )
    return {
        'instruction': instruction,
        'input': input_text,
        'output': messages[-1]['value'],
    }


def _alpaca_multi_turn_training_projection(
    sample: DatasetSample, include_think: bool, *, instruction: str | None = None
) -> dict[str, str]:
    conversation = _prepared_multi_turn_conversation(sample, include_think=include_think)
    return _alpaca_multi_turn_fields(
        conversation,
        instruction=_instruction_text(sample, override=instruction),
        include_think=include_think,
        scenario_context=_multi_turn_scenario_context(sample),
        context=sample.sample_id,
    )


def _sharegpt_multi_turn_training_projection(
    sample: DatasetSample, include_think: bool
) -> dict[str, Any]:
    conversation = _prepared_multi_turn_conversation(sample, include_think=include_think)
    return {
        'conversations': _sharegpt_multi_turn_messages(
            conversation,
            instruction=_instruction_text(sample),
            include_think=include_think,
            context=sample.sample_id,
        )
    }


def _sharegpt_message_mismatch_reason(actual: Any, expected: list[dict[str, Any]]) -> str:
    if not isinstance(actual, list):
        return 'conversations must be a list'
    if len(actual) != len(expected):
        return f'turn count {len(actual)} does not match {len(expected)}'
    for position, (got, want) in enumerate(zip(actual, expected, strict=True)):
        if not isinstance(got, dict):
            return f'turn {position} must be an object'
        for key in sorted(set(got) | set(want)):
            if key not in got:
                return f'turn {position} missing field {key}'
            if key not in want:
                return f'turn {position} unexpected field {key}'
            if got[key] != want[key]:
                return f'turn {position} {key} does not match the canonical conversation'
    return 'message content does not match the canonical conversation'


def _validate_multi_turn_metadata_and_conversation(
    record: dict[str, Any],
    metadata: dict[str, Any],
    *,
    context: str,
) -> tuple[DatasetConversation, bool, str, str]:
    include_think = metadata['include_think']
    if metadata.get('output_mode') != ConversationMode.MULTI_TURN.value:
        raise DatasetValidationError(f'{context} metadata.output_mode must be multi_turn')
    raw_conversation = metadata.get('conversation')
    if not isinstance(raw_conversation, Mapping):
        raise DatasetValidationError(f'{context} metadata.conversation must be an object')
    try:
        conversation = DatasetConversation.model_validate(dict(raw_conversation))
    except (ValidationError, ValueError) as error:
        raise DatasetValidationError(
            f'{context} metadata.conversation is invalid: {error}'
        ) from error
    if metadata.get('conversation_schema_version') != conversation.schema_version:
        raise DatasetValidationError(
            f'{context} metadata.conversation_schema_version must match metadata.conversation'
        )
    clarification_enabled = metadata.get('clarification_enabled')
    if not isinstance(clarification_enabled, bool):
        raise DatasetValidationError(f'{context} metadata.clarification_enabled must be a boolean')
    if clarification_enabled != conversation.clarification_enabled:
        raise DatasetValidationError(
            f'{context} metadata.clarification_enabled must match metadata.conversation'
        )
    graph_scope = metadata.get('graph_scope')
    if not _is_nonblank(graph_scope) or graph_scope != conversation.graph_scope:
        raise DatasetValidationError(
            f'{context} metadata.graph_scope must match metadata.conversation graph_scope'
        )
    if (
        metadata.get('scenario_id') != conversation.scenario_id
        or metadata.get('scenario_version') != conversation.scenario_version
    ):
        raise DatasetValidationError(
            f'{context} scenario id/version must match metadata.conversation'
        )
    provenance = metadata.get('provenance')
    if (
        not isinstance(provenance, Mapping)
        or provenance.get('scenario_snapshot_id') != conversation.scenario_snapshot_id
    ):
        raise DatasetValidationError(
            f'{context} metadata.provenance scenario_snapshot_id must match metadata.conversation'
        )
    question = metadata.get('question')
    answer = metadata.get('answer')
    initial_user = next(
        (turn for turn in conversation.turns if turn.role is ConversationTurnRole.USER),
        None,
    )
    if initial_user is None or not _is_nonblank(question) or question != initial_user.question:
        raise DatasetValidationError(
            f'{context} metadata.question must match the initial user turn'
        )
    if not _is_nonblank(answer) or answer != conversation.turns[-1].answer:
        raise DatasetValidationError(
            f'{context} metadata.answer must match the final assistant turn'
        )
    if conversation.turns[-1].tool_calls:
        raise DatasetValidationError(
            f'{context} final assistant turn must be a final answer without tool calls'
        )
    instruction = metadata.get('instruction')
    if not isinstance(instruction, str):
        raise DatasetValidationError(f'{context} metadata.instruction must be a string')
    if instruction:
        _require_marker_free(instruction, context=context, field='metadata.instruction')
    scenario_context = metadata.get('scenario_context')
    if not isinstance(scenario_context, str):
        raise DatasetValidationError(f'{context} metadata.scenario_context must be a string')
    if scenario_context:
        _require_marker_free(scenario_context, context=context, field='metadata.scenario_context')
    final_turn = conversation.turns[-1]
    if not include_think:
        if conversation.include_think:
            raise DatasetValidationError(
                f'{context} conversation.include_think must be false when metadata.include_think '
                'is false'
            )
        if 'think' in metadata:
            raise DatasetValidationError(
                f'{context} metadata.think is not allowed when include_think is false'
            )
        if _contains_reserved_think_marker(record):
            raise DatasetValidationError(
                f'{context}: record contains a think boundary but metadata.include_think is false'
            )
    else:
        if conversation.include_think:
            if (
                'think' not in metadata
                or not _is_nonblank(metadata.get('think'))
                or metadata.get('think') != final_turn.think
            ):
                raise DatasetValidationError(
                    f'{context} metadata.think must match the final assistant turn think'
                )
        elif 'think' in metadata:
            raise DatasetValidationError(
                f'{context} metadata.think requires conversation.include_think enabled'
            )
    raw_evidence_refs = metadata.get('evidence_refs')
    declared_evidence: dict[tuple[str, str], EvidenceRef] = {}
    if isinstance(raw_evidence_refs, list):
        for raw_reference in raw_evidence_refs:
            try:
                parsed_reference = EvidenceRef.model_validate(raw_reference)
            except ValidationError as error:
                raise DatasetValidationError(
                    f'{context}: evidence_refs contains an invalid evidence reference: {error}'
                ) from error
            declared_evidence[(parsed_reference.kind, parsed_reference.source_id)] = (
                parsed_reference
            )
    for turn in conversation.turns:
        for reference in turn.evidence:
            _validate_evidence_reference_payload(
                reference.model_dump(mode='json'),
                context=f'{context} turn {turn.turn_id} evidence',
            )
            expected_reference = declared_evidence.get((reference.kind, reference.source_id))
            if expected_reference is None or expected_reference != reference:
                raise DatasetValidationError(
                    f'{context}: conversation turn evidence must match declared evidence'
                )
        for label, stage in (
            ('think_provenance', turn.think_provenance),
            ('answer_provenance', turn.answer_provenance),
        ):
            if stage is not None and (
                not _is_nonblank(stage.model_id) or not _is_nonblank(stage.prompt_version)
            ):
                raise DatasetValidationError(
                    f'{context}: turn {turn.turn_id} {label} requires nonblank model_id and '
                    'prompt_version'
                )
            if stage is not None and _has_non_finite_json_number(stage.parameters):
                raise DatasetValidationError(
                    f'{context}: turn {turn.turn_id} {label} parameters must not contain '
                    'non-finite JSON numbers (NaN or Infinity)'
                )
    if 'clarification_contract_version' in metadata and (
        metadata['clarification_contract_version'] != CLARIFICATION_CONTRACT_VERSION
    ):
        raise DatasetValidationError(
            f'{context} clarification_contract_version must be {CLARIFICATION_CONTRACT_VERSION}'
        )
    if 'clarification_triggers' in metadata:
        raw_triggers = metadata['clarification_triggers']
        if not isinstance(raw_triggers, list) or any(
            not isinstance(item, Mapping) for item in raw_triggers
        ):
            raise DatasetValidationError(
                f'{context} metadata.clarification_triggers must be a list of objects'
            )
        trigger_ids: list[str] = []
        for raw_trigger in raw_triggers:
            trigger_id = raw_trigger.get('trigger_id')
            if not _is_nonblank(trigger_id) or trigger_id in trigger_ids:
                raise DatasetValidationError(
                    f'{context} metadata.clarification_triggers require unique nonblank trigger_id'
                )
            trigger_ids.append(trigger_id)
        conversation_trigger_ids = {
            turn.clarification_trigger_id
            for turn in conversation.turns
            if turn.clarification_trigger_id is not None
        }
        if not conversation_trigger_ids.issubset(trigger_ids):
            raise DatasetValidationError(
                f'{context}: conversation clarification triggers must match '
                'metadata.clarification_triggers'
            )
    return conversation, include_think, instruction, scenario_context


def _validate_sharegpt_multi_turn_record(
    record: dict[str, Any],
    *,
    index: int,
    require_approved: bool,
    seen_sample_ids: set[str],
) -> None:
    context = f'ShareGPT record {index}'
    metadata = _require_schema_metadata(
        record,
        schema_versions=(SHAREGPT_MULTI_TURN_SCHEMA_VERSION,),
        index=index,
    )
    _validate_jsonl_metadata(
        metadata,
        context=context,
        require_approved=require_approved,
        seen_sample_ids=seen_sample_ids,
    )
    conversation, include_think, instruction, _ = _validate_multi_turn_metadata_and_conversation(
        record, metadata, context=context
    )
    conversations = record.get('conversations')
    expected_messages = _sharegpt_multi_turn_messages(
        conversation,
        instruction=instruction,
        include_think=include_think,
        context=context,
    )
    if conversations != expected_messages:
        reason = _sharegpt_message_mismatch_reason(conversations, expected_messages)
        raise DatasetValidationError(
            f'{context} conversations must preserve ordered turns, roles, tool pairing, '
            f'clarification provenance and think policy exactly: {reason}'
        )


def _validate_alpaca_multi_turn_record(
    record: dict[str, Any],
    *,
    index: int,
    require_approved: bool,
    seen_sample_ids: set[str],
) -> None:
    context = f'Alpaca record {index}'
    if any(not isinstance(record.get(field), str) for field in ('instruction', 'input', 'output')):
        raise DatasetValidationError(f'{context} text fields must be strings')
    metadata = _require_schema_metadata(
        record,
        schema_versions=(ALPACA_MULTI_TURN_SCHEMA_VERSION,),
        index=index,
    )
    _validate_jsonl_metadata(
        metadata,
        context=context,
        require_approved=require_approved,
        seen_sample_ids=seen_sample_ids,
    )
    conversation, include_think, instruction, scenario_context = (
        _validate_multi_turn_metadata_and_conversation(record, metadata, context=context)
    )
    expected_fields = _alpaca_multi_turn_fields(
        conversation,
        instruction=instruction,
        include_think=include_think,
        scenario_context=scenario_context,
        context=context,
    )
    if record['instruction'] != expected_fields['instruction']:
        raise DatasetValidationError(
            f'{context} instruction must match metadata.instruction and the projected '
            'leading system message'
        )
    if record['input'] != expected_fields['input']:
        raise DatasetValidationError(
            f'{context} input must match the deterministic prior-message and '
            'scenario_context projection'
        )
    if record['output'] != expected_fields['output']:
        raise DatasetValidationError(
            f'{context} output must match the final assistant projection and think policy'
        )


TRAINING_CONTENT_FORMATS = frozenset(
    {
        'alpaca',
        'sharegpt',
        'grpo',
        'dpo',
        'llamafactory_sft',
        'llamafactory_dpo',
    }
)


def training_content_projection(
    sample: DatasetSample,
    *,
    format_name: str,
    include_think: bool,
    instruction: str | None = None,
) -> Any:
    """Return exactly the model-visible fields one export format trains on.

    The projection mirrors the exporters' field rendering so the duplicate gate
    compares what a trainer consumes rather than raw format-neutral sample
    fields. It never builds or decodes an export artifact. ``instruction``
    mirrors the Alpaca-family export override.
    """

    if format_name not in TRAINING_CONTENT_FORMATS:
        raise DatasetValidationError(f'unsupported dataset export format: {format_name}')
    validate_export_sample_format(sample, format_name=format_name)
    if format_name == 'alpaca':
        if _is_multi_turn_export_sample(sample):
            return _alpaca_multi_turn_training_projection(
                sample, include_think, instruction=instruction
            )
        return _alpaca_training_fields(sample, include_think, instruction=instruction)
    if format_name == 'llamafactory_sft':
        return _alpaca_training_fields(sample, include_think, instruction=instruction)
    if format_name == 'sharegpt':
        if _is_multi_turn_export_sample(sample):
            return _sharegpt_multi_turn_training_projection(sample, include_think)
        return _sharegpt_training_fields(sample, include_think)
    if format_name in {'dpo', 'llamafactory_dpo'}:
        return _dpo_training_fields(sample, include_think)
    return _grpo_training_fields(sample, include_think)


class SftAlpacaExporter:
    schema_version = 'alpaca.single-turn.v4'
    # v3 wrote object keys in insertion order, so the same semantics could
    # render different bytes. v4 canonicalizes object key order; the v3
    # artifacts already persisted and packaged stay readable.
    legacy_schema_versions = ('alpaca.single-turn.v3',)
    readable_schema_versions = (schema_version, *legacy_schema_versions)
    multi_turn_schema_version = ALPACA_MULTI_TURN_SCHEMA_VERSION

    export_format = 'alpaca'

    @classmethod
    def to_records(
        cls,
        samples: Iterable[DatasetSample],
        *,
        include_think: bool = True,
        require_approved: bool = True,
        instruction: str | None = None,
    ) -> list[dict[str, Any]]:
        records = _checked_samples(
            samples, require_approved=require_approved, format_name=cls.export_format
        )
        exported: list[dict[str, Any]] = []
        for sample in records:
            if _is_multi_turn_export_sample(sample):
                conversation = _prepared_multi_turn_conversation(
                    sample, include_think=include_think
                )
                resolved_instruction = _instruction_text(sample, override=instruction)
                record = {
                    **_alpaca_multi_turn_fields(
                        conversation,
                        instruction=resolved_instruction,
                        include_think=include_think,
                        scenario_context=_multi_turn_scenario_context(sample),
                        context=sample.sample_id,
                    ),
                    'metadata': _multi_turn_export_metadata(
                        sample,
                        conversation,
                        schema_version=cls.multi_turn_schema_version,
                        include_think=include_think,
                        instruction=instruction,
                    ),
                }
                format_label = 'Alpaca multi-turn'
            else:
                record = {
                    **_alpaca_training_fields(sample, include_think, instruction=instruction),
                    'metadata': _metadata(sample, cls.schema_version, include_think=include_think),
                }
                format_label = 'Alpaca SFT'
            if not include_think:
                _reject_exported_think_markers(
                    record, context=sample.sample_id, format_name=format_label
                )
            exported.append(record)
        return exported

    @classmethod
    def to_jsonl(cls, samples: Iterable[DatasetSample], **kwargs: Any) -> str:
        return '\n'.join(
            _canonical_jsonl_text(record, context='Alpaca export')
            for record in cls.to_records(samples, **kwargs)
        )


class SftShareGptExporter:
    schema_version = 'sharegpt.single-turn.v4'
    legacy_schema_versions = ('sharegpt.single-turn.v3',)
    readable_schema_versions = (schema_version, *legacy_schema_versions)
    multi_turn_schema_version = SHAREGPT_MULTI_TURN_SCHEMA_VERSION
    export_format = 'sharegpt'

    @classmethod
    def to_records(
        cls,
        samples: Iterable[DatasetSample],
        *,
        include_think: bool = True,
        require_approved: bool = True,
    ) -> list[dict[str, Any]]:
        records = _checked_samples(
            samples, require_approved=require_approved, format_name=cls.export_format
        )
        exported: list[dict[str, Any]] = []
        for sample in records:
            if _is_multi_turn_export_sample(sample):
                conversation = _prepared_multi_turn_conversation(
                    sample, include_think=include_think
                )
                metadata = _sharegpt_multi_turn_metadata(
                    sample, conversation, include_think=include_think
                )
                record = {
                    'conversations': _sharegpt_multi_turn_messages(
                        conversation,
                        instruction=metadata['instruction'],
                        include_think=include_think,
                        context=sample.sample_id,
                    ),
                    'metadata': metadata,
                }
                format_label = 'ShareGPT multi-turn'
            else:
                record = {
                    **_sharegpt_training_fields(sample, include_think),
                    'metadata': _metadata(sample, cls.schema_version, include_think=include_think),
                }
                format_label = 'ShareGPT SFT'
            if not include_think:
                _reject_exported_think_markers(
                    record, context=sample.sample_id, format_name=format_label
                )
            exported.append(record)
        return exported

    @classmethod
    def to_jsonl(cls, samples: Iterable[DatasetSample], **kwargs: Any) -> str:
        return '\n'.join(
            _canonical_jsonl_text(record, context='ShareGPT export')
            for record in cls.to_records(samples, **kwargs)
        )


# Bounds for GRPO Parquet writing.
#
# The established writer materializes Python rows, an Arrow table and the
# compressed buffer, so it is bounded on both sides of the conversion:
#
# - Rendered rows are measured as compact UTF-8 JSON while they are produced
#   and stopped at ``GRPO_MAX_RENDERED_BYTES``. The budget is twice the 64 MiB
#   artifact cap because Parquet compresses text (measured on the repository's
#   GRPO fixtures: about 1.9x for ordinary rows and 4x for highly repetitive
#   text); beyond it the request fails with the same clean error family as an
#   oversized artifact instead of building an unbounded Python row list.
# - The Parquet sink refuses to buffer more than the artifact cap, so the
#   compressed output can never exceed the limit even before the final check.
#
# Peak working memory is therefore bounded by the rendered budget, one Arrow
# table copy of those rows, and the capped output buffer. The single-row-group
# writer is unchanged; only the typed locator struct gained the nullable DOCX
# part columns in ``grpo.parquet.v8``.
GRPO_MAX_RENDERED_BYTES = DATASET_MAX_MATERIALIZED_BYTES
GRPO_MAX_ARTIFACT_BYTES = 64 * 1024 * 1024


class _BoundedByteSink:
    """File-like byte sink for pyarrow that enforces a byte budget while writing."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._buffer = bytearray()
        self.closed = False

    def write(self, data: bytes) -> int:
        if len(self._buffer) + len(data) > self._limit:
            raise DatasetBudgetExceeded(
                f'GRPO Parquet export exceeds the allowed artifact size of {self._limit} bytes'
            )
        self._buffer += data
        return len(data)

    def close(self) -> None:
        self.closed = True

    def getvalue(self) -> bytes:
        return bytes(self._buffer)


class GrpoExporter:
    schema_version = 'grpo.parquet.v9'
    # Historical artifacts stay readable. v8 is the last schema written before
    # per-completion reward association fields were added.
    legacy_schema_versions = ('grpo.parquet.v8', 'grpo.parquet.v7')
    readable_schema_versions = (schema_version, *legacy_schema_versions)
    export_format = 'grpo'

    @classmethod
    def arrow_schema(cls, pa: Any, *, schema_version: str | None = None) -> Any:
        version = cls.schema_version if schema_version is None else schema_version
        if version not in cls.readable_schema_versions:
            raise ValueError(f'unsupported GRPO Parquet schema version: {version}')
        is_v9 = version == 'grpo.parquet.v9'
        is_v7 = version == 'grpo.parquet.v7'

        rubric_fields = [
            ('version', pa.string()),
            ('dimensions', pa.map_(pa.string(), pa.string())),
            ('weights', pa.map_(pa.string(), pa.float64())),
            ('minimum_score', pa.float64()),
        ]
        if is_v9:
            rubric_fields = [
                ('rubric_id', pa.string()),
                ('rubric_hash', pa.string()),
            ] + rubric_fields
        rubric_type = pa.struct(rubric_fields)

        reward_fields = [
            ('total', pa.float64()),
            ('dimensions', pa.map_(pa.string(), pa.float64())),
            ('rationale', pa.string()),
            ('reward_model_version', pa.string()),
        ]
        if is_v9:
            reward_fields.extend(
                [
                    ('completion_id', pa.string()),
                    ('prompt', pa.string()),
                    ('prompt_id', pa.string()),
                    ('rubric_id', pa.string()),
                    ('rubric_version', pa.string()),
                    ('rubric_hash', pa.string()),
                    ('teacher_scoring', pa.map_(pa.string(), pa.string())),
                    ('status', pa.string()),
                ]
            )
        reward_type = pa.struct(reward_fields)

        completion_fields = [
            ('completion_id', pa.string()),
            ('text', pa.string()),
            ('reward', reward_type),
        ]
        if is_v9:
            completion_fields.append(('reward_status', pa.string()))
        completion_type = pa.struct(completion_fields)

        locator_fields = [
            ('kind', pa.string()),
            ('block_start', pa.int64()),
            ('block_end', pa.int64()),
            ('char_start', pa.int64()),
            ('char_end', pa.int64()),
            ('page_start', pa.int64()),
            ('page_end', pa.int64()),
            ('section_path', pa.list_(pa.string())),
            ('table_index', pa.int64()),
            ('row_index', pa.int64()),
            ('enrichment_model_ids', pa.list_(pa.string())),
        ]
        if not is_v7:
            locator_fields.extend(
                [
                    ('part_path', pa.string()),
                    ('part_role', pa.string()),
                ]
            )
        locator_type = pa.struct(locator_fields)
        evidence_type = pa.struct(
            [
                ('kind', pa.string()),
                ('source_id', pa.string()),
                ('document_id', pa.string()),
                ('source_title', pa.string()),
                ('page_start', pa.int64()),
                ('page_end', pa.int64()),
                ('source_locators', pa.list_(locator_type)),
                ('field_path', pa.string()),
                ('excerpt', pa.string()),
                ('file_sha256', pa.string()),
                ('chunk_id', pa.string()),
                ('chunk_sha256', pa.string()),
                ('parser_version', pa.string()),
                ('chunking_strategy_version', pa.string()),
                ('enrichment_model_ids', pa.list_(pa.string())),
                ('episode_source_ids', pa.list_(pa.string())),
                ('relation_name', pa.string()),
                ('source_node_uuid', pa.string()),
                ('target_node_uuid', pa.string()),
                ('author', pa.string()),
                ('source_url', pa.string()),
                ('authorization_note', pa.string()),
                ('usage_note', pa.string()),
            ]
        )
        provenance_type = pa.struct(
            [
                ('graph_version', pa.string()),
                ('scenario_snapshot_id', pa.string()),
                ('model_id', pa.string()),
                ('prompt_version', pa.string()),
                ('generator_version', pa.string()),
                ('schema_version', pa.string()),
                ('generation_stages_json', pa.string()),
            ]
        )
        return pa.schema(
            [
                ('sample_id', pa.string()),
                ('prompt', pa.string()),
                ('scenario_id', pa.string()),
                ('scenario_version', pa.string()),
                ('rubric', rubric_type),
                ('completions', pa.list_(completion_type)),
                ('evidence_refs', pa.list_(evidence_type)),
                ('provenance', provenance_type),
                ('status', pa.string()),
                ('review_reason', pa.string()),
            ],
            metadata={b'schema_version': version.encode('ascii')},
        )

    @staticmethod
    def _validate_reward_links(
        reward: RewardScore,
        *,
        context: str,
        completion_id: str,
        prompt_text: str,
        sample_id: str,
        rubric_id: str,
        rubric_version: str,
        rubric_hash: str,
    ) -> None:
        checks = (
            ('completion_id', reward.completion_id, completion_id, 'completion'),
            ('prompt', reward.prompt, prompt_text, 'record prompt'),
            ('prompt_id', reward.prompt_id, sample_id, 'record sample_id'),
            ('rubric_id', reward.rubric_id, rubric_id, 'record rubric'),
            ('rubric_version', reward.rubric_version, rubric_version, 'record rubric'),
            ('rubric_hash', reward.rubric_hash, rubric_hash, 'record rubric'),
        )
        for field, supplied, expected, label in checks:
            if supplied is not None and supplied != expected:
                raise DatasetValidationError(f'{context}: reward {field} must match the {label}')

    @staticmethod
    def _resolve_reward_teacher_scoring(
        reward: RewardScore,
        *,
        metadata_teacher_scoring: Mapping[str, Any] | None,
        expected_model_id: str,
        rubric_version: str,
        context: str,
    ) -> dict[str, str]:
        reward_teacher_scoring: dict[str, Any] | None = None
        if reward.teacher_scoring is not None:
            reward_teacher_scoring = validate_teacher_scoring_provenance(
                reward.teacher_scoring,
                rubric_version=rubric_version,
                context=context,
                label='reward teacher_scoring',
                expected_model_id=expected_model_id,
                string_map=True,
            )
        if metadata_teacher_scoring is not None:
            metadata_validated = validate_teacher_scoring_provenance(
                metadata_teacher_scoring,
                rubric_version=rubric_version,
                context=context,
                label='teacher_scoring',
                expected_model_id=expected_model_id,
                string_map=True,
            )
            if reward_teacher_scoring is not None and reward_teacher_scoring != metadata_validated:
                raise DatasetValidationError(
                    f'{context}: reward teacher_scoring must match sample teacher_scoring'
                )
            return reward_teacher_scoring or metadata_validated
        if reward_teacher_scoring is None:
            raise DatasetValidationError(
                f'{context}: teacher_scoring provenance is required for a GRPO reward'
            )
        return reward_teacher_scoring

    @classmethod
    def _render_row(cls, sample: DatasetSample, *, include_think: bool) -> dict[str, Any]:
        if sample.rubric is None:
            raise DatasetValidationError(f'{sample.sample_id}: rubric is required for GRPO')
        if not sample.completions:
            raise DatasetValidationError(
                f'{sample.sample_id}: at least one rewarded completion is required for GRPO'
            )
        normalized_weights = _validate_rubric_model(sample.rubric, sample_id=sample.sample_id)
        _validate_completion_ids(sample.completions, sample_id=sample.sample_id)
        rubric_payload = sample.rubric.model_dump(mode='json')
        computed_rubric_hash = grpo_rubric_hash(rubric_payload)
        if (
            sample.rubric.rubric_hash is not None
            and sample.rubric.rubric_hash != computed_rubric_hash
        ):
            raise DatasetValidationError(
                f'{sample.sample_id}: rubric_hash does not match the rubric content'
            )
        rubric_id = sample.rubric.rubric_id or sample.rubric.version
        rubric_payload['rubric_id'] = rubric_id
        rubric_payload['rubric_hash'] = computed_rubric_hash
        prompt_text = _join_input(sample)

        metadata_teacher_scoring: dict[str, Any] | None = None
        if (
            'teacher_scoring' in sample.metadata
            and sample.metadata.get('teacher_scoring') is not None
        ):
            metadata_teacher_scoring = validate_teacher_scoring_provenance(
                sample.metadata.get('teacher_scoring'),
                rubric_version=sample.rubric.version,
                context=sample.sample_id,
                label='teacher_scoring',
                string_map=True,
            )

        completions: list[dict[str, Any]] = []
        for completion in sample.completions:
            context = f'{sample.sample_id} completion {completion.completion_id}'
            if completion.reward is None:
                reward_status = completion.reward_status or GRPO_REWARD_STATUS_MISSING
                if reward_status not in GRPO_ABSENT_REWARD_STATUSES:
                    raise DatasetValidationError(
                        f'{context}: a completion without a reward requires an absent reward_status'
                    )
                completions.append(
                    {
                        'completion_id': completion.completion_id,
                        'text': _render_candidate(
                            completion, include_think, context=sample.sample_id
                        ),
                        'reward': None,
                        'reward_status': reward_status,
                    }
                )
                continue
            _validate_completion_reward(
                sample,
                completion,
                normalized_weights=normalized_weights,
                context=context,
            )
            reward = completion.reward
            if reward is None:
                raise DatasetValidationError(f'{context}: completion reward is required')
            if completion.reward_status not in (None, GRPO_REWARD_STATUS_VALID):
                raise DatasetValidationError(
                    f'{context}: a present reward requires reward_status valid'
                )
            if reward.status not in (None, GRPO_REWARD_STATUS_VALID):
                raise DatasetValidationError(f'{context}: a present reward requires status valid')
            cls._validate_reward_links(
                reward,
                context=context,
                completion_id=completion.completion_id,
                prompt_text=prompt_text,
                sample_id=sample.sample_id,
                rubric_id=rubric_id,
                rubric_version=sample.rubric.version,
                rubric_hash=computed_rubric_hash,
            )
            teacher_scoring = cls._resolve_reward_teacher_scoring(
                reward,
                metadata_teacher_scoring=metadata_teacher_scoring,
                expected_model_id=reward.reward_model_version,
                rubric_version=sample.rubric.version,
                context=context,
            )
            reward_payload = reward.model_dump(mode='json')
            reward_payload.update(
                {
                    'completion_id': completion.completion_id,
                    'prompt': prompt_text,
                    'prompt_id': sample.sample_id,
                    'rubric_id': rubric_id,
                    'rubric_version': sample.rubric.version,
                    'rubric_hash': computed_rubric_hash,
                    'teacher_scoring': teacher_scoring,
                    'status': GRPO_REWARD_STATUS_VALID,
                }
            )
            completions.append(
                {
                    'completion_id': completion.completion_id,
                    'text': _render_candidate(completion, include_think, context=sample.sample_id),
                    'reward': reward_payload,
                    'reward_status': GRPO_REWARD_STATUS_VALID,
                }
            )
        provenance = _provenance_json_value(
            sample.provenance.model_dump(mode='python'),
            context=f'{sample.sample_id}: provenance generation_stages_json',
        )
        generation_stages = provenance.pop('generation_stages')
        provenance['generation_stages_json'] = _strict_json_dumps(
            generation_stages,
            context=f'{sample.sample_id}: provenance generation_stages_json',
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
        )
        row = {
            'sample_id': sample.sample_id,
            'prompt': prompt_text,
            'scenario_id': sample.scenario_id,
            'scenario_version': sample.scenario_version,
            'rubric': rubric_payload,
            'completions': completions,
            'evidence_refs': [
                {
                    **ref.model_dump(mode='json', exclude={'source_locators'}),
                    'source_locators': [
                        locator.model_dump(mode='json') for locator in ref.source_locators
                    ],
                }
                for ref in sample.evidence
            ],
            'provenance': provenance,
            'status': sample.status.value,
            'review_reason': sample.review_reason,
        }
        # generation_stages_json is encoded above, so this scan covers
        # exactly the strings the Parquet writer receives, including the
        # nested provenance payload.
        if not include_think:
            _reject_exported_think_markers(row, context=sample.sample_id, format_name='GRPO')
        return row

    @classmethod
    def iter_rows(
        cls,
        samples: Iterable[DatasetSample],
        *,
        include_think: bool = True,
        require_approved: bool = True,
        max_rendered_bytes: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield validated GRPO rows while enforcing a rendered-content budget.

        Each row is measured as compact UTF-8 JSON before it is yielded, so a
        caller that converts rows into an Arrow table holds at most
        ``max_rendered_bytes`` of rendered Python data (plus one row).
        """

        budget = GRPO_MAX_RENDERED_BYTES if max_rendered_bytes is None else max_rendered_bytes
        if budget < 1:
            raise ValueError('max_rendered_bytes must be positive')
        seen_sample_ids: set[str] = set()
        rendered_bytes = 0
        exported = False
        for sample in samples:
            exported = True
            validate_sample(sample, require_approved=require_approved)
            validate_export_sample_format(sample, format_name=cls.export_format)
            if sample.sample_id in seen_sample_ids:
                raise DatasetValidationError('sample_id values must be unique within an export')
            seen_sample_ids.add(sample.sample_id)
            row = cls._render_row(sample, include_think=include_think)
            rendered_bytes += len(
                _strict_json_dumps(
                    row,
                    context=f'{sample.sample_id}: GRPO export row',
                    ensure_ascii=False,
                ).encode('utf-8')
            )
            if rendered_bytes > budget:
                raise DatasetBudgetExceeded(
                    'GRPO export rendered content exceeds the allowed working set of '
                    f'{budget} bytes; narrow the export or choose a smaller format'
                )
            yield row
        if not exported:
            raise DatasetValidationError('export must contain at least one sample')

    @classmethod
    def to_rows(
        cls,
        samples: Iterable[DatasetSample],
        *,
        include_think: bool = True,
        require_approved: bool = True,
        max_rendered_bytes: int | None = None,
    ) -> list[dict[str, Any]]:
        return list(
            cls.iter_rows(
                samples,
                include_think=include_think,
                require_approved=require_approved,
                max_rendered_bytes=max_rendered_bytes,
            )
        )

    @classmethod
    def to_parquet_bytes(
        cls,
        samples: Iterable[DatasetSample],
        *,
        include_think: bool = True,
        require_approved: bool = True,
        max_rendered_bytes: int | None = None,
        max_bytes: int | None = None,
    ) -> bytes:
        """Serialize GRPO rows to Parquet with a stable, typed nested schema.

        Rows are measured against ``GRPO_MAX_RENDERED_BYTES`` (or
        ``max_rendered_bytes``) while they are rendered, and the Parquet sink is
        capped at ``GRPO_MAX_ARTIFACT_BYTES`` (or ``max_bytes``) while writing,
        so neither the Python rows nor the compressed buffer is unbounded. The
        established single-row-group writer is kept; ``grpo.parquet.v8`` adds
        nullable DOCX part columns to the typed locator struct.
        """

        artifact_limit = GRPO_MAX_ARTIFACT_BYTES if max_bytes is None else max_bytes
        if artifact_limit < 1:
            raise ValueError('max_bytes must be positive')
        # Validate and render the rows before requiring the optional dependency,
        # so invalid input (for example an empty export) reports its own error
        # even when pyarrow is not installed.
        rows = cls.to_rows(
            samples,
            include_think=include_think,
            require_approved=require_approved,
            max_rendered_bytes=max_rendered_bytes,
        )
        try:
            import pyarrow as pa  # pyright: ignore[reportMissingImports]
            import pyarrow.parquet as parquet  # pyright: ignore[reportMissingImports]
        except ImportError as exc:
            raise RuntimeError(
                'GRPO Parquet export requires the optional pyarrow dependency'
            ) from exc

        schema = cls.arrow_schema(pa)
        table = pa.Table.from_pylist(rows, schema=schema)
        sink = _BoundedByteSink(artifact_limit)
        output = pa.PythonFile(sink, mode='w')
        try:
            parquet.write_table(table, output)
        finally:
            output.close()
        return sink.getvalue()


class DpoExporter:
    schema_version = 'dpo.preference.v5'
    # v3/v4 allowed blank system strings. They remain readable and normalize
    # that old no-system value to null; v5 rejects it at the trust boundary.
    legacy_schema_versions = ('dpo.preference.v4', 'dpo.preference.v3')
    readable_schema_versions = (schema_version, *legacy_schema_versions)
    export_format = 'dpo'

    @classmethod
    def to_records(
        cls,
        samples: Iterable[DatasetSample],
        *,
        include_think: bool = True,
        require_approved: bool = True,
    ) -> list[dict[str, Any]]:
        records = _checked_samples(
            samples, require_approved=require_approved, format_name=cls.export_format
        )
        result: list[dict[str, Any]] = []
        for sample in records:
            chosen, rejected, rubric = _resolve_dpo_preference(sample)
            metadata = _metadata(sample, cls.schema_version, include_think=include_think)
            metadata['rubric'] = rubric.model_dump(mode='json')
            rewards: list[dict[str, Any]] = []
            for completion in sample.completions:
                reward = _require_completion_reward(
                    completion,
                    context=f'{sample.sample_id} completion {completion.completion_id}',
                )
                rewards.append(
                    {
                        'completion_id': completion.completion_id,
                        'total': reward.total,
                        'dimensions': dict(reward.dimensions),
                        'rationale': reward.rationale,
                        'reward_model_version': reward.reward_model_version,
                    }
                )
            metadata['rewards'] = rewards
            record = {
                **_render_dpo_fields(sample, chosen, rejected, include_think),
                'metadata': metadata,
            }
            if not include_think:
                _reject_exported_think_markers(record, context=sample.sample_id, format_name='DPO')
            result.append(record)
        return result

    @classmethod
    def to_jsonl(cls, samples: Iterable[DatasetSample], **kwargs: Any) -> str:
        return '\n'.join(
            _canonical_jsonl_text(record, context='DPO export')
            for record in cls.to_records(samples, **kwargs)
        )


LLAMAFACTORY_DATA_FILE = 'data.jsonl'
LLAMAFACTORY_LEGACY_DATA_FILE = 'data.json'
LLAMAFACTORY_DATASET_INFO_FILE = 'dataset_info.json'
LLAMAFACTORY_SFT_DATASET_NAME = 'graphiti_sft'
LLAMAFACTORY_DPO_DATASET_NAME = 'graphiti_dpo'
# Resource bounds for both legacy and v2 LLaMA-Factory packages. dataset_info.json is
# metadata-only and gets a smaller cap than training data. Only STORED and DEFLATED
# members are accepted because bounded streaming is portable across supported Python
# versions; project writers emit DEFLATED. Declared sizes and compression methods are
# checked before member decompression, then size limits are enforced again while
# streaming chunks through ZipExtFile so CRC-32 validation still runs. These bounds
# apply to member reads after ZipFile parses the container metadata, which is itself
# capped by the input bound. The input cap leaves headroom for ZIP overhead so valid
# writer output within expanded caps stays readable. No compression-ratio cap is
# applied: valid repetitive content remains readable.
LLAMAFACTORY_MAX_INPUT_BYTES = DATASET_MAX_INPUT_BYTES
LLAMAFACTORY_MAX_DATASET_INFO_BYTES = 1 * 1024 * 1024
LLAMAFACTORY_MAX_DATA_BYTES = 64 * 1024 * 1024
LLAMAFACTORY_MAX_UNCOMPRESSED_BYTES = (
    LLAMAFACTORY_MAX_DATA_BYTES + LLAMAFACTORY_MAX_DATASET_INFO_BYTES
)
LLAMAFACTORY_READ_CHUNK_BYTES = 64 * 1024
LLAMAFACTORY_SUPPORTED_COMPRESSION_METHODS = frozenset({ZIP_STORED, ZIP_DEFLATED})


# The same sample ``instruction`` reaches a different LLaMA-Factory role in
# each format, and both mappings are established versioned contracts:
# - SFT: instruction -> ``instruction`` -> the ``prompt`` column. LLaMA-Factory's
#   default SFT template renders prompt content as the user turn, and the SFT
#   record has no system column.
# - DPO: instruction -> ``system``. The ``prompt`` column carries the question
#   (with scenario context) and the system column carries the instruction.
# Keep this distinction documented in the export UI and help manual; do not add
# a SFT system mapping without a versioned schema change.
def _llamafactory_sft_dataset_info(data_file: str) -> dict[str, Any]:
    return {
        LLAMAFACTORY_SFT_DATASET_NAME: {
            'file_name': data_file,
            'columns': {
                'prompt': 'instruction',
                'query': 'input',
                'response': 'output',
            },
        }
    }


def _llamafactory_dpo_dataset_info(data_file: str) -> dict[str, Any]:
    return {
        LLAMAFACTORY_DPO_DATASET_NAME: {
            'file_name': data_file,
            'ranking': True,
            'columns': {
                'prompt': 'prompt',
                'chosen': 'chosen',
                'rejected': 'rejected',
                'system': 'system',
            },
        }
    }


def _llamafactory_jsonl_bytes(records: list[dict[str, Any]]) -> bytes:
    return '\n'.join(
        _strict_json_dumps(
            record,
            context='LLaMA-Factory JSONL export',
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
        )
        for record in records
    ).encode('utf-8')


def _llamafactory_v2_records(records: list[dict[str, Any]], *, dpo: bool) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for record in records:
        metadata = record['metadata']
        payload = {key: value for key, value in record.items() if key != 'metadata'}
        if dpo and payload.get('system') is None:
            payload['system'] = ''
        payload['metadata_json'] = _canonical_json_text(metadata)
        result.append(payload)
    return result


def _llamafactory_data_bytes(
    records: Iterable[dict[str, Any]], *, dpo: bool, format_name: str
) -> bytes:
    """Render the ``data.jsonl`` member incrementally under its established cap.

    Each record is converted to its v2 payload and serialized on its own, so an
    oversized package fails at the first record beyond ``LLAMAFACTORY_MAX_DATA_BYTES``
    instead of after joining the whole member in memory.
    """

    buffer = bytearray()
    total = 0
    for record in records:
        payload = _llamafactory_v2_records([record], dpo=dpo)[0]
        encoded = _strict_json_dumps(
            payload,
            context=f'{format_name} JSONL export',
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
        ).encode('utf-8')
        total += len(encoded) + (1 if buffer else 0)
        if total > LLAMAFACTORY_MAX_DATA_BYTES:
            raise DatasetValidationError(
                f'{format_name} ZIP package member {LLAMAFACTORY_DATA_FILE} '
                'exceeds the allowed size'
            )
        if buffer:
            buffer += b'\n'
        buffer += encoded
    return bytes(buffer)


def _llamafactory_zip_bytes(
    data: bytes, dataset_info: dict[str, Any], *, format_name: str = 'LLaMA-Factory'
) -> bytes:
    """Build a deterministic LLaMA-Factory ZIP package containing JSON documents."""

    info_bytes = _strict_json_dumps(
        dataset_info,
        context=f'{format_name} {LLAMAFACTORY_DATASET_INFO_FILE}',
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    ).encode('utf-8')
    if len(data) > LLAMAFACTORY_MAX_DATA_BYTES:
        raise DatasetValidationError(
            f'{format_name} ZIP package member {LLAMAFACTORY_DATA_FILE} exceeds the allowed size'
        )
    if len(info_bytes) > LLAMAFACTORY_MAX_DATASET_INFO_BYTES:
        raise DatasetValidationError(
            f'{format_name} ZIP package member {LLAMAFACTORY_DATASET_INFO_FILE} '
            'exceeds the allowed size'
        )
    if len(data) + len(info_bytes) > LLAMAFACTORY_MAX_UNCOMPRESSED_BYTES:
        raise DatasetValidationError(f'{format_name} ZIP package expands beyond the allowed size')
    files = {
        LLAMAFACTORY_DATA_FILE: data,
        LLAMAFACTORY_DATASET_INFO_FILE: info_bytes,
    }
    buffer = BytesIO()
    with ZipFile(buffer, 'w', compression=ZIP_DEFLATED) as archive:
        for name in (LLAMAFACTORY_DATA_FILE, LLAMAFACTORY_DATASET_INFO_FILE):
            entry_info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry_info.compress_type = ZIP_DEFLATED
            entry_info.external_attr = 0o644 << 16
            archive.writestr(entry_info, files[name])
    content = buffer.getvalue()
    if len(content) > LLAMAFACTORY_MAX_INPUT_BYTES:
        raise DatasetValidationError(f'{format_name} ZIP package exceeds the allowed input size')
    return content


class LlamaFactorySftExporter:
    """Package Alpaca SFT records for LLaMA-Factory custom datasets."""

    schema_version = 'llamafactory.sft.zip.v2'
    dataset_name = LLAMAFACTORY_SFT_DATASET_NAME
    export_format = 'llamafactory_sft'

    @classmethod
    def dataset_info(cls) -> dict[str, Any]:
        return _llamafactory_sft_dataset_info(LLAMAFACTORY_DATA_FILE)

    @classmethod
    def to_zip_bytes(
        cls,
        samples: Iterable[DatasetSample],
        *,
        include_think: bool = True,
        require_approved: bool = True,
        instruction: str | None = None,
    ) -> bytes:
        records = (
            SftAlpacaExporter.to_records(
                [sample],
                include_think=include_think,
                require_approved=require_approved,
                instruction=instruction,
            )[0]
            for sample in _checked_samples(
                samples,
                require_approved=require_approved,
                format_name=LlamaFactorySftExporter.export_format,
            )
        )
        return _llamafactory_zip_bytes(
            _llamafactory_data_bytes(records, dpo=False, format_name='LLaMA-Factory SFT'),
            cls.dataset_info(),
            format_name='LLaMA-Factory SFT',
        )


class LlamaFactoryDpoExporter:
    """Package DPO preference records for LLaMA-Factory custom datasets."""

    schema_version = 'llamafactory.dpo.zip.v2'
    dataset_name = LLAMAFACTORY_DPO_DATASET_NAME
    export_format = 'llamafactory_dpo'

    @classmethod
    def dataset_info(cls) -> dict[str, Any]:
        return _llamafactory_dpo_dataset_info(LLAMAFACTORY_DATA_FILE)

    @classmethod
    def to_zip_bytes(
        cls,
        samples: Iterable[DatasetSample],
        *,
        include_think: bool = True,
        require_approved: bool = True,
    ) -> bytes:
        records = (
            DpoExporter.to_records(
                [sample], include_think=include_think, require_approved=require_approved
            )[0]
            for sample in _checked_samples(
                samples,
                require_approved=require_approved,
                format_name=LlamaFactoryDpoExporter.export_format,
            )
        )
        return _llamafactory_zip_bytes(
            _llamafactory_data_bytes(records, dpo=True, format_name='LLaMA-Factory DPO'),
            cls.dataset_info(),
            format_name='LLaMA-Factory DPO',
        )


def _canonical_json_text(value: Any) -> str:
    """Serialize JSON with sorted object keys after Python key coercion.

    ``sort_keys=True`` compares raw Python keys before non-string keys are converted to
    strings, which raises ``TypeError`` for objects mixing supported key types. The shared
    writer first validates any coerced keys, then re-emits with sorted string keys.
    """

    return _strict_json_dumps(
        value,
        context='LLaMA-Factory metadata_json',
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    )


def _parse_llamafactory_json_document(payload: bytes, *, format_name: str, label: str) -> Any:
    try:
        text = payload.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(f'{format_name} {label} must be UTF-8 JSON') from exc
    try:
        return _strict_json_loads(text, context=f'{format_name} {label}')
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f'{format_name} {label} is not valid JSON') from exc
    except _DuplicateJsonKeyError as exc:
        raise DatasetValidationError(
            f'{format_name} {label} has duplicate JSON keys: {exc}'
        ) from exc
    except _NonFiniteJsonNumberError as exc:
        raise DatasetValidationError(f'{format_name} {label} contains a {exc}') from exc
    except DatasetValidationError:
        raise
    except ValueError as exc:
        raise DatasetValidationError(f'{format_name} {label} is not valid JSON') from exc


def _parse_llamafactory_jsonl_document(
    data_bytes: bytes, *, format_name: str
) -> list[dict[str, Any]]:
    try:
        text = data_bytes.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(
            f'{format_name} {LLAMAFACTORY_DATA_FILE} must be UTF-8 JSONL'
        ) from exc
    records: list[dict[str, Any]] = []
    for line_number, line in _iter_jsonl_lines(text):
        if not line.strip():
            continue
        try:
            value = _strict_json_loads(
                line,
                context=f'{format_name} {LLAMAFACTORY_DATA_FILE} line {line_number}',
            )
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f'{format_name} {LLAMAFACTORY_DATA_FILE} line {line_number} is not valid JSON'
            ) from exc
        except _DuplicateJsonKeyError as exc:
            raise DatasetValidationError(
                f'{format_name} {LLAMAFACTORY_DATA_FILE} line {line_number} has duplicate '
                f'JSON keys: {exc}'
            ) from exc
        except _NonFiniteJsonNumberError as exc:
            raise DatasetValidationError(
                f'{format_name} {LLAMAFACTORY_DATA_FILE} line {line_number} contains a {exc}'
            ) from exc
        except DatasetValidationError:
            raise
        except ValueError as exc:
            raise DatasetValidationError(
                f'{format_name} {LLAMAFACTORY_DATA_FILE} line {line_number} is not valid JSON'
            ) from exc
        if not isinstance(value, dict):
            raise DatasetValidationError(
                f'{format_name} {LLAMAFACTORY_DATA_FILE} line {line_number} must be a JSON object'
            )
        records.append(value)
    if not records:
        raise DatasetValidationError(
            f'{format_name} {LLAMAFACTORY_DATA_FILE} must contain at least one JSON record'
        )
    return records


def _parse_llamafactory_metadata_json(value: Any, *, context: str) -> dict[str, Any]:
    if not isinstance(value, str):
        raise DatasetValidationError(f'{context} metadata_json must be a string')
    try:
        metadata = _strict_json_loads(value, context=f'{context} metadata_json')
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f'{context} metadata_json is not valid JSON') from exc
    except _DuplicateJsonKeyError as exc:
        raise DatasetValidationError(
            f'{context} metadata_json has duplicate JSON keys: {exc}'
        ) from exc
    except _NonFiniteJsonNumberError as exc:
        raise DatasetValidationError(f'{context} metadata_json contains a {exc}') from exc
    except DatasetValidationError:
        raise
    except ValueError as exc:
        raise DatasetValidationError(f'{context} metadata_json is not valid JSON') from exc
    if not isinstance(metadata, dict):
        raise DatasetValidationError(f'{context} metadata_json must encode a JSON object')
    return metadata


def _reconstruct_llamafactory_v2_records(
    records: list[dict[str, Any]], *, format_name: str, dpo: bool
) -> list[dict[str, Any]]:
    training_fields = (
        ('prompt', 'chosen', 'rejected', 'system') if dpo else ('instruction', 'input', 'output')
    )
    expected_fields = set(training_fields) | {'metadata_json'}
    reconstructed: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        context = f'{format_name} record {index}'
        if 'metadata' in record and 'metadata_json' in record:
            raise DatasetValidationError(f'{context} must not contain duplicate metadata columns')
        unexpected = set(record) - expected_fields
        if unexpected:
            raise DatasetValidationError(f'{context} contains unexpected fields')
        missing = expected_fields - set(record)
        if missing:
            raise DatasetValidationError(f'{context} is missing required fields')
        for field in training_fields:
            if not isinstance(record[field], str):
                raise DatasetValidationError(f'{context} {field} must be a string')
        metadata = _parse_llamafactory_metadata_json(record['metadata_json'], context=context)
        if _metadata_labels_multi_turn(metadata):
            raise DatasetValidationError(
                f'{context} does not support multi-turn conversation records; '
                'use a supported multi-turn format or export single-turn samples'
            )
        semantic: dict[str, Any] = {
            field: record[field] for field in training_fields if field != 'system'
        }
        if dpo:
            # LLaMA-Factory keeps a string column, so '' is its no-system
            # sentinel. Normalize only that exact value; the DPO reader
            # rejects other blank system values as invalid.
            system = record['system']
            semantic['system'] = None if system == '' else system
        semantic['metadata'] = metadata
        reconstructed.append(semantic)
    return reconstructed


@dataclass(frozen=True, slots=True)
class _LlamaFactoryRecords:
    """Raw and canonical records from one bounded LLaMA-Factory ZIP read.

    ``raw`` keeps the exact JSONL/JSON objects stored in the package, while
    ``canonical`` holds the semantic records after v2 metadata validation. Legacy
    packages have no metadata column, so both views are the same records.
    """

    raw: list[dict[str, Any]]
    canonical: list[dict[str, Any]]
    legacy: bool


def _parse_llamafactory_zip_records(
    content: bytes, *, format_name: str, dpo: bool
) -> _LlamaFactoryRecords:
    """Parse a LLaMA-Factory ZIP once and validate v2 records exactly once."""

    records, legacy = _read_llamafactory_zip_documents(content, format_name=format_name, dpo=dpo)
    if legacy:
        return _LlamaFactoryRecords(raw=records, canonical=records, legacy=True)
    canonical = _reconstruct_llamafactory_v2_records(records, format_name=format_name, dpo=dpo)
    return _LlamaFactoryRecords(raw=records, canonical=canonical, legacy=False)


def _read_llamafactory_zip_member(
    archive: ZipFile,
    entry: ZipInfo,
    *,
    format_name: str,
    max_bytes: int,
) -> bytes:
    if entry.file_size > max_bytes:
        raise DatasetValidationError(
            f'{format_name} ZIP package member {entry.filename} exceeds the allowed size'
        )
    chunks: list[bytes] = []
    total = 0
    with archive.open(entry, 'r') as stream:
        while True:
            chunk = stream.read(LLAMAFACTORY_READ_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise DatasetValidationError(
                    f'{format_name} ZIP package member {entry.filename} '
                    'expands beyond the allowed size'
                )
            if total > entry.file_size:
                raise DatasetValidationError(
                    f'{format_name} ZIP package member {entry.filename} exceeds its declared size'
                )
            chunks.append(chunk)
    if total != entry.file_size:
        raise DatasetValidationError(
            f'{format_name} ZIP package member {entry.filename} is smaller than its declared size'
        )
    return b''.join(chunks)


def _read_llamafactory_zip_documents(
    content: bytes, *, format_name: str, dpo: bool
) -> tuple[list[dict[str, Any]], bool]:
    if not isinstance(content, bytes) or not content:
        raise DatasetValidationError(f'{format_name} export must contain a ZIP package')
    if len(content) > LLAMAFACTORY_MAX_INPUT_BYTES:
        raise DatasetValidationError(f'{format_name} ZIP package exceeds the allowed input size')
    expected_names_message = (
        f'{format_name} ZIP package must contain exactly '
        f'{LLAMAFACTORY_DATA_FILE} and {LLAMAFACTORY_DATASET_INFO_FILE} '
        f'(or legacy {LLAMAFACTORY_LEGACY_DATA_FILE} and {LLAMAFACTORY_DATASET_INFO_FILE})'
    )
    try:
        with ZipFile(BytesIO(content)) as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            if len(names) != 2 or LLAMAFACTORY_DATASET_INFO_FILE not in names:
                raise DatasetValidationError(expected_names_message)
            data_names = [name for name in names if name != LLAMAFACTORY_DATASET_INFO_FILE]
            if len(data_names) != 1 or data_names[0] not in (
                LLAMAFACTORY_DATA_FILE,
                LLAMAFACTORY_LEGACY_DATA_FILE,
            ):
                raise DatasetValidationError(expected_names_message)
            for entry in entries:
                if entry.is_dir() or entry.flag_bits & 0x1:
                    raise DatasetValidationError(
                        f'{format_name} ZIP package contains an unsupported entry'
                    )
                if entry.compress_type not in LLAMAFACTORY_SUPPORTED_COMPRESSION_METHODS:
                    raise DatasetValidationError(
                        f'{format_name} ZIP package member {entry.filename} uses an unsupported '
                        'compression method'
                    )
            data_name = data_names[0]
            entries_by_name = {entry.filename: entry for entry in entries}
            info_entry = entries_by_name[LLAMAFACTORY_DATASET_INFO_FILE]
            data_entry = entries_by_name[data_name]
            if info_entry.file_size > LLAMAFACTORY_MAX_DATASET_INFO_BYTES:
                raise DatasetValidationError(
                    f'{format_name} ZIP package member {LLAMAFACTORY_DATASET_INFO_FILE} '
                    'exceeds the allowed size'
                )
            if data_entry.file_size > LLAMAFACTORY_MAX_DATA_BYTES:
                raise DatasetValidationError(
                    f'{format_name} ZIP package member {data_name} exceeds the allowed size'
                )
            if sum(entry.file_size for entry in entries) > LLAMAFACTORY_MAX_UNCOMPRESSED_BYTES:
                raise DatasetValidationError(
                    f'{format_name} ZIP package expands beyond the allowed size'
                )
            info_bytes = _read_llamafactory_zip_member(
                archive,
                info_entry,
                format_name=format_name,
                max_bytes=LLAMAFACTORY_MAX_DATASET_INFO_BYTES,
            )
            data_bytes = _read_llamafactory_zip_member(
                archive,
                data_entry,
                format_name=format_name,
                max_bytes=LLAMAFACTORY_MAX_DATA_BYTES,
            )
    except DatasetValidationError:
        raise
    except (
        BadZipFile,
        LargeZipFile,
        NotImplementedError,
        OSError,
        RuntimeError,
        EOFError,
        zlib.error,
    ) as exc:
        raise DatasetValidationError(f'{format_name} export is not a readable ZIP package') from exc

    dataset_info = _parse_llamafactory_json_document(
        info_bytes, format_name=format_name, label=LLAMAFACTORY_DATASET_INFO_FILE
    )
    expected_dataset_info = (
        _llamafactory_dpo_dataset_info(data_name)
        if dpo
        else _llamafactory_sft_dataset_info(data_name)
    )
    if json.dumps(dataset_info, sort_keys=True, ensure_ascii=False) != json.dumps(
        expected_dataset_info, sort_keys=True, ensure_ascii=False
    ):
        raise DatasetValidationError(
            f'{format_name} {LLAMAFACTORY_DATASET_INFO_FILE} does not match the '
            'documented LLaMA-Factory column mapping'
        )
    if data_name == LLAMAFACTORY_LEGACY_DATA_FILE:
        legacy_records = _parse_llamafactory_json_document(
            data_bytes, format_name=format_name, label=LLAMAFACTORY_LEGACY_DATA_FILE
        )
        if not isinstance(legacy_records, list) or not legacy_records:
            raise DatasetValidationError(
                f'{format_name} {LLAMAFACTORY_LEGACY_DATA_FILE} must be a non-empty JSON array'
            )
        if any(not isinstance(record, dict) for record in legacy_records):
            raise DatasetValidationError(
                f'{format_name} {LLAMAFACTORY_LEGACY_DATA_FILE} records must be JSON objects'
            )
        return legacy_records, True
    return _parse_llamafactory_jsonl_document(data_bytes, format_name=format_name), False


def _validate_llamafactory_records(
    records: list[dict[str, Any]],
    *,
    reader: Any,
    require_approved: bool,
    format_name: str,
) -> list[dict[str, Any]]:
    for index, record in enumerate(records, start=1):
        metadata = record.get('metadata')
        if isinstance(metadata, Mapping) and _metadata_labels_multi_turn(metadata):
            raise DatasetValidationError(
                f'{format_name} record {index} does not support multi-turn conversation '
                'records; use a supported multi-turn format or export single-turn samples'
            )
    jsonl = '\n'.join(
        _strict_json_dumps(
            record,
            context='LLaMA-Factory record',
            ensure_ascii=False,
            separators=(',', ':'),
        )
        for record in records
    )
    return reader(jsonl, require_approved=require_approved)


def _validate_llamafactory_dpo_system(records: list[dict[str, Any]]) -> None:
    for index, record in enumerate(records, start=1):
        if 'system' not in record or (
            record['system'] is not None and not isinstance(record['system'], str)
        ):
            raise DatasetValidationError(
                f'LLaMA-Factory DPO record {index} system must be a string or null'
            )


def read_llamafactory_sft_zip(
    content: bytes, *, require_approved: bool = True
) -> list[dict[str, Any]]:
    """Read and validate a LLaMA-Factory SFT ZIP package."""

    records = _parse_llamafactory_zip_records(content, format_name='LLaMA-Factory SFT', dpo=False)
    return _validate_llamafactory_records(
        records.canonical,
        reader=read_alpaca_jsonl,
        require_approved=require_approved,
        format_name='LLaMA-Factory SFT',
    )


def read_llamafactory_dpo_zip(
    content: bytes, *, require_approved: bool = True
) -> list[dict[str, Any]]:
    """Read and validate a LLaMA-Factory DPO ZIP package."""

    records = _parse_llamafactory_zip_records(content, format_name='LLaMA-Factory DPO', dpo=True)
    validated = _validate_llamafactory_records(
        records.canonical,
        reader=read_dpo_jsonl,
        require_approved=require_approved,
        format_name='LLaMA-Factory DPO',
    )
    _validate_llamafactory_dpo_system(validated)
    return validated


LLAMAFACTORY_TRAINER_PROJECTION_FORMATS = frozenset({'llamafactory_sft', 'llamafactory_dpo'})
# Identifies the derived, loader-ready projection contract. It is deliberately
# separate from ``LlamaFactory*Exporter.schema_version``: a projection is not a
# canonical artifact, has no ``metadata_json`` provenance column, and is still
# rejected by the project readers.
LLAMAFACTORY_TRAINER_PROJECTION_SCHEMA_VERSION = 'llamafactory.trainer-only.zip.v1'


def project_llamafactory_trainer_zip(content: bytes, *, format_name: str) -> bytes:
    """Return an opt-in trainer-only copy of a canonical LLaMA-Factory ZIP export.

    The source must first pass the same reader used by ``validate_export_content``.
    The result keeps ``dataset_info.json`` and every training field value, and removes
    only the non-training ``metadata_json`` column. It is not a canonical export:
    ``read_llamafactory_*_zip`` still requires ``metadata_json`` for provenance and
    approval validation, so this projection is loader-ready only and must never
    replace the authoritative archive.

    Removing ``metadata_json`` does not redact training text. Content that also
    appears in the training fields remains, and the metadata column may itself
    repeat training content.

    The input is parsed exactly once and the projection reuses the canonical
    reader's validated records and approval/provenance gates; only v2 packages
    with ``data.jsonl`` can be projected.
    """

    if format_name == 'llamafactory_sft':
        dpo = False
        reader_format = 'LLaMA-Factory SFT'
        reader = read_alpaca_jsonl
        dataset_info = _llamafactory_sft_dataset_info(LLAMAFACTORY_DATA_FILE)
    elif format_name == 'llamafactory_dpo':
        dpo = True
        reader_format = 'LLaMA-Factory DPO'
        reader = read_dpo_jsonl
        dataset_info = _llamafactory_dpo_dataset_info(LLAMAFACTORY_DATA_FILE)
    else:
        raise DatasetValidationError(f'unsupported dataset export format: {format_name}')

    records = _parse_llamafactory_zip_records(content, format_name=reader_format, dpo=dpo)
    if records.legacy:
        raise DatasetValidationError(
            f'{reader_format} trainer-only projection requires the canonical '
            f'{LLAMAFACTORY_DATA_FILE} package; legacy {LLAMAFACTORY_LEGACY_DATA_FILE} '
            'packages are not projected'
        )
    validated = _validate_llamafactory_records(
        records.canonical,
        reader=reader,
        require_approved=True,
        format_name=reader_format,
    )
    if dpo:
        _validate_llamafactory_dpo_system(validated)
    projected = [
        {key: value for key, value in record.items() if key != 'metadata_json'}
        for record in records.raw
    ]
    return _llamafactory_zip_bytes(
        _llamafactory_jsonl_bytes(projected),
        dataset_info,
        format_name=f'{reader_format} trainer-only projection',
    )


def _join_input(sample: DatasetSample) -> str:
    question = _require_marker_free(sample.question, context=sample.sample_id, field='question')
    if sample.scenario_context:
        scenario_context = _require_marker_free(
            sample.scenario_context, context=sample.sample_id, field='scenario_context'
        )
        return f'{scenario_context}\n\n问题：{question}'
    return question


def grpo_prompt_text(sample: DatasetSample) -> str:
    """Return the exact prompt text written into a GRPO Parquet row."""

    return _join_input(sample)


THINK_METADATA_KEYS = frozenset({'think', 'chosen_think', 'rejected_think'})

# Explicit export metadata allowlist. Only keys that the generation, review,
# preview, and reader workflows actually produce or consume leave the system in
# an export artifact; everything else stays on the stored sample and the
# ordinary business API. Evidence and provenance travel through their canonical
# export fields rather than through this mapping.
EXPORT_METADATA_KEYS = frozenset(
    {
        'answer_template_id',
        'answer_template_ref',
        'answer_template_registry_version',
        'answer_template_sha256',
        'answer_template_snapshot',
        'answer_template_version',
        'chosen_completion_id',
        'coverage_goals',
        'correction_document_ids',
        'generated_at',
        'graph_scope',
        'preference_decided_at',
        'preference_reason',
        'preference_reviewer',
        'preference_source',
        'rejected_completion_id',
        'scenario_evidence_version',
        'stage_sources',
        'stage_sources_version',
        'teacher_scoring',
        'think_template_id',
        'think_template_ref',
        'think_template_registry_version',
        'think_template_sha256',
        'think_template_snapshot',
        'think_template_version',
    }
)

# The think template snapshot is free-form template text. It is trace metadata
# for a stage that an omit-think export does not run, so it is redacted from the
# export while the stored sample keeps it for audit and the business API.
OMITTED_THINK_EXPORT_METADATA_KEYS = frozenset({'think_template_snapshot'})


def _scrub_think_metadata(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _scrub_think_metadata(item)
            for key, item in value.items()
            if key not in THINK_METADATA_KEYS
        }
    if isinstance(value, list):
        return [_scrub_think_metadata(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_think_metadata(item) for item in value)
    return value


def _contains_reserved_think_marker(value: Any) -> bool:
    """Return whether an exported value contains a reserved think marker.

    The walk is iterative and stops at the first match so large or deeply
    nested payloads cost one pass without building path strings. Mapping keys
    are not scanned: the contract covers exported values, and nested keys are
    arbitrary user text that must never be reflected in an error.
    """

    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if _THINK_MARKER_PATTERN.search(item):
                return True
        elif isinstance(item, Mapping):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
    return False


def _reject_exported_think_markers(
    record: Mapping[str, Any], *, context: str, format_name: str
) -> None:
    """Reject reserved think boundaries in one fully assembled export row.

    Runs only when think content is omitted, after explicit think metadata keys
    are scrubbed and after every writer-specific field (rubric, rewards,
    evidence, review state, and encoded provenance) is assembled. Only the
    writer-defined top-level field name is reported; arbitrary nested keys are
    never echoed.
    """

    for field_name, value in record.items():
        if _contains_reserved_think_marker(value):
            raise DatasetValidationError(
                f'{context}: {format_name} export field {field_name!r} contains reserved '
                'think boundary markers after think omission; remove the marker text or '
                'export with include_think enabled'
            )


def _export_sample_metadata(sample: DatasetSample, *, include_think: bool) -> dict[str, Any]:
    """Return the allowlisted subset of stored sample metadata for one export.

    The stored metadata is never modified: this filter only shapes the artifact.
    Omission exports additionally scrub explicit think keys and redact the
    free-form think template snapshot, which belongs to a stage they do not run.
    """

    metadata = {key: value for key, value in sample.metadata.items() if key in EXPORT_METADATA_KEYS}
    if include_think:
        return metadata
    scrubbed = _scrub_think_metadata(metadata)
    for key in OMITTED_THINK_EXPORT_METADATA_KEYS:
        scrubbed.pop(key, None)
    return scrubbed


def _metadata(
    sample: DatasetSample, schema_version: str, *, include_think: bool = True
) -> dict[str, Any]:
    """Assemble canonical sample metadata.

    Only the documented export metadata allowlist is carried over from the
    stored sample. Omission exports scrub explicit think keys here. The
    canonical writers scan the fully assembled row afterwards because this
    function cannot see fields the DPO and GRPO writers add later.
    """

    base_metadata = _export_sample_metadata(sample, include_think=include_think)
    base_metadata.update(
        {
            'sample_id': sample.sample_id,
            'task_id': sample.task_id,
            'scenario_id': sample.scenario_id,
            'scenario_version': sample.scenario_version,
            'status': sample.status.value,
            'include_think': include_think,
            'review_reason': sample.review_reason,
            'evidence_refs': [ref.model_dump(mode='json') for ref in sample.evidence],
            'coverage_units': sample.coverage_units,
            'provenance': _provenance_json_value(
                sample.provenance.model_dump(mode='python'),
                context=f'{sample.sample_id}: provenance',
            ),
            'schema_version': schema_version,
        }
    )
    return base_metadata
