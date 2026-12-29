"""Deterministic validation for generated think and answer content.

The validator runs at generation time before a sample is persisted and again
when stored answers are checked before export. It never calls a model and
never claims semantic entailment: it verifies that the output is non-empty,
follows deterministic template requirements, resolves every explicit citation
to supplied evidence (source key, document/page or scenario field), covers
each substantive claim when citations are required, and binds the answer to
the immutable scenario snapshot version.

Free-form legacy templates without structure or citation requirements remain
valid so historical samples keep their existing export behavior.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from business_core.datasets import (
    MAX_CONVERSATION_TURNS,
    THINK_CLOSE_MARKER,
    THINK_OPEN_MARKER,
    ConversationTurnRole,
)
from business_core.documents import EvidenceRef

ANSWER_VALIDATION_VERSION = 'answer-validation.v1'
ANSWER_VALIDATION_MAX_ATTEMPTS = 2
SCENARIO_EVIDENCE_VERSION_V1 = 'snapshot-fields.v1'
SCENARIO_EVIDENCE_VERSION_V2 = 'snapshot-fields.v2'
SCENARIO_EVIDENCE_VERSIONS = frozenset({SCENARIO_EVIDENCE_VERSION_V1, SCENARIO_EVIDENCE_VERSION_V2})
CITATION_KINDS = (
    'graph_edge',
    'graph_node',
    'episode',
    'document_chunk',
    'scenario_field',
)
_MAX_RECORDED_CITATIONS = 200
_MAX_VALIDATION_ISSUES = 200
_MAX_CITATION_MESSAGE_TOKEN = 160
_MAX_TEMPLATE_SECTION_LENGTH = 80

_DIRECTIVE_PATTERN = re.compile(
    r'\[\[\s*(?P<key>[a-z_]+)\s*(?:(?::|=)\s*(?P<value>[^\]]*))?\]\]',
    re.IGNORECASE,
)
_MARKDOWN_HEADING_PATTERN = re.compile(r'^\s{0,3}#{1,6}\s+(?P<label>[^#\n]{1,80}?)\s*#*\s*$')
_LABEL_LINE_PATTERN = re.compile(r'^\s*(?P<label>[^\n:：\[\]{}]{1,60}?)\s*[:：]\s*$')
_NUMBERED_HEADING_PATTERN = re.compile(
    r'^\s*(?:[一二三四五六七八九十]+|\d+)[、.]\s*(?P<label>[^\n:：]{1,60})\s*[:：]?\s*$'
)
_CITATION_REQUIRED_PATTERN = re.compile(
    r'(?:必须|需要|须|应)[^。\n]{0,16}(?:引用|标注来源|注明来源|引用证据)'
    r'|(?:引用|标注|注明)[^。\n]{0,12}(?:证据|来源|引用|文档|页码|字段|定位)'
    r'|逐条引用|逐结论引用|附(?:上)?引用|包含引用|引用证据'
    r'|\bmust\s+cite\b'
    r'|\b(?:requires?|include|with|add)\s+(?:at\s+least\s+one\s+)?citations?\b'
    r'|\bcitations?\s+required\b'
    r'|\bcite\s+(?:the\s+)?(?:evidence|sources?|documents?|pages?|fields?)\b'
    r'|\breferences?\s+required\b'
    r'|\bsources?\s*:',
    re.IGNORECASE,
)
_JSON_REQUIRED_PATTERN = re.compile(
    r'仅返回\s*json|只返回\s*json|必须返回\s*json|输出(?:为|成)?\s*json|'
    r'\b(?:return|output)\s+(?:only\s+)?json\b|\bjson\s+only\b',
    re.IGNORECASE,
)
_CITATION_SECTION_LABELS = frozenset(
    {
        '引用',
        '引用证据',
        '证据引用',
        '引用来源',
        '来源',
        '参考来源',
        'sources',
        'source',
        'citations',
        'citation',
        'references',
    }
)
_CITATION_SECTION_LINE_PATTERN = re.compile(
    r'^\s*(?:引用|引用证据|证据引用|引用来源|来源|参考来源|'
    r'sources?|citations?|references?)\s*[:：]',
    re.IGNORECASE,
)
_BIBLIOGRAPHY_ENTRY_PATTERN = re.compile(
    r'^\s*(?:[-*]\s*)?\[(?P<label>[A-Za-z0-9][A-Za-z0-9_.:-]{0,39})\]'
    r'\s*(?:[:：=—-]\s*)?(?P<source>.+?)\s*$'
)
_INLINE_LABEL_PATTERN = re.compile(r'[\[【](?P<label>[A-Za-z0-9][A-Za-z0-9_.:-]{0,39})[\]】]')
_PLACEHOLDER_PATTERN = re.compile(
    r'\{\{\s*(?P<double>question|scenario|evidence|think)\s*\}\}'
    r'|(?<!\{)\{(?P<single>question|scenario|evidence|think)\}(?!\})',
    re.IGNORECASE,
)
_UNRESOLVED_PLACEHOLDER_PATTERN = re.compile(
    r'\{\{\s*(?:question|scenario|evidence|think)\s*\}\}'
    r'|(?<!\{)\{(?:question|scenario|evidence|think)\}(?!\})',
    re.IGNORECASE,
)
_EVIDENCE_KEY_PATTERN = re.compile(
    r'(?<![A-Za-z0-9_])(?P<kind>'
    + '|'.join(CITATION_KINDS)
    + r'):(?P<source_id>[^\s\[\]{}()（）【】「」『』,，;；。!！?？"\'“”‘’<>]+)'
)
_FIELD_PATH_PATTERN = re.compile(
    r'(?:field_path|场景字段|字段路径)\s*[:=：]\s*'
    r'(?P<path>#[^\s,，;；。!！?？)）\]】"\'“”‘’]*|'
    r'/[^\s,，;；。!！?？)）\]】"\'“”‘’]*)',
    re.IGNORECASE,
)
_EXPLICIT_DOC_PATTERN = re.compile(
    r'(?:document_id|document|doc|文档)\s*[:=：]\s*'
    r'(?P<doc>[A-Za-z0-9][A-Za-z0-9_.:-]{0,199})'
    r'(?:\s*[,，;；]?\s*(?:#\s*)?(?:第\s*(?P<cn_page>\d+)\s*页|'
    r'(?:page|p\.?)\s*[=:]?\s*(?P<page>\d+)(?:\s*[-–~]\s*(?P<page_end>\d+))?))?',
    re.IGNORECASE,
)
_DOC_HASH_PAGE_PATTERN = re.compile(
    r'(?<![A-Za-z0-9_.:-])(?P<doc>[A-Za-z0-9][A-Za-z0-9_.:-]{0,199})'
    r'#(?:page|p\.?)\s*[=:]?\s*(?P<page>\d+)(?:\s*[-–~]\s*(?P<page_end>\d+))?',
    re.IGNORECASE,
)
_DOC_PAGE_WORD_PATTERN = re.compile(
    r'(?<![A-Za-z0-9_.:-])(?P<doc>[A-Za-z0-9][A-Za-z0-9_.:-]{0,199})'
    r'(?:\s*[,，]\s*|\s+)(?:page|p\.?)\s*[=:]?\s*(?P<page>\d+)'
    r'(?:\s*[-–~]\s*(?P<page_end>\d+))?',
    re.IGNORECASE,
)
_DOC_CN_PAGE_PATTERN = re.compile(
    r'(?<![A-Za-z0-9_.:-])(?P<doc>[A-Za-z0-9][A-Za-z0-9_.:-]{0,199})'
    r'\s*[,，]?\s*第\s*(?P<page>\d+)(?:\s*[-–~至]\s*(?P<page_end>\d+))?\s*页'
)


@dataclass(frozen=True)
class TemplateContract:
    """Deterministic requirements declared by one answer/think template."""

    required_sections: tuple[str, ...]
    citations_required: bool
    requires_json: bool
    forbidden_terms: tuple[str, ...]
    directives_used: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            'required_sections': list(self.required_sections),
            'citations_required': self.citations_required,
            'requires_json': self.requires_json,
            'forbidden_terms': list(self.forbidden_terms),
            'directives_used': self.directives_used,
        }


def _split_directive_values(value: str) -> tuple[str, ...]:
    values = [item.strip() for item in re.split(r'[|,，;；、\n]+', value) if item.strip()]
    return tuple(dict.fromkeys(values))


def _directive_flag(value: str | None, *, default: bool = True) -> bool:
    if value is None or not value.strip():
        return default
    lowered = value.strip().casefold()
    return lowered not in {'false', '0', 'no', 'off', 'none', '不需要', '否'}


def _normalize_section_label(label: str) -> str:
    normalized = re.sub(r'\s+', '', label.strip().casefold())
    return normalized.strip(':：。.;；,，、-—*#[]【】()（）')


def parse_template_contract(template: str | None) -> TemplateContract:
    """Parse explicit directives and conservative natural-language rules."""

    text = template or ''
    required_sections: list[str] = []
    citations_required = False
    requires_json = bool(_JSON_REQUIRED_PATTERN.search(text))
    forbidden_terms: list[str] = []
    directives_used = False

    for match in _DIRECTIVE_PATTERN.finditer(text):
        directives_used = True
        key = match.group('key').casefold()
        value = match.group('value') or ''
        if key in {'required_sections', 'sections'}:
            required_sections.extend(_split_directive_values(value))
        elif key in {'citation_required', 'citations_required', 'requires_citations'}:
            citations_required = _directive_flag(value)
        elif key in {'json', 'require_json', 'requires_json'}:
            requires_json = _directive_flag(value)
        elif key in {'forbidden_terms', 'forbid', 'forbidden'}:
            forbidden_terms.extend(_split_directive_values(value))

    for line in text.splitlines():
        label = ''
        heading_match = _MARKDOWN_HEADING_PATTERN.match(line)
        if heading_match is not None:
            label = heading_match.group('label').strip()
        else:
            label_match = _LABEL_LINE_PATTERN.match(line)
            if label_match is not None:
                label = label_match.group('label').strip()
            else:
                numbered_match = _NUMBERED_HEADING_PATTERN.match(line)
                if numbered_match is not None:
                    label = numbered_match.group('label').strip()
        if not label or len(label) > _MAX_TEMPLATE_SECTION_LENGTH:
            continue
        if label.startswith(('http://', 'https://')):
            continue
        required_sections.append(label)
        if label.casefold() in _CITATION_SECTION_LABELS:
            citations_required = True

    if _CITATION_REQUIRED_PATTERN.search(text):
        citations_required = True

    normalized_sections = tuple(
        dict.fromkeys(label for label in required_sections if _normalize_section_label(label))
    )
    normalized_forbidden = tuple(dict.fromkeys(term for term in forbidden_terms if term))
    return TemplateContract(
        required_sections=normalized_sections,
        citations_required=citations_required,
        requires_json=requires_json,
        forbidden_terms=normalized_forbidden,
        directives_used=directives_used,
    )


def render_generation_template(
    template: str,
    *,
    question: str,
    scenario: str,
    evidence: str,
    think: str | None = None,
) -> str:
    """Render explicit context placeholders without touching unknown braces.

    Supported placeholders are ``{{question}}``, ``{{scenario}}``,
    ``{{evidence}}`` and ``{{think}}`` (and their single-brace forms). When
    ``think`` is not supplied, its placeholder renders to an empty string so a
    think-disabled request never receives think content.
    """

    values = {
        'question': question,
        'scenario': scenario,
        'evidence': evidence,
        'think': '' if think is None else think,
    }

    def replace(match: re.Match[str]) -> str:
        key = (match.group('double') or match.group('single') or '').casefold()
        return values.get(key, match.group(0))

    return _PLACEHOLDER_PATTERN.sub(replace, template)


def _content_digest(value: str) -> str:
    try:
        encoded = value.encode('utf-8')
    except UnicodeEncodeError:
        encoded = value.encode('utf-8', errors='surrogatepass')
    return hashlib.sha256(encoded).hexdigest()


def _bounded_marker(value: str) -> str:
    return value[:_MAX_CITATION_MESSAGE_TOKEN]


def _reference_pages(reference: EvidenceRef) -> set[int]:
    pages: set[int] = set()
    if reference.page_start is not None and reference.page_end is not None:
        start = max(1, reference.page_start)
        end = min(reference.page_end, start + 10_000)
        pages.update(range(start, end + 1))
    for locator in reference.source_locators:
        if locator.page_start is not None and locator.page_end is not None:
            start = max(1, locator.page_start)
            end = min(locator.page_end, start + 10_000)
            pages.update(range(start, end + 1))
    return pages


@dataclass(frozen=True)
class _CitationIndex:
    by_key: dict[str, EvidenceRef]
    documents: dict[str, tuple[EvidenceRef, ...]]
    field_paths: dict[str, EvidenceRef]

    @classmethod
    def build(cls, evidence: Sequence[EvidenceRef]) -> _CitationIndex:
        by_key: dict[str, EvidenceRef] = {}
        documents: dict[str, list[EvidenceRef]] = {}
        field_paths: dict[str, EvidenceRef] = {}
        for reference in evidence:
            key = f'{reference.kind}:{reference.source_id}'
            by_key.setdefault(key, reference)
            if reference.document_id is not None:
                documents.setdefault(reference.document_id, []).append(reference)
            if reference.kind == 'scenario_field' and reference.field_path:
                field_paths.setdefault(reference.field_path, reference)
        return cls(
            by_key=by_key,
            documents={key: tuple(items) for key, items in documents.items()},
            field_paths=field_paths,
        )


@dataclass(frozen=True)
class _CitationCandidate:
    start: int
    end: int
    marker: str
    kind: str
    token: str


@dataclass(frozen=True)
class _BibliographyEntry:
    label: str
    reference: EvidenceRef | None
    error: str


def _direct_citation_candidates(text: str, index: _CitationIndex) -> list[_CitationCandidate]:
    candidates: list[_CitationCandidate] = []
    seen_spans: set[tuple[int, int]] = set()

    def add(start: int, end: int, marker: str, kind: str, token: str) -> None:
        span = (start, end)
        if span in seen_spans:
            return
        if any(
            start < existing_end and existing_start < end
            for existing_start, existing_end in seen_spans
        ):
            return
        seen_spans.add(span)
        candidates.append(
            _CitationCandidate(
                start=start,
                end=end,
                marker=_bounded_marker(marker.strip()),
                kind=kind,
                token=token,
            )
        )

    for match in _EVIDENCE_KEY_PATTERN.finditer(text):
        raw = match.group('source_id')
        key = f'{match.group("kind")}:{raw}'
        stripped_key = key.rstrip('.,;:!?')
        if key not in index.by_key and stripped_key in index.by_key:
            key = stripped_key
            end = match.start() + len(key)
            marker = key
        else:
            end = match.end()
            marker = match.group(0)
        add(match.start(), end, marker, 'evidence_key', key)

    for match in _FIELD_PATH_PATTERN.finditer(text):
        add(
            match.start(),
            match.end(),
            match.group(0),
            'scenario_field',
            match.group('path'),
        )

    def add_document_match(match: re.Match[str], *, require_explicit_prefix: bool) -> None:
        doc = match.group('doc')
        page_group = match.groupdict().get('page')
        if page_group is None:
            page_group = match.groupdict().get('cn_page')
        page = int(page_group) if page_group is not None else None
        page_end_group = match.groupdict().get('page_end')
        page_end = int(page_end_group) if page_end_group is not None else page
        if page is not None and page_end is not None and page_end < page:
            page, page_end = page_end, page
        marker_text = match.group(0)
        explicit_prefix = bool(
            re.match(r'(?:document_id|document|doc|文档)', marker_text, re.IGNORECASE)
        )
        if require_explicit_prefix and not explicit_prefix:
            return
        if not explicit_prefix and page is None:
            return
        bracketed = bool(
            re.search(r'[\[【（(]\s*$', text[max(0, match.start() - 4) : match.start()])
            and re.match(r'^\s*[\]】）)]', text[match.end() : match.end() + 4])
        )
        if (
            not explicit_prefix
            and not bracketed
            and '#' not in marker_text
            and doc not in index.documents
        ):
            return
        token = f'{doc}#page={page}' if page is not None else doc
        add(match.start(), match.end(), marker_text, 'document_page', token)

    for match in _EXPLICIT_DOC_PATTERN.finditer(text):
        add_document_match(match, require_explicit_prefix=True)
    for match in _DOC_HASH_PAGE_PATTERN.finditer(text):
        add_document_match(match, require_explicit_prefix=False)
    for match in _DOC_PAGE_WORD_PATTERN.finditer(text):
        add_document_match(match, require_explicit_prefix=False)
    for match in _DOC_CN_PAGE_PATTERN.finditer(text):
        add_document_match(match, require_explicit_prefix=False)

    candidates.sort(key=lambda item: (item.start, item.end))
    return candidates


def _bibliography_entries(
    text: str, index: _CitationIndex
) -> tuple[dict[str, _BibliographyEntry], set[int]]:
    entries: dict[str, _BibliographyEntry] = {}
    definition_lines: set[int] = set()
    for line_index, line in enumerate(text.splitlines()):
        match = _BIBLIOGRAPHY_ENTRY_PATTERN.match(line)
        if match is None and _CITATION_SECTION_LINE_PATTERN.match(line) is not None:
            remainder = line.split(':', 1)[1] if ':' in line else line.split('：', 1)[1]
            match = _BIBLIOGRAPHY_ENTRY_PATTERN.match(remainder.strip())
        if match is None:
            continue
        definition_lines.add(line_index)
        label = match.group('label')
        source_text = match.group('source').strip()
        resolved = _direct_citation_candidates(source_text, index)
        reference: EvidenceRef | None = None
        error = ''
        for candidate in resolved:
            record, errors = _resolve_citation(candidate, index)
            if not errors and record.get('source_key'):
                reference = index.by_key.get(str(record['source_key']))
                if reference is None:
                    reference = index.field_paths.get(str(record.get('field_path')))
                break
        if reference is None:
            error = f'answer bibliography entry [{label}] does not resolve to supplied evidence'
        entries[label.casefold()] = _BibliographyEntry(
            label=label, reference=reference, error=error
        )
    return entries, definition_lines


def _citation_candidates(
    text: str,
    index: _CitationIndex,
    bibliography: Mapping[str, _BibliographyEntry] | None = None,
    definition_lines: set[int] | None = None,
) -> list[_CitationCandidate]:
    candidates = _direct_citation_candidates(text, index)
    if not bibliography:
        return candidates
    definition_lines = definition_lines or set()
    candidates = [
        candidate
        for candidate in candidates
        if _line_for_position(text, candidate.start)[0] not in definition_lines
    ]
    seen_spans = {(candidate.start, candidate.end) for candidate in candidates}
    for match in _INLINE_LABEL_PATTERN.finditer(text):
        line_index, _ = _line_for_position(text, match.start())
        if line_index in definition_lines:
            continue
        label = match.group('label')
        if label.casefold() not in bibliography:
            continue
        span = (match.start(), match.end())
        if any(start < span[1] and span[0] < end for start, end in seen_spans):
            continue
        seen_spans.add(span)
        candidates.append(
            _CitationCandidate(
                start=match.start(),
                end=match.end(),
                marker=f'[{label}]',
                kind='bibliography',
                token=label,
            )
        )
    candidates.sort(key=lambda item: (item.start, item.end))
    return candidates


def _resolve_citation(
    candidate: _CitationCandidate,
    index: _CitationIndex,
    bibliography: Mapping[str, _BibliographyEntry] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    marker = candidate.marker
    token = candidate.token
    errors: list[str] = []
    reference: EvidenceRef | None = None

    if candidate.kind == 'bibliography':
        entry = (bibliography or {}).get(token.casefold())
        if entry is None:
            errors.append(f'answer citation references unknown bibliography entry: {marker}')
        elif entry.reference is None:
            errors.append(entry.error or f'answer bibliography entry {marker} is invalid')
        else:
            reference = entry.reference
    elif candidate.kind == 'evidence_key':
        reference = index.by_key.get(token)
        if reference is None:
            # A scenario field token may cite the human-readable field path.
            field_path = token.removeprefix('scenario_field:')
            reference = index.field_paths.get(field_path)
        if reference is None:
            errors.append(f'answer citation references undeclared evidence: {marker}')
    elif candidate.kind == 'scenario_field':
        reference = index.field_paths.get(token)
        if reference is None:
            errors.append(f'answer citation references unknown scenario field: {token}')
    else:
        doc_id, _, page_part = token.partition('#page=')
        references = index.documents.get(doc_id)
        if not references:
            errors.append(f'answer citation references unknown document: {doc_id}')
        else:
            if page_part:
                page = int(page_part)
                page_references = [item for item in references if page in _reference_pages(item)]
                if not page_references:
                    errors.append(
                        f'answer citation page is outside supplied evidence: {doc_id} p{page}'
                    )
                else:
                    reference = page_references[0]
            else:
                reference = references[0]

    record: dict[str, Any] = {
        'marker': marker,
        'kind': candidate.kind,
        'valid': not errors,
    }
    if reference is not None:
        record.update(
            {
                'source_key': f'{reference.kind}:{reference.source_id}',
                'evidence_kind': reference.kind,
                'source_id': reference.source_id,
                'document_id': reference.document_id,
                'source_title': reference.source_title,
                'page_start': reference.page_start,
                'page_end': reference.page_end,
                'field_path': reference.field_path,
            }
        )
    if errors:
        record['error'] = errors[0]
    return record, errors


def _line_for_position(text: str, position: int) -> tuple[int, str]:
    line_start = text.rfind('\n', 0, position) + 1
    next_newline = text.find('\n', position)
    line_end = len(text) if next_newline == -1 else next_newline
    line_index = text.count('\n', 0, position)
    return line_index, text[line_start:line_end]


def _is_heading_line(line: str, contract: TemplateContract) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if _MARKDOWN_HEADING_PATTERN.match(stripped) is not None:
        return True
    normalized = _normalize_section_label(stripped)
    required_labels = {
        _normalize_section_label(label)
        for label in contract.required_sections
        if _normalize_section_label(label)
    }
    if normalized and normalized in required_labels:
        return True
    numbered = _NUMBERED_HEADING_PATTERN.match(stripped)
    if numbered is not None:
        numbered_label = _normalize_section_label(numbered.group('label'))
        if numbered_label and numbered_label in required_labels:
            return True
    return False


def _sentence_spans(line: str) -> list[tuple[int, int]]:
    """Split one physical line into sentence spans with offsets for citation checks."""

    terminators = frozenset('。！？!?；;')
    spans: list[tuple[int, int]] = []
    start = 0
    index = 0
    length = len(line)
    while index < length:
        char = line[index]
        is_boundary = char in terminators or (
            char == '.' and (index + 1 == length or line[index + 1].isspace())
        )
        if not is_boundary:
            index += 1
            continue
        end = index + 1
        while end < length:
            next_char = line[end]
            if next_char in terminators or (
                next_char == '.' and (end + 1 == length or line[end + 1].isspace())
            ):
                end += 1
                continue
            break
        if line[start:end].strip():
            spans.append((start, end))
        start = end
        index = end
    if start < length and line[start:].strip():
        spans.append((start, length))
    return [
        (span_start, span_end)
        for span_start, span_end in spans
        if any(char.isalnum() for char in line[span_start:span_end])
    ]


def _validate_citations(
    answer: str,
    *,
    index: _CitationIndex,
    contract: TemplateContract,
) -> tuple[dict[str, Any], dict[str, Any]]:
    bibliography, definition_lines = _bibliography_entries(answer, index)
    candidates = _citation_candidates(
        answer,
        index,
        bibliography=bibliography,
        definition_lines=definition_lines,
    )
    items: list[dict[str, Any]] = []
    errors: list[str] = []
    source_keys: list[str] = []
    invalid_count = 0
    line_citations: dict[int, list[tuple[int, int, bool]]] = {}

    seen_items: set[tuple[str, int, str | None]] = set()
    for candidate in candidates:
        line_index, line_text = _line_for_position(answer, candidate.start)
        line_start = answer.rfind('\n', 0, candidate.start) + 1
        relative_start = candidate.start - line_start
        relative_end = candidate.end - line_start
        record, citation_errors = _resolve_citation(candidate, index, bibliography)
        record['line_index'] = line_index
        if not record['valid']:
            invalid_count += 1
            errors.extend(citation_errors)
        source_key = record.get('source_key')
        if isinstance(source_key, str):
            source_keys.append(source_key)
        claim = line_text.strip()
        record['claim'] = _bounded_marker(claim)
        dedupe_key = (record['marker'], line_index, source_key)
        line_citations.setdefault(line_index, []).append(
            (relative_start, relative_end, bool(record['valid']))
        )
        if dedupe_key in seen_items:
            continue
        seen_items.add(dedupe_key)
        if len(items) < _MAX_RECORDED_CITATIONS:
            items.append(record)

    unique_errors = list(dict.fromkeys(errors))
    lines = answer.splitlines() or [answer]
    unsupported_claims: list[int] = []
    claim_count = 0
    if contract.citations_required:
        for line_index, line in enumerate(lines):
            if line_index in definition_lines or _is_heading_line(line, contract):
                continue
            sentence_spans = _sentence_spans(line)
            claim_count += len(sentence_spans)
            valid_citation_spans = [
                (start, end) for start, end, valid in line_citations.get(line_index, []) if valid
            ]
            for sentence_start, sentence_end in sentence_spans:
                if not any(
                    citation_start < sentence_end and sentence_start < citation_end
                    for citation_start, citation_end in valid_citation_spans
                ):
                    unsupported_claims.append(line_index)
    if contract.citations_required and not any(item['valid'] for item in items):
        unique_errors.append('answer requires at least one evidence citation')
    unsupported_line_numbers = list(dict.fromkeys(index + 1 for index in unsupported_claims))
    for line_number in unsupported_line_numbers[:_MAX_RECORDED_CITATIONS]:
        unique_errors.append(f'answer claim {line_number} has no supporting evidence citation')

    citation_summary = {
        'required': contract.citations_required,
        'count': len(candidates),
        'valid': not unique_errors,
        'invalid_count': invalid_count,
        'errors': unique_errors,
        'source_keys': list(dict.fromkeys(source_keys)),
        'items': items,
    }
    support_status = (
        'unsupported'
        if unique_errors
        else 'verified'
        if contract.citations_required
        else 'cited'
        if candidates
        else 'not_required'
    )
    evidence_support = {
        'status': support_status,
        'claim_count': claim_count if contract.citations_required else 0,
        'unsupported_claim_count': len(unsupported_claims),
        'unsupported_claim_lines': unsupported_line_numbers[:_MAX_RECORDED_CITATIONS],
        'cited_source_keys': list(dict.fromkeys(source_keys)),
        'errors': unique_errors,
    }
    return citation_summary, evidence_support


def _normalize_answer_for_section_check(answer: str) -> str:
    return re.sub(r'\s+', '', answer.casefold())


def _template_adherence_issues(
    *,
    text: str,
    contract: TemplateContract,
    answer: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    normalized_text = _normalize_answer_for_section_check(text)
    missing_sections: list[str] = []
    for label in contract.required_sections:
        normalized_label = _normalize_section_label(label)
        if normalized_label and normalized_label not in normalized_text:
            missing_sections.append(label)
            issues.append(
                {
                    'code': 'template_section_missing',
                    'message': f'{"answer" if answer else "think"} is missing required template '
                    f'section: {label}',
                    'retryable': True,
                }
            )
    unresolved = [match.group(0) for match in _UNRESOLVED_PLACEHOLDER_PATTERN.finditer(text)]
    if unresolved:
        issues.append(
            {
                'code': 'unresolved_template_placeholder',
                'message': (
                    f'{"answer" if answer else "think"} contains unresolved template placeholder: '
                    f'{unresolved[0]}'
                ),
                'retryable': True,
            }
        )
    lower_text = text.casefold()
    for term in contract.forbidden_terms:
        if term.casefold() in lower_text:
            issues.append(
                {
                    'code': 'forbidden_template_term',
                    'message': (
                        f'{"answer" if answer else "think"} contains a forbidden template term: '
                        f'{term}'
                    ),
                    'retryable': True,
                }
            )
    if contract.requires_json:
        content = text.strip()
        content = re.sub(r'^```(?:json)?\s*|\s*```$', '', content, flags=re.IGNORECASE)
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if not isinstance(parsed, dict | list):
            issues.append(
                {
                    'code': 'answer_format_invalid' if answer else 'think_format_invalid',
                    'message': (
                        f'{"answer" if answer else "think"} does not match required JSON '
                        'template format'
                    ),
                    'retryable': True,
                }
            )
    if answer and (THINK_OPEN_MARKER in text or THINK_CLOSE_MARKER in text):
        issues.append(
            {
                'code': 'answer_contains_reserved_marker',
                'message': 'answer contains reserved think boundary markers',
                'retryable': True,
            }
        )
    if not answer and (THINK_OPEN_MARKER in text or THINK_CLOSE_MARKER in text):
        issues.append(
            {
                'code': 'think_contains_reserved_marker',
                'message': 'think contains reserved think boundary markers',
                'retryable': True,
            }
        )
    summary = {
        'required_sections': list(contract.required_sections),
        'missing_sections': missing_sections,
        'citations_required': contract.citations_required,
        'requires_json': contract.requires_json,
    }
    return issues, summary


def _scenario_binding(
    *,
    scenario_id: str | None,
    scenario_version: str | None,
    scenario_snapshot_id: str | None,
    scenario_context: str | None,
    scenario_evidence_version: str | None,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    snapshot_id = scenario_snapshot_id
    if scenario_id is not None and scenario_version is not None:
        expected_snapshot_id = f'{scenario_id}:{scenario_version}'
        if snapshot_id is None:
            snapshot_id = expected_snapshot_id
        elif snapshot_id != expected_snapshot_id:
            errors.append('answer validation scenario snapshot id does not match scenario version')
    if scenario_evidence_version is not None and (
        scenario_evidence_version not in SCENARIO_EVIDENCE_VERSIONS
    ):
        errors.append('sample scenario evidence version is unknown or unsupported')
    binding = {
        'scenario_id': scenario_id,
        'scenario_version': scenario_version,
        'scenario_snapshot_id': snapshot_id,
        'scenario_context_sha256': (
            _content_digest(scenario_context) if scenario_context is not None else None
        ),
        'scenario_evidence_version': scenario_evidence_version,
    }
    return binding, errors


def validate_scenario_binding(
    *,
    scenario_id: str,
    scenario_version: str,
    scenario_snapshot_id: str,
    scenario_context: str,
    snapshot_data: Mapping[str, Any] | None = None,
    scenario_evidence_version: str | None = None,
) -> list[str]:
    """Validate immutable scenario identity, version, context and field version."""

    _, errors = _scenario_binding(
        scenario_id=scenario_id,
        scenario_version=scenario_version,
        scenario_snapshot_id=scenario_snapshot_id,
        scenario_context=scenario_context,
        scenario_evidence_version=scenario_evidence_version,
    )
    if snapshot_data is not None:
        expected_context = json.dumps(snapshot_data, ensure_ascii=False, sort_keys=True)
        if scenario_context != expected_context:
            errors.append('sample scenario context does not match its snapshot')
    return list(dict.fromkeys(errors))


def validate_generated_think(
    *,
    think: str,
    template: str,
    template_version: str,
    evidence: Sequence[EvidenceRef] = (),
    scenario_id: str | None = None,
    scenario_version: str | None = None,
    scenario_snapshot_id: str | None = None,
    scenario_context: str | None = None,
    scenario_evidence_version: str | None = None,
) -> dict[str, Any]:
    contract = parse_template_contract(template)
    issues: list[dict[str, Any]] = []
    if not think.strip():
        issues.append(
            {
                'code': 'think_empty',
                'message': 'think content must not be empty',
                'retryable': True,
            }
        )
    adherence_issues, adherence_summary = _template_adherence_issues(
        text=think, contract=contract, answer=False
    )
    issues.extend(adherence_issues)
    citations, support = _validate_citations(
        think,
        index=_CitationIndex.build(evidence),
        contract=contract,
    )
    for error in citations['errors']:
        if (
            'requires at least one evidence citation' in error
            or 'has no supporting evidence citation' in error
        ):
            issue_code = 'evidence_support_invalid'
        else:
            issue_code = 'citation_invalid'
        issues.append(
            {
                'code': issue_code,
                'message': error,
                'retryable': True,
            }
        )
    scenario, scenario_errors = _scenario_binding(
        scenario_id=scenario_id,
        scenario_version=scenario_version,
        scenario_snapshot_id=scenario_snapshot_id,
        scenario_context=scenario_context,
        scenario_evidence_version=scenario_evidence_version,
    )
    for error in scenario_errors:
        issues.append(
            {
                'code': 'scenario_version_invalid',
                'message': error,
                'retryable': False,
            }
        )
    issues = issues[:_MAX_VALIDATION_ISSUES]
    return {
        'version': ANSWER_VALIDATION_VERSION,
        'status': 'passed' if not issues else 'needs_review',
        'issues': issues,
        'content_sha256': _content_digest(think),
        'template': {
            'version': template_version,
            'sha256': _content_digest(template),
            'contract': contract.as_dict(),
        },
        'template_adherence': adherence_summary,
        'citations': citations,
        'evidence_support': support,
        'scenario_binding': scenario,
    }


def validate_generated_answer(
    *,
    answer: str,
    template: str,
    template_version: str,
    question: str,
    scenario_context: str,
    scenario_evidence_version: str | None,
    evidence: Sequence[EvidenceRef],
    think_validation: Mapping[str, Any] | None = None,
    scenario_id: str | None = None,
    scenario_version: str | None = None,
    scenario_snapshot_id: str | None = None,
) -> dict[str, Any]:
    del question  # Reserved for future deterministic question/answer checks.
    contract = parse_template_contract(template)
    index = _CitationIndex.build(evidence)
    issues: list[dict[str, Any]] = []

    if not answer.strip():
        issues.append(
            {
                'code': 'answer_empty',
                'message': 'answer content must not be empty',
                'retryable': True,
            }
        )
    adherence_issues, adherence_summary = _template_adherence_issues(
        text=answer, contract=contract, answer=True
    )
    issues.extend(adherence_issues)
    citations, support = _validate_citations(answer, index=index, contract=contract)
    for error in citations['errors']:
        if (
            'requires at least one evidence citation' in error
            or 'has no supporting evidence citation' in error
        ):
            issue_code = 'evidence_support_invalid'
        else:
            issue_code = 'citation_invalid'
        issues.append(
            {
                'code': issue_code,
                'message': error,
                'retryable': True,
            }
        )
    scenario, scenario_errors = _scenario_binding(
        scenario_id=scenario_id,
        scenario_version=scenario_version,
        scenario_snapshot_id=scenario_snapshot_id,
        scenario_context=scenario_context,
        scenario_evidence_version=scenario_evidence_version,
    )
    for error in scenario_errors:
        issues.append(
            {
                'code': 'scenario_version_invalid',
                'message': error,
                'retryable': False,
            }
        )
    think_summary: dict[str, Any] | None = None
    if think_validation is not None:
        think_summary = {
            'version': think_validation.get('version'),
            'status': think_validation.get('status'),
            'issues': list(think_validation.get('issues') or []),
            'content_sha256': think_validation.get('content_sha256'),
            'template': think_validation.get('template'),
            'template_adherence': think_validation.get('template_adherence'),
            'citations': think_validation.get('citations'),
            'evidence_support': think_validation.get('evidence_support'),
            'scenario_binding': think_validation.get('scenario_binding'),
        }
        if think_validation.get('status') != 'passed':
            issues.append(
                {
                    'code': 'think_validation_failed',
                    'message': 'think content failed validation before answer generation',
                    'retryable': False,
                }
            )

    result: dict[str, Any] = {
        'version': ANSWER_VALIDATION_VERSION,
        'status': 'passed' if not issues else 'needs_review',
        'issues': issues,
        'content_sha256': _content_digest(answer),
        'template': {
            'version': template_version,
            'sha256': _content_digest(template),
            'contract': contract.as_dict(),
        },
        'template_adherence': adherence_summary,
        'citations': citations,
        'evidence_support': support,
        'scenario_binding': scenario,
    }
    if think_summary is not None:
        result['think'] = think_summary
    return result


def validation_feedback(validation: Mapping[str, Any], *, stage: str) -> str:
    """Return fixed corrective guidance for one bounded retry attempt."""

    messages = [
        str(issue.get('message'))
        for issue in validation.get('issues', [])
        if isinstance(issue, Mapping) and isinstance(issue.get('message'), str)
    ][:5]
    if not messages:
        messages = ['output failed deterministic validation']
    joined = '; '.join(messages)
    return (
        f'\n上次{stage}输出未通过校验：{joined}。'
        '请严格依据模板要求和给定图谱/场景证据重写，引用必须使用给定证据来源键、'
        '文档页码或场景字段路径，不得补造未引用事实。'
    )


def _validation_issue_list_errors(issues: Any, *, context: str) -> list[str]:
    if not isinstance(issues, list):
        return [f'sample {context} issues must be a list']
    for issue in issues:
        if (
            not isinstance(issue, Mapping)
            or not isinstance(issue.get('code'), str)
            or not issue['code'].strip()
            or not isinstance(issue.get('message'), str)
            or not issue['message'].strip()
            or not isinstance(issue.get('retryable'), bool)
        ):
            return [f'sample {context} issue is invalid']
    return []


_REQUIRED_VALIDATION_FIELDS = (
    'version',
    'status',
    'issues',
    'content_sha256',
    'template',
    'template_adherence',
    'citations',
    'evidence_support',
    'scenario_binding',
)


def _citations_shape_errors(citations: Any, *, context: str) -> list[str]:
    if not isinstance(citations, Mapping):
        return [f'sample {context} citations must be an object']
    items = citations.get('items')
    if not isinstance(items, list):
        return [f'sample {context} citation items must be a list']
    if len(items) > _MAX_RECORDED_CITATIONS:
        return [f'sample {context} citation items exceed the bound']
    for item in items:
        if (
            not isinstance(item, Mapping)
            or not isinstance(item.get('marker'), str)
            or not isinstance(item.get('kind'), str)
            or not isinstance(item.get('valid'), bool)
        ):
            return [f'sample {context} citation item is invalid']
    return []


def _validation_record_shape_errors(validation: Any, *, context: str) -> list[str]:
    if not isinstance(validation, Mapping):
        return [f'sample {context} metadata must be an object']
    if validation.get('version') != ANSWER_VALIDATION_VERSION:
        return [f'sample {context} version is unknown or unsupported']
    status = validation.get('status')
    if status not in {'passed', 'needs_review', 'failed'}:
        return [f'sample {context} status is invalid']
    issue_errors = _validation_issue_list_errors(validation.get('issues'), context=context)
    if issue_errors:
        return issue_errors
    for field in _REQUIRED_VALIDATION_FIELDS[3:]:
        if field not in validation or validation.get(field) is None:
            label = field.replace('_', ' ')
            if field == 'content_sha256':
                label = 'content digest'
            return [f'sample {context} {label} is required']
    content_sha256 = validation.get('content_sha256')
    if not isinstance(content_sha256, str) or not content_sha256.strip():
        return [f'sample {context} content digest is invalid']
    template = validation.get('template')
    if not isinstance(template, Mapping):
        return [f'sample {context} template must be an object']
    template_adherence = validation.get('template_adherence')
    if not isinstance(template_adherence, Mapping):
        return [f'sample {context} template adherence must be an object']
    citation_errors = _citations_shape_errors(validation.get('citations'), context=context)
    if citation_errors:
        return citation_errors
    evidence_support = validation.get('evidence_support')
    if not isinstance(evidence_support, Mapping):
        return [f'sample {context} evidence support must be an object']
    scenario = validation.get('scenario_binding')
    if not isinstance(scenario, Mapping):
        return [f'sample {context} scenario binding must be an object']
    return []


def _turn_validations_shape_errors(turns: Any) -> list[str]:
    if not isinstance(turns, list):
        return ['sample answer validation turns must be a list']
    if len(turns) > MAX_CONVERSATION_TURNS:
        return ['sample answer validation turns exceed the conversation bound']
    seen_indices: set[int] = set()
    seen_ids: set[str] = set()
    for record in turns:
        if not isinstance(record, Mapping):
            return ['sample answer validation turn metadata must be an object']
        turn_index = record.get('turn_index')
        if (
            isinstance(turn_index, bool)
            or not isinstance(turn_index, int)
            or turn_index < 0
            or turn_index in seen_indices
        ):
            return ['sample answer validation turn index is invalid']
        seen_indices.add(turn_index)
        turn_id = record.get('turn_id')
        if not isinstance(turn_id, str) or not turn_id.strip() or turn_id in seen_ids:
            return ['sample answer validation turn id is invalid']
        seen_ids.add(turn_id)
        for field in ('think', 'answer'):
            if field not in record:
                return [f'sample answer validation turn {turn_id} {field} is required']
            value = record.get(field)
            if value is None:
                continue
            nested_errors = _validation_record_shape_errors(
                value, context=f'assistant turn {turn_id} {field} validation'
            )
            if nested_errors:
                return nested_errors
    return []


def _metadata_validation_shape_errors(validation: Any) -> list[str]:
    shape_errors = _validation_record_shape_errors(validation, context='answer validation')
    if shape_errors:
        return shape_errors
    if 'turns' in validation:
        turn_errors = _turn_validations_shape_errors(validation.get('turns'))
        if turn_errors:
            return turn_errors
    think_validation = validation.get('think')
    if think_validation is not None:
        think_errors = _validation_record_shape_errors(think_validation, context='think validation')
        if think_errors:
            return think_errors
    return []


def _conversation_turn_validation_errors(
    sample: Any,
    *,
    validation: Mapping[str, Any] | None,
    include_think: Any,
    answer_template: str,
    answer_template_version: str,
    think_template: str,
    think_template_version: str,
    scenario_id: str | None,
    scenario_version: str | None,
    scenario_snapshot_id: str | None,
    scenario_context: str,
    scenario_evidence_version: str | None,
) -> list[str]:
    conversation = getattr(sample, 'conversation', None)
    if conversation is None:
        return []
    turns = getattr(conversation, 'turns', None)
    if not isinstance(turns, list | tuple):
        return []
    errors: list[str] = []
    stored_by_index: dict[int, Mapping[str, Any]] | None = None
    if validation is not None:
        if 'turns' not in validation:
            errors.append(
                'sample answer validation turns are required for multi-turn conversations'
            )
        else:
            stored_by_index = {}
            stored_turns = validation.get('turns')
            if isinstance(stored_turns, list):
                for record in stored_turns:
                    if isinstance(record, Mapping) and isinstance(record.get('turn_index'), int):
                        stored_by_index[record['turn_index']] = record
    assistant_turn_indices: set[int] = set()
    for turn in turns:
        role = getattr(turn, 'role', None)
        if getattr(role, 'value', role) != ConversationTurnRole.ASSISTANT.value:
            continue
        turn_index = getattr(turn, 'turn_index', None)
        if isinstance(turn_index, int) and not isinstance(turn_index, bool):
            assistant_turn_indices.add(turn_index)
        turn_id_value = getattr(turn, 'turn_id', None)
        turn_id = (
            turn_id_value
            if isinstance(turn_id_value, str) and turn_id_value.strip()
            else str(turn_index)
        )
        turn_evidence_value = getattr(turn, 'evidence', None)
        turn_evidence = (
            [item for item in turn_evidence_value if isinstance(item, EvidenceRef)]
            if isinstance(turn_evidence_value, list | tuple)
            else []
        )
        turn_think = getattr(turn, 'think', None)
        turn_answer = getattr(turn, 'answer', None)
        think_validation: dict[str, Any] | None = None
        if include_think is True:
            if not isinstance(turn_think, str) or not turn_think.strip():
                errors.append(f'assistant turn {turn_id} think is required')
            think_validation = validate_generated_think(
                think=turn_think if isinstance(turn_think, str) else '',
                template=think_template,
                template_version=think_template_version,
                evidence=turn_evidence,
                scenario_id=scenario_id,
                scenario_version=scenario_version,
                scenario_snapshot_id=scenario_snapshot_id,
                scenario_context=scenario_context,
                scenario_evidence_version=scenario_evidence_version,
            )
            for issue in think_validation.get('issues', []):
                if isinstance(issue, Mapping) and isinstance(issue.get('message'), str):
                    errors.append(f'assistant turn {turn_id} think: {issue["message"][:500]}')
        elif include_think is False and turn_think is not None:
            errors.append(
                f'assistant turn {turn_id} think must be omitted when include_think is disabled'
            )
        answer_validation: dict[str, Any] | None = None
        if isinstance(turn_answer, str) and turn_answer.strip():
            answer_validation = validate_generated_answer(
                answer=turn_answer,
                template=answer_template,
                template_version=answer_template_version,
                question=getattr(sample, 'question', '') or '',
                scenario_context=scenario_context,
                scenario_evidence_version=scenario_evidence_version,
                evidence=turn_evidence,
                think_validation=think_validation,
                scenario_id=scenario_id,
                scenario_version=scenario_version,
                scenario_snapshot_id=scenario_snapshot_id,
            )
            for issue in answer_validation.get('issues', []):
                if isinstance(issue, Mapping) and isinstance(issue.get('message'), str):
                    errors.append(f'assistant turn {turn_id} answer: {issue["message"][:500]}')
        elif turn_answer is not None and not getattr(turn, 'tool_calls', None):
            errors.append(f'assistant turn {turn_id} answer is empty')
        if stored_by_index is not None:
            record = stored_by_index.get(turn_index) if isinstance(turn_index, int) else None
            if record is None:
                errors.append(
                    f'sample answer validation is missing assistant turn {turn_id} metadata'
                )
                continue
            if record.get('turn_id') != turn_id:
                errors.append(f'sample answer validation assistant turn {turn_id} id mismatch')
            stored_think = record.get('think')
            if think_validation is not None:
                if not isinstance(stored_think, Mapping):
                    errors.append(
                        f'sample answer validation assistant turn {turn_id} think is required'
                    )
                elif any(
                    stored_think.get(key) != think_validation.get(key)
                    for key in _REQUIRED_VALIDATION_FIELDS
                ):
                    errors.append(
                        f'assistant turn {turn_id} think validation does not match its current content'
                    )
            elif stored_think is not None:
                errors.append(
                    f'assistant turn {turn_id} think validation must be omitted when disabled'
                )
            stored_answer = record.get('answer')
            if answer_validation is not None:
                if not isinstance(stored_answer, Mapping):
                    errors.append(
                        f'sample answer validation assistant turn {turn_id} answer is required'
                    )
                elif any(
                    stored_answer.get(key) != answer_validation.get(key)
                    for key in _REQUIRED_VALIDATION_FIELDS
                ):
                    errors.append(
                        f'assistant turn {turn_id} answer validation does not match its current content'
                    )
            elif stored_answer is not None:
                errors.append(
                    f'sample answer validation assistant turn {turn_id} answer is unexpected'
                )
    if stored_by_index is not None and set(stored_by_index) != assistant_turn_indices:
        errors.append('sample answer validation turns do not map exactly to assistant turns')
    return errors


def answer_validation_errors(sample: Any) -> list[str]:
    """Validate stored answer/think content and its recorded validation metadata.

    Legacy samples without ``answer_validation`` metadata are accepted unless
    their current answer objectively violates a template requirement or cites
    undeclared evidence. Samples carrying validation metadata must still match
    the recomputed result so metadata cannot be forged to hide invalid content.
    """

    metadata = getattr(sample, 'metadata', None)
    if not isinstance(metadata, Mapping):
        metadata = {}
    answer = getattr(sample, 'answer', '')
    think = getattr(sample, 'think', None)
    evidence = getattr(sample, 'evidence', None)
    if not isinstance(answer, str):
        return ['sample answer must be text']
    if not isinstance(evidence, list | tuple):
        evidence = []
    evidence_refs = [item for item in evidence if isinstance(item, EvidenceRef)]
    include_think = metadata.get('include_think')
    template = metadata.get('answer_template_snapshot')
    template_version = metadata.get('answer_template_version')
    errors: list[str] = []
    validation = metadata.get('answer_validation')
    if validation is not None:
        if (
            'answer_validation_version' in metadata
            and metadata.get('answer_validation_version') != ANSWER_VALIDATION_VERSION
        ):
            return ['sample answer validation version is unknown or unsupported']
        shape_errors = _metadata_validation_shape_errors(validation)
        if shape_errors:
            return shape_errors
        if include_think is False and 'think' in validation:
            return ['think validation must be omitted when include_think is disabled']
    elif 'answer_validation_version' in metadata:
        return ['sample answer validation metadata marker is incomplete']

    objective_template = template if isinstance(template, str) and template.strip() else ''
    objective_version = template_version if isinstance(template_version, str) else ''
    provenance = getattr(sample, 'provenance', None)
    scenario_snapshot_id = getattr(provenance, 'scenario_snapshot_id', None)
    scenario_id = getattr(sample, 'scenario_id', None)
    scenario_version = getattr(sample, 'scenario_version', None)
    scenario_context = getattr(sample, 'scenario_context', '')
    scenario_evidence_version = metadata.get('scenario_evidence_version')

    recomputed = validate_generated_answer(
        answer=answer,
        template=objective_template or 'legacy-answer-template',
        template_version=objective_version or 'legacy-answer-template',
        question=getattr(sample, 'question', ''),
        scenario_context=scenario_context if isinstance(scenario_context, str) else '',
        scenario_evidence_version=(
            scenario_evidence_version if isinstance(scenario_evidence_version, str) else None
        ),
        evidence=evidence_refs,
        scenario_id=scenario_id if isinstance(scenario_id, str) else None,
        scenario_version=scenario_version if isinstance(scenario_version, str) else None,
        scenario_snapshot_id=(
            scenario_snapshot_id if isinstance(scenario_snapshot_id, str) else None
        ),
    )
    recomputed_issue_messages = [
        str(issue['message'])
        for issue in recomputed.get('issues', [])
        if isinstance(issue, Mapping) and isinstance(issue.get('message'), str)
    ]
    errors.extend(message[:500] for message in recomputed_issue_messages[:20])

    think_template_value = metadata.get('think_template_snapshot')
    think_version_value = metadata.get('think_template_version')
    think_template = (
        think_template_value
        if isinstance(think_template_value, str) and think_template_value.strip()
        else None
    )
    think_version = (
        think_version_value
        if isinstance(think_version_value, str) and think_version_value.strip()
        else None
    )
    if include_think is True:
        if not isinstance(think, str) or not think.strip():
            errors.append('sample think field is required when include_think is enabled')
        if validation is not None and think_template is None:
            errors.append('sample think template snapshot is required for validation')
        if validation is not None and think_version is None:
            errors.append('sample think template version is required for validation')
        think_validation = validate_generated_think(
            think=think if isinstance(think, str) else '',
            template=think_template or 'legacy-think-template',
            template_version=think_version or 'legacy-think-template',
            evidence=evidence_refs,
            scenario_id=scenario_id if isinstance(scenario_id, str) else None,
            scenario_version=scenario_version if isinstance(scenario_version, str) else None,
            scenario_snapshot_id=(
                scenario_snapshot_id if isinstance(scenario_snapshot_id, str) else None
            ),
            scenario_context=scenario_context if isinstance(scenario_context, str) else '',
            scenario_evidence_version=(
                scenario_evidence_version if isinstance(scenario_evidence_version, str) else None
            ),
        )
        for issue in think_validation.get('issues', []):
            if isinstance(issue, Mapping) and isinstance(issue.get('message'), str):
                errors.append(str(issue['message'])[:500])
        if validation is None:
            if think_validation.get('status') != 'passed':
                errors.append('sample think content failed validation')
        else:
            stored_think = validation.get('think')
            if not isinstance(stored_think, Mapping):
                errors.append(
                    'sample think validation metadata is required when include_think is enabled'
                )
            else:
                if stored_think.get('status') != 'passed':
                    errors.append('sample think validation status is not passed')
                elif stored_think.get('issues'):
                    errors.append(
                        'sample think validation status conflicts with its recorded issues'
                    )
                for key in _REQUIRED_VALIDATION_FIELDS:
                    if stored_think.get(key) != think_validation.get(key):
                        errors.append('sample think validation does not match its current content')
                        break
    elif include_think is False and think is not None:
        errors.append('sample think field must be omitted when include_think is disabled')
    turn_include_think = include_think
    if not isinstance(turn_include_think, bool):
        conversation = getattr(sample, 'conversation', None)
        conversation_include_think = getattr(conversation, 'include_think', None)
        if isinstance(conversation_include_think, bool):
            turn_include_think = conversation_include_think
    errors.extend(
        _conversation_turn_validation_errors(
            sample,
            validation=validation if isinstance(validation, Mapping) else None,
            include_think=turn_include_think,
            answer_template=objective_template or 'legacy-answer-template',
            answer_template_version=objective_version or 'legacy-answer-template',
            think_template=think_template or 'legacy-think-template',
            think_template_version=think_version or 'legacy-think-template',
            scenario_id=scenario_id if isinstance(scenario_id, str) else None,
            scenario_version=scenario_version if isinstance(scenario_version, str) else None,
            scenario_snapshot_id=(
                scenario_snapshot_id if isinstance(scenario_snapshot_id, str) else None
            ),
            scenario_context=scenario_context if isinstance(scenario_context, str) else '',
            scenario_evidence_version=(
                scenario_evidence_version if isinstance(scenario_evidence_version, str) else None
            ),
        )
    )
    if not isinstance(validation, Mapping):
        return list(dict.fromkeys(errors))[:20]

    stored_answer_digest = validation.get('content_sha256')
    if stored_answer_digest != recomputed.get('content_sha256'):
        errors.append('sample answer validation content digest does not match its current content')
    stored_status = validation.get('status')
    if stored_status != 'passed':
        errors.append('sample answer validation status is not passed')
    elif validation.get('issues'):
        errors.append('sample answer validation status conflicts with its recorded issues')
    stored_scenario = validation.get('scenario_binding')
    recomputed_scenario = recomputed.get('scenario_binding')
    if stored_scenario != recomputed_scenario:
        errors.append('sample answer validation scenario binding does not match the sample')
    stored_template = validation.get('template')
    recomputed_template = recomputed.get('template')
    if stored_template != recomputed_template:
        errors.append('sample answer validation template binding does not match metadata')
    if validation.get('template_adherence') != recomputed.get('template_adherence'):
        errors.append('sample answer validation template adherence does not match its content')
    stored_citations = validation.get('citations')
    recomputed_citations = recomputed.get('citations')
    if stored_citations != recomputed_citations:
        errors.append('sample answer validation citations do not match its answer')
    if validation.get('evidence_support') != recomputed.get('evidence_support'):
        errors.append('sample answer validation evidence support does not match its answer')
    if stored_status == 'passed' and recomputed_issue_messages:
        errors.append('sample answer validation status does not match its current content')
    return list(dict.fromkeys(errors))[:20]


def answer_validation_summary(validation: Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe compact summary for diagnostics or logs."""

    issues = validation.get('issues')
    return {
        'version': validation.get('version'),
        'status': validation.get('status'),
        'issue_codes': [str(issue.get('code')) for issue in issues if isinstance(issue, Mapping)]
        if isinstance(issues, list)
        else [],
    }


__all__ = [
    'ANSWER_VALIDATION_MAX_ATTEMPTS',
    'ANSWER_VALIDATION_VERSION',
    'SCENARIO_EVIDENCE_VERSIONS',
    'TemplateContract',
    'answer_validation_errors',
    'answer_validation_summary',
    'parse_template_contract',
    'render_generation_template',
    'validate_generated_answer',
    'validate_generated_think',
    'validate_scenario_binding',
    'validation_feedback',
]
