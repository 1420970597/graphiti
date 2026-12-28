#!/usr/bin/env python3
"""Offline structural comparison of two versioned PDF chunking profiles.

The comparator parses each local PDF once, builds one source-block snapshot,
chunks that same snapshot with two strategy versions using identical length and
overlap parameters, and prints only sanitized structural JSON to stdout. It does
not use OCR, an LLM, the network, a database, or persist source text.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from itertools import pairwise
from pathlib import Path
from typing import Any

from business_core.documents import (
    CHUNKING_STRATEGY_VERSION,
    SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    ChunkingStrategyVersion,
    CorpusScope,
    DocumentChunk,
    DocumentSourceBlock,
    PageContent,
    build_chunk_diagnostics,
    build_document_integrity_report,
    chunk_source_blocks,
    rendered_section_prefix,
    sha256_bytes,
    source_blocks_from_pages,
)
from business_core.parsers import PyMuPdfPageParser

DEFAULT_PARSER_VERSION = 'pymupdf-structure-v3'
DEFAULT_CORPUS_ID = 'chunk-profile-comparison'
DEFAULT_GROUP_ID = 'chunk-profile-comparison'
REPORT_KIND = 'offline_structural_chunk_profile_comparison'
MAX_PDF_BYTES = 128 * 1024 * 1024
SENTENCE_END_PUNCTUATION = '\u3002\uff01\uff1f\uff1b!?;.'
RIGHT_CLOSERS = (
    '"\'\u2019\u201d\u300d\u300f\u300b\u3011\u3015\u3009'
    '\uff09\uff3d\uff5d\u3017\u3019\u301b\u203a\u00bb)]}'
)


def default_strategy_versions() -> tuple[ChunkingStrategyVersion, ChunkingStrategyVersion]:
    return CHUNKING_STRATEGY_VERSION, SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION


def _is_heading_block(block: DocumentSourceBlock) -> bool:
    return block.block_type == 'heading' or block.locator.kind == 'heading'


def _median(values: Sequence[int]) -> float | int | None:
    return statistics.median(values) if values else None


def _max(values: Sequence[int]) -> int | None:
    return max(values) if values else None


def _locator_signature(locator: Any) -> tuple[Any, ...]:
    return (
        locator.kind,
        locator.block_start if locator.block_start is not None else -1,
        locator.block_end if locator.block_end is not None else -1,
        locator.char_start if locator.char_start is not None else -1,
        locator.char_end if locator.char_end is not None else -1,
        locator.page_start if locator.page_start is not None else -1,
        locator.page_end if locator.page_end is not None else -1,
        locator.table_index if locator.table_index is not None else -1,
        locator.row_index if locator.row_index is not None else -1,
        locator.section_path,
    )


def _chunk_signature(chunk: DocumentChunk) -> tuple[Any, ...]:
    return (
        chunk.page_start if chunk.page_start is not None else -1,
        chunk.page_end if chunk.page_end is not None else -1,
        chunk.section_path,
        chunk.overlap_characters,
        chunk.text_sha256,
        tuple(sorted(_locator_signature(locator) for locator in chunk.source_locators)),
    )


def _is_table_chunk(chunk: DocumentChunk) -> bool:
    return any(
        locator.kind == 'table_row' or locator.table_index is not None
        for locator in chunk.source_locators
    )


def _ends_with_sentence_punctuation(text: str) -> bool:
    stripped = text.rstrip()
    while stripped and stripped[-1] in RIGHT_CLOSERS:
        stripped = stripped[:-1].rstrip()
    return bool(stripped) and stripped[-1] in SENTENCE_END_PUNCTUATION


def _boundary_punctuation_stats(chunks: Sequence[DocumentChunk]) -> dict[str, Any]:
    ordered = sorted(chunks, key=lambda chunk: (chunk.document_id, chunk.sequence))
    numerator = 0
    denominator = 0
    for left, right in pairwise(ordered):
        if left.document_id != right.document_id:
            continue
        if right.sequence != left.sequence + 1:
            continue
        if left.section_path != right.section_path:
            continue
        if _is_table_chunk(left) or _is_table_chunk(right):
            continue
        denominator += 1
        if _ends_with_sentence_punctuation(left.text):
            numerator += 1
    return {
        'punctuated_boundary_count': numerator,
        'qualifying_boundary_pair_count': denominator,
        'punctuated_boundary_ratio': numerator / denominator if denominator else None,
    }


def chunk_difference_summary(
    baseline_chunks: Sequence[DocumentChunk], candidate_chunks: Sequence[DocumentChunk]
) -> dict[str, int]:
    baseline = Counter(_chunk_signature(chunk) for chunk in baseline_chunks)
    candidate = Counter(_chunk_signature(chunk) for chunk in candidate_chunks)
    baseline_only = sum((baseline - candidate).values())
    candidate_only = sum((candidate - baseline).values())
    return {
        'baseline_only_chunk_count': baseline_only,
        'candidate_only_chunk_count': candidate_only,
        'different_chunk_count': baseline_only + candidate_only,
        'chunk_count_delta': len(candidate_chunks) - len(baseline_chunks),
    }


def _core_body_length(chunk: DocumentChunk, max_characters: int) -> int:
    prefix = rendered_section_prefix(
        chunk.section_path, max_characters, chunk.chunking_strategy_version
    )
    content = chunk.text
    if prefix and chunk.text.startswith(f'{prefix}\n'):
        content = chunk.text[len(prefix) + 1 :]
    return len(content) - chunk.overlap_characters - 1


def analyze_chunk_strategy(
    blocks: Sequence[DocumentSourceBlock],
    chunks: Sequence[DocumentChunk],
    *,
    document_id: str,
    declared_page_count: int,
    min_characters: int,
    max_characters: int,
    overlap_characters: int,
    strategy_version: str,
    corpus_id: str = DEFAULT_CORPUS_ID,
) -> dict[str, Any]:
    """Summarize one strategy's chunks and verify locators and source coverage."""

    source_blocks = [block for block in blocks if block.document_id == document_id]
    block_start_counts = Counter(
        (block.document_id, block.locator.block_start)
        for block in source_blocks
        if block.locator.block_start is not None
    )
    duplicate_block_starts = sum(count - 1 for count in block_start_counts.values() if count > 1)
    ambiguous_block_starts = {
        block_start for block_start, count in block_start_counts.items() if count > 1
    }
    block_index: dict[tuple[str, int], DocumentSourceBlock] = {}
    for block in source_blocks:
        block_start = block.locator.block_start
        if block_start is None:
            continue
        key = (block.document_id, block_start)
        if key in ambiguous_block_starts:
            continue
        block_index[key] = block
    target_blocks = [
        block
        for block in source_blocks
        if block.block_type != 'boilerplate' and not _is_heading_block(block)
    ]
    coverage_states: dict[int, dict[str, Any]] = {}
    blocks_without_source_char_start = 0
    for block in target_blocks:
        if block.locator.char_start is None:
            blocks_without_source_char_start += 1
        coverage_states[id(block)] = {
            'block': block,
            'covered': bytearray(len(block.text)),
        }

    counters = {
        'chunk_id_mismatches': 0,
        'duplicate_chunk_ids': 0,
        'duplicate_block_starts': duplicate_block_starts,
        'chunk_sequence_mismatches': 0,
        'chunk_document_id_mismatches': 0,
        'chunks_missing_source_locators': 0,
        'chunk_page_bounds_invalid': 0,
        'chunk_page_bounds_locator_mismatch': 0,
        'chunk_text_sha256_mismatches': 0,
        'chunk_strategy_version_mismatches': 0,
        'locator_invalid_block_references': 0,
        'locator_boilerplate_references': 0,
        'locator_kind_or_table_identity_mismatches': 0,
        'locator_page_bounds_invalid': 0,
        'locator_page_bounds_block_mismatch': 0,
        'locator_char_bounds_missing': 0,
        'locator_char_bounds_invalid': 0,
        'recovered_fragment_not_in_chunk_text': 0,
    }
    lengths: list[int] = []
    overlaps: list[int] = []
    overlap_exceeds_configured = 0
    overlap_exceeds_half_core = 0
    overlap_bound_violations = 0
    chunk_id_counts: Counter[str] = Counter()
    chunk_positions: Counter[str] = Counter()
    returned_versions: set[str] = set()

    for chunk in chunks:
        returned_versions.add(chunk.chunking_strategy_version)
        chunk_id_counts[chunk.chunk_id] += 1
        expected_position = chunk_positions[chunk.document_id]
        chunk_positions[chunk.document_id] += 1

        if chunk.document_id != document_id:
            counters['chunk_document_id_mismatches'] += 1
        elif chunk.sequence != expected_position:
            counters['chunk_sequence_mismatches'] += 1
        if chunk.chunk_id != f'{corpus_id}:{document_id}:{chunk.sequence}':
            counters['chunk_id_mismatches'] += 1
        if chunk.chunking_strategy_version != strategy_version:
            counters['chunk_strategy_version_mismatches'] += 1
        if chunk.text_sha256 != sha256_bytes(chunk.text.encode()):
            counters['chunk_text_sha256_mismatches'] += 1
        if not chunk.source_locators:
            counters['chunks_missing_source_locators'] += 1

        length = len(chunk.text)
        lengths.append(length)
        overlaps.append(chunk.overlap_characters)
        overlap_violates = chunk.overlap_characters > overlap_characters
        if overlap_violates:
            overlap_exceeds_configured += 1
        if chunk.overlap_characters > 0:
            core_length = _core_body_length(chunk, max_characters)
            if core_length < 0 or chunk.overlap_characters > core_length // 2:
                overlap_exceeds_half_core += 1
                overlap_violates = True
        if overlap_violates:
            overlap_bound_violations += 1

        if (
            chunk.page_start is None
            or chunk.page_end is None
            or chunk.page_start < 1
            or chunk.page_end < chunk.page_start
            or chunk.page_end > declared_page_count
        ):
            counters['chunk_page_bounds_invalid'] += 1

        locator_pages: list[tuple[int, int]] = []
        for locator in chunk.source_locators:
            locator_page_valid = (
                locator.page_start is not None
                and locator.page_end is not None
                and 1 <= locator.page_start <= locator.page_end <= declared_page_count
            )
            if not locator_page_valid:
                counters['locator_page_bounds_invalid'] += 1
            else:
                assert locator.page_start is not None and locator.page_end is not None
                locator_pages.append((locator.page_start, locator.page_end))

            block = (
                block_index.get((chunk.document_id, locator.block_start))
                if locator.block_start is not None
                else None
            )
            if block is None or locator.block_end != block.locator.block_end:
                counters['locator_invalid_block_references'] += 1
                continue
            if block.block_type == 'boilerplate':
                counters['locator_boilerplate_references'] += 1
                continue
            if (
                locator.kind != block.locator.kind
                or locator.table_index != block.locator.table_index
                or locator.row_index != block.locator.row_index
            ):
                counters['locator_kind_or_table_identity_mismatches'] += 1
            if locator_page_valid and (locator.page_start, locator.page_end) != (
                block.locator.page_start,
                block.locator.page_end,
            ):
                counters['locator_page_bounds_block_mismatch'] += 1
            if _is_heading_block(block):
                continue

            state = coverage_states.get(id(block))
            if state is None:
                continue
            if locator.char_start is None or locator.char_end is None:
                counters['locator_char_bounds_missing'] += 1
                continue
            base = block.locator.char_start if block.locator.char_start is not None else 0
            relative_start = locator.char_start - base
            relative_end = locator.char_end - base
            if not (0 <= relative_start < relative_end <= len(block.text)):
                counters['locator_char_bounds_invalid'] += 1
                continue
            fragment = block.text[relative_start:relative_end]
            if fragment not in chunk.text:
                counters['recovered_fragment_not_in_chunk_text'] += 1
                continue
            state['covered'][relative_start:relative_end] = b'\x01' * (
                relative_end - relative_start
            )

        if locator_pages:
            if chunk.page_start != min(
                start for start, _ in locator_pages
            ) or chunk.page_end != max(end for _, end in locator_pages):
                counters['chunk_page_bounds_locator_mismatch'] += 1
        elif chunk.page_start is not None or chunk.page_end is not None:
            counters['chunk_page_bounds_locator_mismatch'] += 1

    counters['duplicate_chunk_ids'] = sum(
        count - 1 for count in chunk_id_counts.values() if count > 1
    )

    uncovered_nonwhitespace = 0
    total_nonwhitespace = 0
    blocks_with_uncovered = 0
    uncovered_block_examples: list[dict[str, Any]] = []
    for state in coverage_states.values():
        block = state['block']
        covered = state['covered']
        uncovered = 0
        for index, character in enumerate(block.text):
            if character.isspace():
                continue
            total_nonwhitespace += 1
            if not covered[index]:
                uncovered += 1
        if not uncovered:
            continue
        uncovered_nonwhitespace += uncovered
        blocks_with_uncovered += 1
        if len(uncovered_block_examples) < 10:
            uncovered_block_examples.append(
                {
                    'sequence': block.sequence,
                    'block_type': block.block_type,
                    'page_start': block.locator.page_start,
                    'page_end': block.locator.page_end,
                    'uncovered_nonwhitespace_characters': uncovered,
                    'source_char_start_present': block.locator.char_start is not None,
                }
            )

    target_count = len(target_blocks)
    diagnostics = build_chunk_diagnostics(
        source_blocks,
        list(chunks),
        min_characters=min_characters,
        max_characters=max_characters,
        overlap_characters=overlap_characters,
    )
    return {
        'chunking_strategy_version': strategy_version,
        'returned_strategy_versions': sorted(returned_versions),
        'chunk_count': len(chunks),
        'length': {
            'median': _median(lengths),
            'max': _max(lengths),
            'below_min_count': sum(1 for length in lengths if length < min_characters),
            'exceeds_max_count': sum(1 for length in lengths if length > max_characters),
        },
        'overlap': {
            'median': _median(overlaps),
            'max': _max(overlaps),
            'total': sum(overlaps),
            'exceeds_configured_count': overlap_exceeds_configured,
            'exceeds_half_core_count': overlap_exceeds_half_core,
            'bound_violation_count': overlap_bound_violations,
        },
        'boundary_punctuation': _boundary_punctuation_stats(chunks),
        'diagnostics': diagnostics.model_dump(mode='json'),
        'integrity': {
            **counters,
            'total_anomalies': sum(counters.values()),
        },
        'coverage': {
            'target_block_count': target_count,
            'blocks_without_source_char_start_count': blocks_without_source_char_start,
            'nonwhitespace_characters_total': total_nonwhitespace,
            'covered_nonwhitespace_characters': (total_nonwhitespace - uncovered_nonwhitespace),
            'uncovered_nonwhitespace_characters': uncovered_nonwhitespace,
            'blocks_with_uncovered_nonwhitespace_count': blocks_with_uncovered,
            'nonwhitespace_coverage_complete': (
                None
                if target_count == 0
                else duplicate_block_starts == 0 and uncovered_nonwhitespace == 0
            ),
            'uncovered_block_examples': uncovered_block_examples,
        },
    }


def _validate_profile_parameters(
    *, min_characters: int, max_characters: int, overlap_characters: int
) -> None:
    if max_characters < 256:
        raise ValueError('max_characters must be at least 256')
    if overlap_characters < 0 or overlap_characters >= max_characters:
        raise ValueError('overlap_characters must be non-negative and smaller than max_characters')
    if min_characters < 0 or min_characters + overlap_characters >= max_characters:
        raise ValueError(
            'min_characters plus overlap_characters must be smaller than max_characters'
        )


def compare_document_pages(
    *,
    document_id: str,
    declared_page_count: int,
    pages: Sequence[PageContent],
    min_characters: int = 0,
    max_characters: int = 4_000,
    overlap_characters: int = 400,
    parser_version: str = DEFAULT_PARSER_VERSION,
    baseline_version: ChunkingStrategyVersion | None = None,
    candidate_version: ChunkingStrategyVersion | None = None,
) -> dict[str, Any]:
    """Compare both strategies on one parsed page snapshot and one block snapshot."""

    _validate_profile_parameters(
        min_characters=min_characters,
        max_characters=max_characters,
        overlap_characters=overlap_characters,
    )
    default_baseline, default_candidate = default_strategy_versions()
    baseline = baseline_version or default_baseline
    candidate = candidate_version or default_candidate
    page_list = list(pages)
    integrity = build_document_integrity_report(declared_page_count, page_list)
    source_blocks = source_blocks_from_pages(page_list)
    effective_block_count = sum(1 for block in source_blocks if block.block_type != 'boilerplate')
    scope = CorpusScope(
        corpus_id=DEFAULT_CORPUS_ID,
        group_id=DEFAULT_GROUP_ID,
        display_name='Offline chunk profile comparison',
    )

    baseline_chunks = chunk_source_blocks(
        source_blocks,
        scope=scope,
        parser_version=parser_version,
        max_characters=max_characters,
        overlap_characters=overlap_characters,
        min_characters=min_characters,
        chunking_strategy_version=baseline,
    )
    candidate_chunks = chunk_source_blocks(
        source_blocks,
        scope=scope,
        parser_version=parser_version,
        max_characters=max_characters,
        overlap_characters=overlap_characters,
        min_characters=min_characters,
        chunking_strategy_version=candidate,
    )
    baseline_stats = analyze_chunk_strategy(
        source_blocks,
        baseline_chunks,
        document_id=document_id,
        declared_page_count=declared_page_count,
        min_characters=min_characters,
        max_characters=max_characters,
        overlap_characters=overlap_characters,
        strategy_version=baseline,
        corpus_id=scope.corpus_id,
    )
    candidate_stats = analyze_chunk_strategy(
        source_blocks,
        candidate_chunks,
        document_id=document_id,
        declared_page_count=declared_page_count,
        min_characters=min_characters,
        max_characters=max_characters,
        overlap_characters=overlap_characters,
        strategy_version=candidate,
        corpus_id=scope.corpus_id,
    )
    return {
        'status': 'ok',
        'file_sha256': document_id,
        'declared_page_count': declared_page_count,
        'parsed_page_count': len(page_list),
        'missing_page_count': len(integrity.missing_pages),
        'empty_text_page_count': len(integrity.empty_text_pages),
        'has_extractable_text': any(page.text.strip() for page in page_list),
        'pending_visual_page_count': len(integrity.unresolved_visual_pages),
        'pending_visual_pages': integrity.unresolved_visual_pages,
        'source_block_count': len(source_blocks),
        'effective_block_count': effective_block_count,
        'strategies': {
            'baseline': baseline_stats,
            'candidate': candidate_stats,
        },
        'comparison': chunk_difference_summary(baseline_chunks, candidate_chunks),
    }


def build_comparison_report(
    documents_: Sequence[dict[str, Any]],
    *,
    min_characters: int,
    max_characters: int,
    overlap_characters: int,
    parser_version: str,
    baseline_version: str,
    candidate_version: str,
    duplicate_skipped_count: int = 0,
) -> dict[str, Any]:
    ok_documents = [document for document in documents_ if document.get('status') == 'ok']
    boundary_punctuation: dict[str, dict[str, Any]] = {}
    for role in ('baseline', 'candidate'):
        numerator = sum(
            document['strategies'][role]['boundary_punctuation']['punctuated_boundary_count']
            for document in ok_documents
        )
        denominator = sum(
            document['strategies'][role]['boundary_punctuation']['qualifying_boundary_pair_count']
            for document in ok_documents
        )
        boundary_punctuation[role] = {
            'punctuated_boundary_count': numerator,
            'qualifying_boundary_pair_count': denominator,
            'punctuated_boundary_ratio': numerator / denominator if denominator else None,
        }
    totals = {
        'document_count': len(documents_),
        'failed_document_count': len(documents_) - len(ok_documents),
        'duplicate_skipped_count': duplicate_skipped_count,
        'declared_page_count': sum(document['declared_page_count'] for document in ok_documents),
        'parsed_page_count': sum(document['parsed_page_count'] for document in ok_documents),
        'pending_visual_page_count': sum(
            document['pending_visual_page_count'] for document in ok_documents
        ),
        'effective_block_count': sum(
            document['effective_block_count'] for document in ok_documents
        ),
        'baseline_chunk_count': sum(
            document['strategies']['baseline']['chunk_count'] for document in ok_documents
        ),
        'candidate_chunk_count': sum(
            document['strategies']['candidate']['chunk_count'] for document in ok_documents
        ),
        'baseline_uncovered_nonwhitespace_characters': sum(
            document['strategies']['baseline']['coverage']['uncovered_nonwhitespace_characters']
            for document in ok_documents
        ),
        'candidate_uncovered_nonwhitespace_characters': sum(
            document['strategies']['candidate']['coverage']['uncovered_nonwhitespace_characters']
            for document in ok_documents
        ),
        'baseline_integrity_anomaly_count': sum(
            document['strategies']['baseline']['integrity']['total_anomalies']
            for document in ok_documents
        ),
        'candidate_integrity_anomaly_count': sum(
            document['strategies']['candidate']['integrity']['total_anomalies']
            for document in ok_documents
        ),
        'different_chunk_count': sum(
            document['comparison']['different_chunk_count'] for document in ok_documents
        ),
        'boundary_punctuation': boundary_punctuation,
    }
    return {
        'report_kind': REPORT_KIND,
        'comparison_type': 'structural_only',
        'notes': [
            'Structural comparison only: chunk boundaries, lengths, overlap, locator '
            'integrity, and non-whitespace source coverage are reported; semantic accuracy '
            'is not evaluated.',
            'No extraction success rate is reported; PDFs without extractable text have '
            'has_extractable_text=false and zero chunks.',
        ],
        'parameters': {
            'min_characters': min_characters,
            'max_characters': max_characters,
            'overlap_characters': overlap_characters,
            'parser_version': parser_version,
        },
        'strategy_versions': {
            'baseline': baseline_version,
            'candidate': candidate_version,
        },
        'document_count': len(documents_),
        'duplicate_skipped_count': duplicate_skipped_count,
        'documents': list(documents_),
        'totals': totals,
    }


def _read_pdf_bytes(pdf_path: Path) -> bytes:
    if pdf_path.stat().st_size > MAX_PDF_BYTES:
        raise ValueError('PDF file exceeds maximum size')
    with pdf_path.open('rb') as handle:
        pdf_bytes = handle.read(MAX_PDF_BYTES + 1)
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ValueError('PDF file exceeds maximum size')
    return pdf_bytes


def compare_pdf_directory(
    pdf_directory: Path,
    *,
    min_characters: int = 0,
    max_characters: int = 4_000,
    overlap_characters: int = 400,
    parser_version: str = DEFAULT_PARSER_VERSION,
    parser: Any | None = None,
) -> dict[str, Any]:
    """Parse each local PDF once and emit a sanitized structural report."""

    _validate_profile_parameters(
        min_characters=min_characters,
        max_characters=max_characters,
        overlap_characters=overlap_characters,
    )
    if not pdf_directory.is_dir():
        raise ValueError('pdf_directory must be an existing directory')
    pdf_paths = sorted(
        (
            path
            for path in pdf_directory.iterdir()
            if path.is_file() and path.suffix.lower() == '.pdf'
        ),
        key=lambda path: path.name,
    )
    if not pdf_paths:
        raise ValueError('pdf_directory must contain at least one PDF file')
    parser_instance = parser or PyMuPdfPageParser()
    baseline_version, candidate_version = default_strategy_versions()
    documents_: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    duplicate_skipped_count = 0
    for pdf_path in pdf_paths:
        file_sha256: str | None = None
        try:
            pdf_bytes = _read_pdf_bytes(pdf_path)
            file_sha256 = sha256_bytes(pdf_bytes)
            if file_sha256 in seen_hashes:
                duplicate_skipped_count += 1
                continue
            seen_hashes.add(file_sha256)
            pages = parser_instance.parse(pdf_bytes, document_id=file_sha256)
            declared_page_count = parser_instance.declared_page_count(pdf_bytes)
            document_report = compare_document_pages(
                document_id=file_sha256,
                declared_page_count=declared_page_count,
                pages=pages,
                min_characters=min_characters,
                max_characters=max_characters,
                overlap_characters=overlap_characters,
                parser_version=parser_version,
                baseline_version=baseline_version,
                candidate_version=candidate_version,
            )
        except Exception as error:  # noqa: BLE001 - keep failure output sanitized
            document_report = {
                'status': 'failed',
                'file_sha256': file_sha256,
                'error_type': type(error).__name__,
            }
        documents_.append(document_report)
    return build_comparison_report(
        documents_,
        min_characters=min_characters,
        max_characters=max_characters,
        overlap_characters=overlap_characters,
        parser_version=parser_version,
        baseline_version=baseline_version,
        candidate_version=candidate_version,
        duplicate_skipped_count=duplicate_skipped_count,
    )


@contextmanager
def _isolated_cli_output() -> Iterator[None]:
    """Discard parser diagnostics so CLI stdout contains only sanitized JSON."""

    try:
        import pymupdf
    except ImportError:
        pymupdf_module: Any = None
    else:
        pymupdf_module = pymupdf
    saved_streams: list[tuple[str, Any]] = []
    if pymupdf_module is not None:
        for attribute in ('_g_out_message', '_g_out_log'):
            if hasattr(pymupdf_module, attribute):
                saved_streams.append((attribute, getattr(pymupdf_module, attribute)))
    with open(os.devnull, 'w', encoding='utf-8') as sink:
        try:
            if pymupdf_module is not None:
                for setter_name in ('set_messages', 'set_log'):
                    setter = getattr(pymupdf_module, setter_name, None)
                    if callable(setter):
                        setter(stream=sink)
            with redirect_stdout(sink), redirect_stderr(sink):
                yield
        finally:
            if pymupdf_module is not None:
                for attribute, previous in saved_streams:
                    setattr(pymupdf_module, attribute, previous)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf_directory', type=Path)
    parser.add_argument('--min-characters', '--min', dest='min_characters', type=int, default=0)
    parser.add_argument('--max-characters', '--max', dest='max_characters', type=int, default=4_000)
    parser.add_argument(
        '--overlap-characters', '--overlap', dest='overlap_characters', type=int, default=400
    )
    args = parser.parse_args(argv)
    try:
        with _isolated_cli_output():
            report = compare_pdf_directory(
                args.pdf_directory,
                min_characters=args.min_characters,
                max_characters=args.max_characters,
                overlap_characters=args.overlap_characters,
                parser_version=DEFAULT_PARSER_VERSION,
            )
    except Exception as error:  # noqa: BLE001 - never print paths or error messages
        print(f'compare_chunk_profiles: {type(error).__name__}', file=sys.stderr)
        return 2
    sys.stdout.write(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + '\n')
    return 1 if report['totals']['failed_document_count'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
