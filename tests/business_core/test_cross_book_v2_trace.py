import hashlib
import json
import re
from pathlib import Path

import pytest


def _split(text: str, separator: str | None = None) -> tuple[str, ...]:
    return tuple(text.split(separator))


V2_PATH = Path(__file__).parents[2] / 'spec' / 'graph_retrieval_cross_book_v2_trace.json'
OLD_PATH = Path(__file__).parents[2] / 'spec' / 'graph_retrieval_cross_book_trace.json'
SOURCES = ('fleet', 'guide')
PREDICATES = {'guide': 'PARTICIPATED_IN', 'fleet': 'SANK'}
SHA256 = re.compile(r'^[0-9a-f]{64}$')
UUID = re.compile(r'^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$')
FORBIDDEN_KEYS = set(
    _split(
        'fact query_text text title filename original_filename source_title relevant_edges '
        'gold_edges gold_locator_pages predicted_locator_pages accuracy precision recall mrr '
        'hit_rate password token secret credential reasoning thinking chain_of_thought '
        'thoughts'
    )
)
FORBIDDEN_FRAGMENTS = _split(
    '/root/|/tmp/|/workspace/|/verify-inputs|output/verification|.env|password|'
    'secret|token|bearer |chain-of-thought|chain_of_thought',
    '|',
)
ZERO_UUID = '00000000-0000-4000-8000-000000000000'
ALT_UUID = '00000000-0000-4000-8000-000000000001'


def _matches(pattern: re.Pattern, value: object) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _validate_boundaries(trace: dict) -> None:
    assert trace['evaluation_type'] == 'offline_structural_evidence_baseline_without_gold_labels'
    keys, strings, stack = set(), [], [trace]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            strings.append(item)
        elif isinstance(item, dict):
            keys.update(item)
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    assert keys.isdisjoint(FORBIDDEN_KEYS)
    assert all(key == 'gold_labels_generated' for key in keys if 'gold' in key)
    assert all(s.isascii() and '\n' not in s and len(s) <= 240 for s in strings)
    assert not any(f in s.lower() for s in strings for f in FORBIDDEN_FRAGMENTS)
    assert trace['semantic_scope'] == {
        'gold_labels_generated': False,
        'accuracy_computed': False,
        'semantic_support_claimed': False,
        'observational_only': True,
    }


def _validate_sources_and_baseline(
    trace: dict, old_trace: dict, old_file_sha256: str
) -> tuple[dict, set[str]]:
    sources, chunk_ids, episodes = trace['sources'], [], set()
    assert set(sources) == set(SOURCES)
    for source in sources.values():
        assert source['corpus_id'] == 'public-books-real-final-1221'
        assert source['group_id'] == 'cross-book-real-final-1221'
        assert _matches(UUID, source['document_id']) and _matches(SHA256, source['excerpt_sha256'])
        pages, count = source['pages'], source['page_count']
        assert isinstance(count, int) and count > 0 and len(pages) == count
        assert [p['page_number'] for p in pages] == list(range(1, count + 1))
        assert source['page_text_chars_total'] == sum(p['text_chars'] for p in pages)
        for page in pages:
            assert isinstance(page['text_chars'], int) and page['text_chars'] > 0
            assert all(isinstance(page[k], str) and page[k] for k in ('ocr_status', 'image_status'))
        chunks, covered = source['chunks'], set()
        for index, chunk in enumerate(chunks):
            chunk_id = f'{source["corpus_id"]}:{source["document_id"]}:{index}'
            assert (chunk['sequence'], chunk['chunk_id']) == (index, chunk_id)
            chunk_ids.append(chunk_id)
            start, end = chunk['page_start'], chunk['page_end']
            assert isinstance(start, int) and isinstance(end, int) and 1 <= start <= end <= count
            covered.update(range(start, end + 1))
            assert _matches(SHA256, chunk['text_sha256'])
            values = chunk['text_chars'], chunk['source_locator_count']
            assert all(isinstance(v, int) and v > 0 for v in values)
            assert chunk['parser_version'] == 'pymupdf-structure-v3'
            assert chunk['chunking_strategy_version'] == 'recursive-boundaries-v2'
            assert _matches(UUID, chunk['episode_uuid']) and chunk['episode_uuid'] not in episodes
            episodes.add(chunk['episode_uuid'])
        assert covered == set(range(1, count + 1))
    assert len({s['document_id'] for s in sources.values()}) == len(SOURCES)
    assert len({s['excerpt_sha256'] for s in sources.values()}) == len(SOURCES)
    assert len(set(chunk_ids)) == len(chunk_ids)

    v = trace['source_verification']
    assert v['report_kind'] == 'isolated_real_two_book_verification'
    assert v['task'] == 'cross-book-final-1221' and v['status'] == 'passed'
    assert v['checks_total'] == v['checks_passed'] == 20
    assert (v['business_code_failures'], v['failed_checks'], v['failures']) == (0, 0, 0)
    query_sha = hashlib.sha256(old_trace['query'].encode()).hexdigest()
    assert trace['query'] == {'sha256': query_sha}
    ref = trace['old_trace']
    assert ref['path'] == 'spec/graph_retrieval_cross_book_trace.json'
    assert (ref['file_sha256'], ref['query_sha256']) == (old_file_sha256, query_sha)
    assert ref['reference_only'] is True and ref['used_for_evaluation'] is False
    old_hashes = {e['evidence']['excerpt_sha256'] for e in old_trace['relevant_edges']}
    assert {s['excerpt_sha256'] for s in sources.values()} == old_hashes
    return sources, episodes


def _validate_retrieval_and_entity(trace: dict, sources: dict) -> None:
    retrieval = trace['retrieval']
    assert retrieval['query_count'] == 1 and retrieval['result_count'] == 10
    assert retrieval['candidate_limit'] == 40 and retrieval['candidate_limit_reached'] is False
    assert retrieval['manual_review_count'] == 0
    rankings = retrieval['rankings']
    assert set(rankings) == {'first', 'repeat'}
    first, repeat = (rankings[k]['ranked_edge_uuids'] for k in ('first', 'repeat'))
    assert len(first) == 10 and len(set(first)) == len(first)
    assert all(_matches(UUID, value) for value in first)
    for payload in rankings.values():
        assert payload['ranked_edge_uuids'] == first
        assert payload['evidence_total'] == payload['evidence_valid_count'] == 10
        assert payload['evidence_invalid_count'] == payload['evidence_review_present_count'] == 0
        assert payload['verified_source_count'] == 10 and payload['unverified_source_count'] == 0

    entity = trace['shared_entity']
    shared = entity['uuid']
    assert _matches(UUID, shared)
    counts = entity['mention_episode_counts']
    assert entity['mentioned_by_both_sources'] is True and set(counts) == set(SOURCES)
    assert all(isinstance(v, int) and v > 0 for v in counts.values())
    relations, relation_uuids, roles = entity['relations'], [], set()
    assert set(relations) == set(SOURCES)
    for key in SOURCES:
        relation = relations[key]
        assert _matches(UUID, relation['uuid'])
        relation_uuids.append(relation['uuid'])
        assert relation['predicate'] == PREDICATES[key]
        src, dst = relation['source_node_uuid'], relation['target_node_uuid']
        assert _matches(UUID, src) and _matches(UUID, dst)
        assert src != dst and shared in (src, dst)
        role = relation['shared_entity_role']
        assert role in ('source', 'target') and (src if role == 'source' else dst) == shared
        assert relation['other_node_uuid'] == (dst if role == 'source' else src)
        roles.add(role)
        assert relation['source_documents'] == [key]
        assert relation['uuid'] in first and relation['uuid'] in repeat
        rank = first.index(relation['uuid']) + 1
        assert relation['rank'] == rank and repeat[rank - 1] == relation['uuid']
        prov, source = relation['provenance'], sources[key]
        assert (prov['document_key'], prov['document_id']) == (key, source['document_id'])
        chunk = next((c for c in source['chunks'] if c['chunk_id'] == prov['chunk_id']), None)
        assert chunk is not None and prov['file_sha256'] == source['excerpt_sha256']
        assert prov['chunk_sha256'] == chunk['text_sha256']
        assert prov['episode_uuid'] == chunk['episode_uuid']
        pages = [chunk['page_start'], chunk['page_end']]
        assert [prov['page_start'], prov['page_end']] == pages == prov['episode_pages']
        assert prov['source_locator_count'] == chunk['source_locator_count']
        assert prov['evidence_count'] == 1 and prov['evidence_valid'] is True
        assert prov['evidence_review_present'] is False
    assert roles == {'source', 'target'} and len(set(relation_uuids)) == len(SOURCES)


def _validate_diff_and_replay(
    trace: dict, old_trace: dict, sources: dict, episodes: set[str]
) -> None:
    diff, old_edges = trace['slice_diff_vs_old_trace'], old_trace['relevant_edges']
    old_episodes = [e['evidence']['episode_uuid'] for e in old_edges]
    assert diff['old_annotated_episode_count'] == len(set(old_episodes))
    assert diff['old_episode_uuids'] == old_episodes
    by_excerpt = {s['excerpt_sha256']: key for key, s in sources.items()}
    old_pages = {}
    for e in old_edges:
        old_pages[by_excerpt[e['evidence']['excerpt_sha256']]] = e['evidence']['episode_pages']
    assert len(old_pages) == len(old_edges) and set(old_pages) == set(SOURCES)
    assert diff['old_episode_pages_by_source'] == old_pages
    assert diff['new_chunk_count'] == sum(len(s['chunks']) for s in sources.values())
    ranges = {
        k: [[c['page_start'], c['page_end']] for c in s['chunks']] for k, s in sources.items()
    }
    assert diff['new_chunk_page_ranges_by_source'] == ranges
    assert diff['old_shared_entity_uuid'] == old_trace['shared_entity']['uuid']
    assert diff['new_shared_entity_uuid'] == trace['shared_entity']['uuid']
    assert diff['old_shared_entity_uuid'] != diff['new_shared_entity_uuid']
    assert not (set(old_episodes) & episodes) and diff['old_episode_uuids_reused'] is False
    first = trace['retrieval']['rankings']['first']['ranked_edge_uuids']
    assert not (set(old_trace['ranked_edge_uuids']) & set(first))
    assert diff['old_ranked_uuids_overlap_new'] is False
    predicates = {key: trace['shared_entity']['relations'][key]['predicate'] for key in SOURCES}
    assert diff['new_shared_entity_predicates'] == predicates
    old_gold = {e['uuid'] for e in old_edges}
    assert old_gold.isdisjoint(r['uuid'] for r in trace['shared_entity']['relations'].values())

    replay = trace['graph_replay']
    before = replay['before']
    assert replay['replay_unchanged'] is True and before == replay['after']
    counts = before['counts']
    assert set(counts) == {'entities', 'episodes', 'mentions', 'relationships'}
    assert all(isinstance(v, int) and v > 0 for v in counts.values())
    assert counts['episodes'] == sum(len(s['chunks']) for s in sources.values()) == len(episodes)
    digests = before['uuid_set_sha256']
    assert set(digests) == {'entities', 'episodes', 'relationships'}
    assert all(_matches(SHA256, v) for v in digests.values())
    assert len(set(digests.values())) == len(digests)


def _validate_trace(trace: dict, old_trace: dict, old_file_sha256: str) -> None:
    _validate_boundaries(trace)
    sources, episodes = _validate_sources_and_baseline(trace, old_trace, old_file_sha256)
    _validate_retrieval_and_entity(trace, sources)
    _validate_diff_and_replay(trace, old_trace, sources, episodes)


def _valid_inputs() -> tuple[dict, dict, str]:
    old_bytes = OLD_PATH.read_bytes()
    trace = json.loads(V2_PATH.read_text(encoding='utf-8'))
    return trace, json.loads(old_bytes), hashlib.sha256(old_bytes).hexdigest()


def test_v2_trace_is_offline_consistent_and_preserves_old_baseline() -> None:
    trace, old_trace, old_file_sha256 = _valid_inputs()
    _validate_trace(trace, old_trace, old_file_sha256)
    assert V2_PATH.stat().st_size < 20_000


MUTATIONS = [
    lambda t: t['shared_entity'].update(uuid=ZERO_UUID),
    lambda t: t['shared_entity']['relations']['fleet'].update(target_node_uuid=ALT_UUID),
    lambda t: t['shared_entity']['relations']['guide']['provenance'].update(document_key='fleet'),
    lambda t: t['shared_entity']['relations']['guide']['provenance'].update(
        chunk_id=t['sources']['fleet']['chunks'][0]['chunk_id']
    ),
    lambda t: t['retrieval']['rankings']['repeat']['ranked_edge_uuids'].reverse(),
    lambda t: t['graph_replay']['after']['counts'].update(
        entities=t['graph_replay']['after']['counts']['entities'] + 1
    ),
]


@pytest.mark.parametrize(
    'mutate', MUTATIONS, ids=['uuid', 'endpoint', 'source', 'chunk', 'ranking', 'replay']
)
def test_validator_rejects_inconsistent_trace_mutation(mutate) -> None:
    trace, old_trace, old_file_sha256 = _valid_inputs()
    mutate(trace)
    with pytest.raises(AssertionError):
        _validate_trace(trace, old_trace, old_file_sha256)
