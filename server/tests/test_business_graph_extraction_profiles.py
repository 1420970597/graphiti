import json
import sqlite3

import pytest
from business_core.documents import CorpusScope, DocumentManifest, PageContent, chunk_pages
from pydantic import ValidationError

from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.graph_extraction_profiles import (
    DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH,
    GraphExtractionProfile,
    profile_sha256,
    profile_to_graphiti_arguments,
)


def _profile(instructions: str = 'Extract source-supported facts.') -> GraphExtractionProfile:
    return GraphExtractionProfile.model_validate(
        {
            'schema_version': 1,
            'entities': [
                {
                    'name': 'Person',
                    'description': 'A named person.',
                    'properties': [
                        {'name': 'canonical_id', 'type': 'string', 'description': 'Stable identity'}
                    ],
                    'identity_properties': ['canonical_id'],
                },
                {'name': 'Organization', 'description': 'A named organization.'},
            ],
            'edges': [
                {
                    'name': 'AFFILIATED_WITH',
                    'description': 'A person is affiliated with an organization.',
                    'properties': [
                        {'name': 'role', 'type': 'string', 'description': 'Role in organization'}
                    ],
                }
            ],
            'edge_type_map': [
                {
                    'source_type': 'Person',
                    'target_type': 'Organization',
                    'edge_types': ['AFFILIATED_WITH'],
                }
            ],
            'custom_extraction_instructions': instructions,
        }
    )


def test_profile_validation_rejects_reserved_and_unsafe_fields() -> None:
    with pytest.raises(ValidationError, match='reserved'):
        GraphExtractionProfile.model_validate(
            {
                'entities': [{'name': 'Place', 'properties': [{'name': 'name', 'type': 'string'}]}],
                'custom_extraction_instructions': 'Extract places.',
            }
        )
    with pytest.raises(ValidationError, match='letters, numbers, and underscores'):
        GraphExtractionProfile.model_validate(
            {
                'entities': [{'name': 'Bad Type', 'properties': []}],
                'custom_extraction_instructions': 'Extract entities.',
            }
        )


def test_profile_validation_requires_string_identity_properties() -> None:
    with pytest.raises(ValidationError, match='declared string property'):
        GraphExtractionProfile.model_validate(
            {
                'entities': [
                    {
                        'name': 'Unit',
                        'properties': [{'name': 'unit_number', 'type': 'integer'}],
                        'identity_properties': ['unit_number'],
                    }
                ]
            }
        )


def test_profile_compiles_to_graphiti_ontology_arguments() -> None:
    profile = _profile()

    arguments = profile_to_graphiti_arguments(profile)

    assert set(arguments) == {
        'entity_types',
        'edge_types',
        'edge_type_map',
        'strict_edge_types',
        'custom_extraction_instructions',
        'identity_properties',
    }
    assert arguments['edge_type_map'] == {('Person', 'Organization'): ['AFFILIATED_WITH']}
    assert arguments['strict_edge_types'] is True
    assert arguments['identity_properties'] == {'Person': ['canonical_id']}
    entity_type = arguments['entity_types']['Person']
    assert entity_type.model_fields['canonical_id'].annotation == (str | None)
    assert entity_type.__doc__ == 'A named person.'
    edge_type = arguments['edge_types']['AFFILIATED_WITH']
    assert edge_type.model_fields['role'].annotation == (str | None)


def test_profile_without_edge_types_disables_strict_edge_filtering() -> None:
    profile = GraphExtractionProfile.model_validate(
        {
            'entities': [{'name': 'Unit', 'properties': []}],
            'custom_extraction_instructions': 'Extract units.',
        }
    )

    arguments = profile_to_graphiti_arguments(profile)

    assert arguments['edge_types'] is None
    assert arguments['strict_edge_types'] is False


def test_profile_hash_is_stable_and_sensitive_to_configuration() -> None:
    assert profile_sha256(_profile()) == profile_sha256(_profile())
    assert profile_sha256(_profile('Use a stricter extraction rule.')) != profile_sha256(_profile())
    assert len(DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH) == 64


def test_document_store_versions_profiles_and_pins_scope(tmp_path) -> None:
    store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))
    first = store.create_graph_extraction_profile('books', _profile())
    second_profile = _profile('Prefer explicit names and quoted facts.')
    second = store.create_graph_extraction_profile('books', second_profile)

    assert first['profile_version'] == 1
    assert second['profile_version'] == 2
    assert second['profile_hash'] == profile_sha256(second_profile)
    assert store.get_graph_extraction_profile_snapshot('books') == {
        'version': 2,
        'sha256': profile_sha256(second_profile),
        'profile': second_profile.model_dump(mode='json'),
    }

    store.claim_graph_extraction_profile(
        group_id='books', version=2, profile_hash=profile_sha256(second_profile)
    )
    store.claim_graph_extraction_profile(
        group_id='books', version=2, profile_hash=profile_sha256(second_profile)
    )
    current = store.get_graph_extraction_profile('books')
    assert current['pinned'] is True
    assert current['profile_version'] == 2
    assert [row['version'] for row in current['history']] == [2, 1]

    first_profile_hash = first['profile_hash']
    assert first_profile_hash is not None
    with pytest.raises(ValueError, match='pinned to a different extraction profile'):
        store.claim_graph_extraction_profile(
            group_id='books', version=1, profile_hash=first_profile_hash
        )
    with pytest.raises(ValueError, match='already pinned'):
        store.create_graph_extraction_profile('books', _profile('A later profile.'))
    with pytest.raises(sqlite3.IntegrityError, match='immutable'):
        store._connection.execute(
            'UPDATE business_graph_extraction_profiles SET payload = ? '
            'WHERE group_id = ? AND version = ?',
            (json.dumps({}), 'books', 2),
        )
    store.close()


def test_returning_to_an_older_profile_creates_a_new_active_version(tmp_path) -> None:
    store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))
    original = _profile()
    alternate = _profile('Use explicit source statements.')
    store.create_graph_extraction_profile('books', original)
    store.create_graph_extraction_profile('books', alternate)

    reverted = store.create_graph_extraction_profile('books', original)

    assert reverted['profile_version'] == 3
    assert reverted['profile_hash'] == profile_sha256(original)
    assert store.get_graph_extraction_profile_snapshot('books') == {
        'version': 3,
        'sha256': profile_sha256(original),
        'profile': original.model_dump(mode='json'),
    }
    store.close()


def test_profile_snapshot_cannot_pin_after_a_newer_profile_is_saved(tmp_path) -> None:
    store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))
    stale_snapshot = store.get_graph_extraction_profile_snapshot('books')
    store.create_graph_extraction_profile('books', _profile())

    with pytest.raises(ValueError, match='changed after this job was queued'):
        store.claim_graph_extraction_profile(
            group_id='books',
            version=stale_snapshot['version'],
            profile_hash=stale_snapshot['sha256'],
        )
    assert store.get_graph_extraction_profile('books')['pinned'] is False
    store.close()


def test_migrates_unique_profile_hash_schema_for_reverted_versions(tmp_path) -> None:
    database_path = tmp_path / 'business.db'
    original = _profile()
    alternate = _profile('Use explicit source statements.')
    connection = sqlite3.connect(database_path)
    connection.execute(
        'CREATE TABLE business_graph_extraction_profiles ('
        'group_id TEXT NOT NULL, version INTEGER NOT NULL, profile_hash TEXT NOT NULL, '
        'payload TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY(group_id, version), '
        'UNIQUE(group_id, profile_hash))'
    )
    for version, profile in [(1, original), (2, alternate)]:
        connection.execute(
            'INSERT INTO business_graph_extraction_profiles VALUES (?, ?, ?, ?, ?)',
            (
                'books',
                version,
                profile_sha256(profile),
                json.dumps(profile.model_dump(mode='json')),
                f'2026-01-0{version}T00:00:00+00:00',
            ),
        )
    connection.commit()
    connection.close()

    store = DocumentStore(str(database_path), str(tmp_path / 'documents'))
    reverted = store.create_graph_extraction_profile('books', original)

    assert reverted['profile_version'] == 3
    store.close()


def test_default_extraction_snapshot_is_pinned_and_immutable(tmp_path) -> None:
    store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))

    snapshot = store.get_graph_extraction_profile_snapshot('legacy')
    assert snapshot == {
        'version': None,
        'sha256': DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH,
        'profile': None,
    }
    store.claim_graph_extraction_profile(
        group_id='legacy', version=None, profile_hash=DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH
    )
    with pytest.raises(ValueError, match='changed after this job was queued'):
        store.claim_graph_extraction_profile(
            group_id='legacy', version=1, profile_hash=profile_sha256(_profile())
        )
    store.close()


def test_legacy_ingested_scope_can_continue_with_default_profile_only(tmp_path) -> None:
    store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))

    def save_ingested_document(document_id: str, group_id: str) -> None:
        scope = CorpusScope(corpus_id='books', group_id=group_id, display_name='Books')
        page = PageContent(document_id=document_id, page_number=1, text='Source excerpt.')
        manifest = DocumentManifest(
            document_id=document_id,
            file_name=f'{document_id}.txt',
            file_sha256=(document_id.encode().hex() + '0' * 64)[:64],
            source_format='txt',
            content_type='text/plain',
            parser_version='text-v1',
            page_count=1,
            status='parsed',
        )
        document = StoredDocument(
            **manifest.model_dump(),
            corpus_id=scope.corpus_id,
            group_id=scope.group_id,
            storage_key=f'{document_id}.txt',
            pages=[page],
            chunks=chunk_pages([page], scope=scope, parser_version='text-v1'),
            ingest_status='completed',
        )
        store.save(document)

    save_ingested_document('legacy-default', 'legacy-default-scope')
    store.claim_graph_extraction_profile(
        group_id='legacy-default-scope',
        version=None,
        profile_hash=DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH,
    )

    custom_profile = _profile()
    custom = store.create_graph_extraction_profile('new-scope', custom_profile)
    save_ingested_document('legacy-custom', 'new-scope')
    custom_profile_hash = custom['profile_hash']
    assert custom_profile_hash is not None
    with pytest.raises(ValueError, match='only the default extraction profile can continue'):
        store.claim_graph_extraction_profile(
            group_id='new-scope',
            version=custom['profile_version'],
            profile_hash=custom_profile_hash,
        )
    store.close()
