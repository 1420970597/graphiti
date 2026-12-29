from __future__ import annotations

import hashlib
from array import array
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from business_core.storage import (
    StorageAccessDenied,
    StorageAccessPolicy,
    StorageCategory,
    StorageLayout,
    StorageLifecycle,
    StorageLifecycleError,
    StorageOperation,
    StoragePathError,
    StoragePolicyError,
    StorageProvenanceError,
    StorageRecord,
    StorageScope,
)

NOW = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
EXPIRY = NOW + timedelta(hours=1)
CONTENT = b'%PDF-1.7 synthetic business document'
CONTENT_SHA256 = hashlib.sha256(CONTENT).hexdigest()


def _scope(corpus_id: str = 'corpus-a', group_id: str = 'graph-a') -> StorageScope:
    return StorageScope.document(corpus_id, group_id)


def _record(category: StorageCategory, **overrides: object) -> StorageRecord:
    defaults: dict[str, object] = {
        'scope': _scope(),
        'category': category,
        'object_id': 'document-a',
        'file_name': 'document-a.pdf',
        'sha256': CONTENT_SHA256,
        'byte_count': len(CONTENT),
        'created_at': NOW,
        'source_document_ids': ('document-a',),
        'source_sha256': CONTENT_SHA256,
    }
    if category is StorageCategory.DOCUMENT_ORIGINAL:
        defaults.update(file_name='document-a.pdf')
    elif category is StorageCategory.PAGE_RESOURCE:
        defaults.update(file_name='page-0001.png')
    elif category is StorageCategory.PARSED_ARTIFACT:
        defaults.update(file_name='blocks.v1.json')
    elif category is StorageCategory.TEMPORARY:
        defaults.update(
            object_id='upload-a',
            file_name='upload.part',
            source_document_ids=(),
            source_sha256=None,
            expires_at=EXPIRY,
        )
    elif category is StorageCategory.EXPORT:
        defaults.update(
            object_id='export-a',
            file_name='dataset.jsonl',
            expires_at=EXPIRY,
        )
    defaults.update(overrides)
    return StorageRecord(**defaults)  # type: ignore[arg-type]


def test_layout_covers_all_categories_with_safe_scoped_keys(tmp_path: Path) -> None:
    layout = StorageLayout(tmp_path / 'storage')
    policy = StorageAccessPolicy()

    assert {category.value for category in StorageCategory} == {
        'documents',
        'pages',
        'parsed',
        'temporary',
        'exports',
    }
    for category in StorageCategory:
        record = _record(category)
        policy.validate_record(record)
        key = layout.key_for(record)
        parts = key.split('/')
        assert len(parts) == 4
        assert parts[0] == category.value
        assert parts[1] == record.scope.key
        assert len(parts[1]) == 64
        assert layout.verify_key(record, key) == key
        path = layout.path_for(record)
        assert path == layout.root.joinpath(*parts)
        assert path == layout.resolve_key(key)
        assert layout.root in path.parents


def test_scope_isolation_and_export_scope_normalization(tmp_path: Path) -> None:
    layout = StorageLayout(tmp_path / 'storage')
    policy = StorageAccessPolicy()
    record_a = _record(StorageCategory.DOCUMENT_ORIGINAL)
    record_b = replace(
        record_a,
        scope=_scope(corpus_id='corpus-b'),
    )
    record_c = replace(
        record_a,
        scope=_scope(group_id='graph-b'),
    )

    assert record_a.scope.key != record_b.scope.key
    assert record_a.scope.key != record_c.scope.key
    assert layout.key_for(record_a) != layout.key_for(record_b)
    assert layout.path_for(record_a) != layout.path_for(record_b)

    export_scope = StorageScope.export(
        corpus_ids=['corpus-b', 'corpus-a', 'corpus-a'],
        graph_scopes=['graph-b', 'graph-a'],
    )
    reordered_export_scope = StorageScope.export(
        corpus_ids=('corpus-a', 'corpus-b'),
        graph_scopes=('graph-a', 'graph-b'),
    )
    other_export_scope = StorageScope.export(
        corpus_ids=('corpus-a',),
        graph_scopes=('graph-a',),
    )
    assert export_scope == reordered_export_scope
    assert export_scope.key == reordered_export_scope.key
    assert export_scope.key != other_export_scope.key

    policy.authorize(
        record_a,
        scope=record_a.scope,
        operation=StorageOperation.READ,
        now=NOW,
    )
    with pytest.raises(StorageAccessDenied, match='cross-scope'):
        policy.authorize(
            record_a,
            scope=record_b.scope,
            operation=StorageOperation.READ,
            now=NOW,
        )
    with pytest.raises(StorageAccessDenied, match='cross-scope'):
        policy.authorize_path(
            layout,
            record_a,
            scope=record_c.scope,
            operation=StorageOperation.READ,
            now=NOW,
        )


def test_encoded_identifiers_cannot_escape_storage_root(tmp_path: Path) -> None:
    layout = StorageLayout(tmp_path / 'storage')
    malicious_scope = StorageScope.document('../../secret', '../graph/../../root')
    record = _record(
        StorageCategory.DOCUMENT_ORIGINAL,
        scope=malicious_scope,
        object_id='../../etc/passwd',
        file_name='document.pdf',
        source_document_ids=('../../etc/passwd',),
    )

    key = layout.key_for(record)
    parts = key.split('/')
    assert len(parts) == 4
    assert all(part not in {'.', '..'} for part in parts)
    assert '..' not in parts
    assert '\\' not in key
    path = layout.path_for(record)
    assert path == layout.root.joinpath(*parts)
    assert layout.root in path.parents
    assert 'passwd' not in path.name
    assert '../' not in str(path.relative_to(layout.root))

    for dot_object in ('.', '..'):
        dot_record = replace(
            record,
            object_id=dot_object,
            source_document_ids=(dot_object,),
        )
        dot_key = layout.key_for(dot_record)
        dot_parts = dot_key.split('/')
        assert len(dot_parts) == 4
        assert dot_parts[2] not in {'.', '..'}
        assert layout.root in layout.path_for(dot_record).parents


@pytest.mark.parametrize(
    'file_name',
    [
        '',
        '.',
        '..',
        '.hidden.pdf',
        'trailing.',
        '../escape.pdf',
        'nested/file.pdf',
        'nested\\file.pdf',
        'file\x00.pdf',
        'with space.pdf',
        '文档.pdf',
        'a' * 201,
    ],
)
def test_layout_rejects_unsafe_file_names(tmp_path: Path, file_name: str) -> None:
    layout = StorageLayout(tmp_path / 'storage')

    with pytest.raises(StoragePathError):
        layout.relative_key(
            StorageCategory.DOCUMENT_ORIGINAL,
            _scope(),
            'document-a',
            file_name,
        )


@pytest.mark.parametrize(
    'object_id',
    ['', '   ', 'a\x00b', 'a\nb', '\ud800', 'x' * 201],
)
def test_layout_rejects_invalid_object_identifiers(tmp_path: Path, object_id: str) -> None:
    layout = StorageLayout(tmp_path / 'storage')

    with pytest.raises(StoragePathError):
        layout.relative_key(
            StorageCategory.DOCUMENT_ORIGINAL,
            _scope(),
            object_id,
            'document.pdf',
        )


def test_scope_rejects_blank_control_or_oversized_identifiers() -> None:
    for corpus_id in ('', '   ', 'bad\x00id', 'bad\nid', 'x' * 201, '\ud800'):
        with pytest.raises(StoragePathError):
            StorageScope.document(corpus_id, 'graph-a')

    with pytest.raises(StoragePathError):
        StorageScope(corpus_ids='corpus-a', graph_scopes=('graph-a',))  # type: ignore[arg-type]
    with pytest.raises(StoragePathError):
        StorageScope.export(corpus_ids=(), graph_scopes=('graph-a',))
    with pytest.raises(StoragePathError):
        StorageScope.export(corpus_ids=('corpus-a',), graph_scopes=())


def test_resolve_key_rejects_malformed_and_traversal_keys(tmp_path: Path) -> None:
    layout = StorageLayout(tmp_path / 'storage')
    valid_key = layout.key_for(_record(StorageCategory.DOCUMENT_ORIGINAL))
    category, scope_digest, object_token, file_name = valid_key.split('/')

    bad_keys = [
        f'../{valid_key}',
        f'/{valid_key}',
        valid_key.replace('/', '\\'),
        f'{valid_key}\x00',
        f'{category}/{scope_digest}/{object_token}',
        f'{category}/{scope_digest}/{object_token}/{file_name}/extra',
        f'unknown/{scope_digest}/{object_token}/{file_name}',
        f'{category}/not-a-digest/{object_token}/{file_name}',
        f'{category}/{scope_digest}/../{file_name}',
        f'{category}/{scope_digest}/e-../{file_name}',
        f'{category}/{scope_digest}/{object_token}/../escape.pdf',
        f'{category}/{scope_digest}/{object_token}/.hidden.pdf',
        str(tmp_path / 'absolute.pdf'),
    ]
    for bad_key in bad_keys:
        with pytest.raises(StoragePathError):
            layout.resolve_key(bad_key)


def test_resolve_key_rejects_symlink_components_inside_root(tmp_path: Path) -> None:
    layout = StorageLayout(tmp_path / 'storage')
    record = _record(StorageCategory.DOCUMENT_ORIGINAL)
    key = layout.key_for(record)
    parts = key.split('/')

    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'target.pdf').write_bytes(CONTENT)
    layout.root.mkdir(parents=True)
    (layout.root / parts[0]).symlink_to(outside, target_is_directory=True)
    with pytest.raises(StoragePathError, match='symbolic links'):
        layout.resolve_key(key)
    (layout.root / parts[0]).unlink()

    real_scope_dir = layout.root / parts[0] / ('a' * 64)
    real_scope_dir.mkdir(parents=True)
    other_scope_key = layout.relative_key(
        StorageCategory.DOCUMENT_ORIGINAL,
        _scope(corpus_id='corpus-b'),
        record.object_id,
        record.file_name,
    )
    other_scope_parts = other_scope_key.split('/')
    other_scope_dir = layout.root / other_scope_parts[0] / other_scope_parts[1]
    other_scope_dir.symlink_to(real_scope_dir, target_is_directory=True)
    with pytest.raises(StoragePathError, match='symbolic links'):
        layout.resolve_key(other_scope_key)


@pytest.mark.parametrize('category', list(StorageCategory))
def test_valid_records_pass_provenance_validation(category: StorageCategory) -> None:
    StorageAccessPolicy().validate_record(_record(category))


def test_export_provenance_accepts_scenario_snapshot_without_document_ids() -> None:
    export = _record(
        StorageCategory.EXPORT,
        source_document_ids=(),
        source_snapshot_versions=('scenario-snapshot:1',),
    )

    StorageAccessPolicy().validate_record(export)


def test_record_provenance_rejects_malformed_digests_sizes_and_timestamps() -> None:
    policy = StorageAccessPolicy()
    invalid_records = [
        _record(StorageCategory.DOCUMENT_ORIGINAL, sha256='A' * 64),
        _record(StorageCategory.DOCUMENT_ORIGINAL, sha256='a' * 63),
        _record(StorageCategory.DOCUMENT_ORIGINAL, source_sha256='not-a-digest'),
        _record(StorageCategory.DOCUMENT_ORIGINAL, byte_count=-1),
        _record(StorageCategory.DOCUMENT_ORIGINAL, byte_count=True),
        _record(StorageCategory.DOCUMENT_ORIGINAL, created_at=datetime(2026, 12, 29)),
        _record(
            StorageCategory.TEMPORARY,
            expires_at=NOW - timedelta(seconds=1),
        ),
        _record(
            StorageCategory.TEMPORARY,
            expires_at=datetime(2026, 12, 29, 13, 0),
        ),
        _record(
            StorageCategory.PAGE_RESOURCE,
            archived_at=NOW - timedelta(seconds=1),
            lifecycle=StorageLifecycle.ARCHIVED,
        ),
        _record(
            StorageCategory.PAGE_RESOURCE,
            revoked_at=NOW - timedelta(seconds=1),
            lifecycle=StorageLifecycle.DELETED,
        ),
        _record(StorageCategory.DOCUMENT_ORIGINAL, source_document_ids=()),
        _record(
            StorageCategory.DOCUMENT_ORIGINAL,
            source_document_ids=('other-document',),
        ),
        _record(
            StorageCategory.PAGE_RESOURCE,
            source_document_ids=('other-document',),
        ),
        _record(StorageCategory.PARSED_ARTIFACT, source_sha256=None),
        _record(StorageCategory.EXPORT, source_document_ids=()),
        _record(
            StorageCategory.EXPORT,
            source_document_ids=('document-a', 'document-a'),
        ),
        _record(StorageCategory.EXPORT, source_document_ids=('bad\nid',)),
        _record(StorageCategory.EXPORT, source_document_ids=['document-a']),
        _record(
            StorageCategory.EXPORT,
            source_snapshot_versions=('scenario-snapshot:1', 'scenario-snapshot:1'),
        ),
        _record(
            StorageCategory.EXPORT,
            source_snapshot_versions=['scenario-snapshot:1'],
        ),
    ]
    for record in invalid_records:
        with pytest.raises(StoragePolicyError):
            policy.validate_record(record)


def test_verify_content_checks_length_and_sha256() -> None:
    policy = StorageAccessPolicy()
    record = _record(StorageCategory.DOCUMENT_ORIGINAL)

    policy.verify_content(record, CONTENT)
    policy.verify_content(record, bytearray(CONTENT))
    with pytest.raises(StorageProvenanceError, match='length'):
        policy.verify_content(record, CONTENT + b'!')
    with pytest.raises(StorageProvenanceError, match='digest'):
        policy.verify_content(record, b'X' * len(CONTENT))
    with pytest.raises(StorageProvenanceError, match='bytes'):
        policy.verify_content(record, 'text')  # type: ignore[arg-type]


def test_verify_content_uses_byte_length_for_non_byte_memoryview() -> None:
    policy = StorageAccessPolicy()
    values = array('I', [1, 2, 3])
    raw = values.tobytes()
    digest = hashlib.sha256(raw).hexdigest()
    record = _record(
        StorageCategory.DOCUMENT_ORIGINAL,
        sha256=digest,
        byte_count=len(raw),
        source_sha256=digest,
    )
    view = memoryview(values)

    assert view.format != 'B'
    assert len(view) != view.nbytes
    assert len(view) != record.byte_count
    policy.verify_content(record, view)
    with pytest.raises(StorageProvenanceError, match='length'):
        policy.verify_content(replace(record, byte_count=len(view)), view)


def test_lifecycle_validation_rejects_invalid_states_and_metadata() -> None:
    policy = StorageAccessPolicy()
    invalid_records = [
        _record(
            StorageCategory.TEMPORARY,
            lifecycle=StorageLifecycle.ARCHIVED,
            archived_at=NOW,
        ),
        _record(
            StorageCategory.TEMPORARY,
            lifecycle=StorageLifecycle.REVOKED,
            revoked_at=NOW,
        ),
        _record(StorageCategory.TEMPORARY, expires_at=None),
        _record(StorageCategory.EXPORT, expires_at=None),
        _record(
            StorageCategory.DOCUMENT_ORIGINAL,
            lifecycle=StorageLifecycle.EXPIRED,
        ),
        _record(
            StorageCategory.DOCUMENT_ORIGINAL,
            lifecycle=StorageLifecycle.REVOKED,
            revoked_at=NOW,
        ),
        _record(
            StorageCategory.PAGE_RESOURCE,
            lifecycle=StorageLifecycle.ARCHIVED,
        ),
        _record(
            StorageCategory.PAGE_RESOURCE,
            lifecycle=StorageLifecycle.REVOKED,
        ),
        _record(
            StorageCategory.PARSED_ARTIFACT,
            lifecycle=StorageLifecycle.ACTIVE,
            archived_at=NOW,
        ),
        _record(
            StorageCategory.EXPORT,
            lifecycle=StorageLifecycle.REVOKED,
        ),
        _record(
            StorageCategory.EXPORT,
            lifecycle=StorageLifecycle.EXPIRED,
            revoked_at=NOW,
        ),
    ]
    for record in invalid_records:
        with pytest.raises(StorageLifecycleError):
            policy.validate_record(record)


def test_access_policy_enforces_lifecycle_read_write_and_delete_rules() -> None:
    policy = StorageAccessPolicy()
    scope = _scope()
    pending = _record(StorageCategory.DOCUMENT_ORIGINAL, lifecycle=StorageLifecycle.PENDING)
    active = _record(StorageCategory.DOCUMENT_ORIGINAL, lifecycle=StorageLifecycle.ACTIVE)
    archived = _record(
        StorageCategory.DOCUMENT_ORIGINAL,
        lifecycle=StorageLifecycle.ARCHIVED,
        archived_at=NOW,
    )
    deleted = _record(StorageCategory.DOCUMENT_ORIGINAL, lifecycle=StorageLifecycle.DELETED)

    policy.authorize(pending, scope=scope, operation=StorageOperation.WRITE, now=NOW)
    policy.authorize(pending, scope=scope, operation=StorageOperation.DELETE, now=NOW)
    with pytest.raises(StorageLifecycleError, match='pending'):
        policy.authorize(pending, scope=scope, operation=StorageOperation.READ, now=NOW)

    policy.authorize(active, scope=scope, operation=StorageOperation.READ, now=NOW)
    policy.authorize(active, scope=scope, operation=StorageOperation.DELETE, now=NOW)
    with pytest.raises(StorageLifecycleError, match='pending'):
        policy.authorize(active, scope=scope, operation=StorageOperation.WRITE, now=NOW)

    for terminal in (archived, deleted):
        with pytest.raises(StorageLifecycleError):
            policy.authorize(terminal, scope=scope, operation=StorageOperation.READ, now=NOW)
        with pytest.raises(StorageLifecycleError):
            policy.authorize(terminal, scope=scope, operation=StorageOperation.WRITE, now=NOW)
    policy.authorize(archived, scope=scope, operation=StorageOperation.DELETE, now=NOW)
    with pytest.raises(StorageLifecycleError, match='deleted'):
        policy.authorize(deleted, scope=scope, operation=StorageOperation.DELETE, now=NOW)


def test_temporary_and_export_access_expires_at_boundary() -> None:
    policy = StorageAccessPolicy()
    temporary = _record(StorageCategory.TEMPORARY, expires_at=EXPIRY)
    export = _record(StorageCategory.EXPORT, expires_at=EXPIRY)
    scope = _scope()

    policy.authorize(temporary, scope=scope, operation=StorageOperation.READ, now=NOW)
    policy.authorize(export, scope=scope, operation=StorageOperation.READ, now=NOW)
    with pytest.raises(StorageLifecycleError, match='expired'):
        policy.authorize(temporary, scope=scope, operation=StorageOperation.READ, now=EXPIRY)
    with pytest.raises(StorageLifecycleError, match='expired'):
        policy.authorize(export, scope=scope, operation=StorageOperation.READ, now=EXPIRY)

    pending_temporary = _record(
        StorageCategory.TEMPORARY,
        lifecycle=StorageLifecycle.PENDING,
        expires_at=EXPIRY,
    )
    policy.authorize(pending_temporary, scope=scope, operation=StorageOperation.WRITE, now=NOW)
    with pytest.raises(StorageLifecycleError, match='expired'):
        policy.authorize(
            pending_temporary, scope=scope, operation=StorageOperation.WRITE, now=EXPIRY
        )

    for lifecycle, extra in (
        (StorageLifecycle.ARCHIVED, {'archived_at': NOW}),
        (StorageLifecycle.REVOKED, {'revoked_at': NOW}),
        (StorageLifecycle.EXPIRED, {}),
    ):
        terminal_export = _record(
            StorageCategory.EXPORT,
            lifecycle=lifecycle,
            expires_at=EXPIRY,
            **extra,
        )
        with pytest.raises(StorageLifecycleError):
            policy.authorize(
                terminal_export,
                scope=scope,
                operation=StorageOperation.READ,
                now=NOW,
            )


def test_stored_key_binding_is_verified_for_the_record_scope(
    tmp_path: Path,
) -> None:
    layout = StorageLayout(tmp_path / 'storage')
    policy = StorageAccessPolicy()
    record = _record(StorageCategory.DOCUMENT_ORIGINAL)
    other_scope_record = replace(record, scope=_scope(corpus_id='corpus-b'))

    path = policy.authorize_path(
        layout,
        record,
        scope=record.scope,
        operation=StorageOperation.READ,
        now=NOW,
    )
    assert path == layout.path_for(record)

    with pytest.raises(StorageProvenanceError, match='does not match'):
        layout.verify_key(record, layout.key_for(other_scope_record))
    tampered_key = layout.key_for(record).replace('documents/', 'exports/', 1)
    with pytest.raises(StorageProvenanceError, match='does not match'):
        layout.verify_key(record, tampered_key)
