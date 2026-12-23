"""Cross-process synthetic acceptance for business TODO 9.1 (golden path) and 9.4 (negatives).

The test runs the real business stack as separate processes:

* the business API (uvicorn ``graph_service.business_app:app``),
* the business worker (``python -m graph_service.business.worker``),
* sharing one disposable SQLite business database, document storage directory,
  and Graphiti ingestion state file,
* against a real disposable Neo4j, and
* a local deterministic OpenAI-compatible HTTP fixture at the external
  OCR / structured-LLM / embedding / teacher-scoring boundary.

All catalog content is fictional. No request leaves the test host: the only
model endpoint is the loopback fixture, and telemetry is disabled.

Run it through the isolated Compose runner so Neo4j and the container are
disposable and nothing is published to the host:

    scripts/run_business_cross_process_acceptance.sh

A direct run needs a disposable Neo4j (``NEO4J_URI``/``NEO4J_USER``/
``NEO4J_PASSWORD``) and the development container.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from acceptance_support import (
    BusinessProcessStack,
    FixtureCatalog,
    FixtureModelServer,
    raster_catalog_pdf,
)
from business_core.datasets import read_alpaca_jsonl

API = '/api/v1'
EMBEDDING_DIM = 32
BOOTSTRAP_USERNAME = 'acceptance-bootstrap-admin'
BOOTSTRAP_PASSWORD = 'acceptance-bootstrap-password-1'
USER_PASSWORD = 'acceptance-user-password-1'

pytestmark = pytest.mark.integration


def _acceptance_root() -> Path:
    configured = os.environ.get('BUSINESS_ACCEPTANCE_ROOT')
    if configured:
        root = Path(configured)
    elif Path('/data').is_dir() and os.access('/data', os.W_OK):
        root = Path('/data/acceptance')
    else:
        root = Path('/tmp/opencode/graphiti-acceptance')
    root.mkdir(parents=True, exist_ok=True)
    return root


def _code_version() -> str:
    configured = os.environ.get('BUSINESS_CODE_VERSION')
    if configured and configured not in {'development', 'unknown'}:
        return configured
    try:
        return subprocess.check_output(  # noqa: S603 - fixed local git command
            ['git', 'rev-parse', 'HEAD'],
            cwd=str(Path(__file__).resolve().parents[2]),
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'acceptance-code-version'


def _neo4j_environment() -> dict[str, str]:
    return {
        'NEO4J_URI': os.environ.get('NEO4J_URI', 'bolt://localhost:7687'),
        'NEO4J_USER': os.environ.get('NEO4J_USER', 'neo4j'),
        'NEO4J_PASSWORD': os.environ.get('NEO4J_PASSWORD', 'testpass'),
    }


async def _wait_job(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    job_id: str,
    *,
    timeout: float = 240.0,
) -> dict[str, Any]:
    deadline = asyncio.get_running_loop().time() + timeout
    last: dict[str, Any] = {}
    while asyncio.get_running_loop().time() < deadline:
        response = await client.get(f'{API}/jobs/{job_id}', headers=headers)
        assert response.status_code == 200, response.text
        last = response.json()
        if last['status'] in {'succeeded', 'failed', 'cancelled'}:
            return last
        await asyncio.sleep(0.25)
    raise AssertionError(f'job {job_id} did not finish within {timeout}s: {last}')


async def _login(client: httpx.AsyncClient, username: str, password: str) -> dict[str, str]:
    response = await client.post(
        f'{API}/auth/login', json={'username': username, 'password': password}
    )
    assert response.status_code == 200, response.text
    token = response.json()['access_token']
    return {'Authorization': f'Bearer {token}'}


def _delete_graph_scope(group_id: str) -> None:
    """Best-effort deletion of only this run's graph scope after the stack stops."""

    try:
        from neo4j import GraphDatabase
    except ImportError:  # pragma: no cover - server environment always has it
        return
    environment = _neo4j_environment()
    try:
        with (
            GraphDatabase.driver(
                environment['NEO4J_URI'],
                auth=(environment['NEO4J_USER'], environment['NEO4J_PASSWORD']),
            ) as driver,
            driver.session() as session,
        ):
            session.run(
                'MATCH (n) WHERE n.group_id = $group_id DETACH DELETE n',
                group_id=group_id,
            )
    except Exception:
        # Best effort: the isolated runner disposes the whole Neo4j volume.
        return


async def _start_stack(run_dir: Path, fixture: FixtureModelServer) -> BusinessProcessStack:
    stack = BusinessProcessStack(
        run_dir=run_dir,
        fixture_base_url=fixture.base_url,
        embedding_dim=EMBEDDING_DIM,
        code_version=_code_version(),
        bootstrap_username=BOOTSTRAP_USERNAME,
        bootstrap_password=BOOTSTRAP_PASSWORD,
        extra_env=_neo4j_environment(),
    )
    stack.start()
    try:
        await asyncio.to_thread(stack.wait_ready)
    except Exception:
        stack.stop()
        raise
    return stack


@pytest.mark.asyncio
async def test_business_cross_process_acceptance() -> None:
    run_id = uuid.uuid4().hex[:10]
    run_dir = _acceptance_root() / f'run-{run_id}'
    run_dir.mkdir(parents=True)
    corpus_id = f'catalog-corpus-{run_id}'
    group_id = f'catalog-graph-{run_id}'
    other_corpus_id = f'other-corpus-{run_id}'
    other_group_id = f'other-graph-{run_id}'

    fixture = FixtureModelServer(FixtureCatalog(embedding_dim=EMBEDDING_DIM)).start()
    stack: BusinessProcessStack | None = None
    succeeded = False
    try:
        stack = await _start_stack(run_dir, fixture)
        async with httpx.AsyncClient(
            base_url=stack.api_base_url, timeout=httpx.Timeout(120.0, connect=10.0)
        ) as client:
            # ---- anonymous requests are rejected --------------------------------
            for path in ('/documents', '/samples', '/scenarios/templates', '/jobs'):
                anonymous = await client.get(f'{API}{path}')
                assert anonymous.status_code == 401, (path, anonymous.status_code, anonymous.text)

            # ---- real scoped accounts through the real admin route -------------
            bootstrap_headers = await _login(client, BOOTSTRAP_USERNAME, BOOTSTRAP_PASSWORD)
            accounts = {
                'catalog_admin': ('data_admin', [corpus_id], [group_id]),
                'prep': ('data_preparer', [corpus_id], [group_id]),
                'reviewer': ('reviewer', [corpus_id], [group_id]),
                'outsider': ('read_only', [other_corpus_id], [other_group_id]),
            }
            for username, (role, corpus_ids, graph_scopes) in accounts.items():
                created = await client.post(
                    f'{API}/users',
                    headers=bootstrap_headers,
                    json={
                        'username': username,
                        'password': USER_PASSWORD,
                        'roles': [role],
                        'corpus_ids': corpus_ids,
                        'graph_scopes': graph_scopes,
                    },
                )
                assert created.status_code == 201, created.text
            headers = {
                username: await _login(client, username, USER_PASSWORD) for username in accounts
            }

            # ---- out-of-scope list omission and direct denial -------------------
            outsider_documents = await client.get(f'{API}/documents', headers=headers['outsider'])
            assert outsider_documents.status_code == 200
            assert outsider_documents.json() == []

            # ---- register a raster one-page PDF (multipart) --------------------
            pdf_bytes = raster_catalog_pdf()
            upload = await client.post(
                f'{API}/documents',
                headers=headers['prep'],
                data={
                    'corpus_id': corpus_id,
                    'group_id': group_id,
                    'title': 'Oakridge Community Library Catalog',
                    'author': 'Oakridge Community Library',
                    'source_url': 'https://catalog.example/oakridge',
                    'authorization_note': 'Fictional acceptance fixture; no real source.',
                    'usage_note': 'Synthetic acceptance testing only.',
                },
                files={'file': ('oakridge-catalog.pdf', pdf_bytes, 'application/pdf')},
            )
            assert upload.status_code == 201, upload.text
            document = upload.json()
            document_id = document['document_id']
            assert document['page_count'] == 1
            assert document['parse_status'] == 'parsed'
            assert document['integrity_report']['visual_pages'] == [1]

            outsider_direct = await client.get(
                f'{API}/documents/{document_id}', headers=headers['outsider']
            )
            assert outsider_direct.status_code == 403, outsider_direct.text

            # ---- enrich the raster page as a real queued job -------------------
            enrichment_job = await client.post(
                f'{API}/documents/{document_id}/page-enrichment-jobs',
                headers=headers['prep'],
                json={'page_numbers': [1]},
            )
            assert enrichment_job.status_code == 202, enrichment_job.text
            enrichment = await _wait_job(client, headers['prep'], enrichment_job.json()['job_id'])
            assert enrichment['status'] == 'succeeded', enrichment

            enriched = await client.get(f'{API}/documents/{document_id}', headers=headers['prep'])
            assert enriched.status_code == 200, enriched.text
            enriched_payload = enriched.json()
            page = enriched_payload['pages'][0]
            assert page['ocr_status'] == 'completed'
            assert page['image_status'] == 'completed'
            assert 'Harvest Notes Almanac' in page['text']
            assert 'Northwind Press' in page['text']

            # The visual model acknowledged the actual rendered raster: the stored
            # description embeds the SHA-256 of the PNG bytes it received, and the
            # same bytes are re-rendered from the registered PDF through the API.
            page_image = await client.get(
                f'{API}/documents/{document_id}/pages/1/image', headers=headers['prep']
            )
            assert page_image.status_code == 200
            assert page_image.headers['content-type'] == 'image/png'
            rendered_digest = hashlib.sha256(page_image.content).hexdigest()
            vision_records = fixture.state.records_for('vision')
            assert len(vision_records) == 1
            assert vision_records[0].image_sha256 == [rendered_digest]
            assert rendered_digest in page['image_description']

            # ---- graph ingestion as a real queued job --------------------------
            ingest_job = await client.post(
                f'{API}/documents/{document_id}/ingest', headers=headers['prep']
            )
            assert ingest_job.status_code == 202, ingest_job.text
            ingestion = await _wait_job(client, headers['prep'], ingest_job.json()['job_id'])
            assert ingestion['status'] == 'succeeded', ingestion

            ingested = await client.get(f'{API}/documents/{document_id}', headers=headers['prep'])
            assert ingested.json()['ingest_status'] == 'completed'
            chunks = ingested.json()['chunks']
            assert chunks, 'the enriched catalog page must produce at least one chunk'

            # ---- graph search with real PDF/chunk/page provenance --------------
            search = await client.get(
                f'{API}/graph/search',
                headers=headers['prep'],
                params={'graph_scope': group_id, 'query': 'Northwind Press almanac'},
            )
            assert search.status_code == 200, search.text
            search_payload = search.json()
            assert search_payload['relations'], search_payload
            relation = next(
                item for item in search_payload['relations'] if 'Northwind Press' in item['fact']
            )
            assert relation['evidence'], relation
            evidence = relation['evidence'][0]
            assert evidence['document_id'] == document_id
            assert evidence['chunk_id'] == chunks[0]['chunk_id']
            assert evidence['page_start'] == 1
            assert evidence['page_end'] == 1
            assert evidence['file_sha256'] == document['file_sha256']
            assert evidence['chunk_sha256'] == chunks[0]['text_sha256']
            assert evidence['source_locators'], evidence

            outsider_graph = await client.get(
                f'{API}/graph/search',
                headers=headers['outsider'],
                params={'graph_scope': group_id, 'query': 'Northwind Press almanac'},
            )
            assert outsider_graph.status_code == 403, outsider_graph.text

            # ---- evidence review: wrong digest 409, then supported ------------
            review_path = f'{API}/graph/relations/{relation["uuid"]}/review'
            wrong_digest = await client.put(
                review_path,
                headers=headers['reviewer'],
                params={'graph_scope': group_id},
                json={
                    'status': 'supported',
                    'note': 'Catalog relation is supported by the page evidence.',
                    'expected_evidence_sha256': '0' * 64,
                },
            )
            assert wrong_digest.status_code == 409, wrong_digest.text
            reviewed = await client.put(
                review_path,
                headers=headers['reviewer'],
                params={'graph_scope': group_id},
                json={
                    'status': 'supported',
                    'note': 'Catalog relation is supported by the page evidence.',
                    'expected_evidence_sha256': relation['evidence_sha256'],
                },
            )
            assert reviewed.status_code == 200, reviewed.text
            assert reviewed.json()['status'] == 'supported'
            assert reviewed.json()['evidence_sha256'] == relation['evidence_sha256']

            # Every relation the generation may retrieve must carry a review.
            for graph_relation in search_payload['relations']:
                if graph_relation['uuid'] == relation['uuid']:
                    continue
                other_review = await client.put(
                    f'{API}/graph/relations/{graph_relation["uuid"]}/review',
                    headers=headers['reviewer'],
                    params={'graph_scope': group_id},
                    json={
                        'status': 'supported',
                        'note': 'Catalog relation is supported by the page evidence.',
                        'expected_evidence_sha256': graph_relation['evidence_sha256'],
                    },
                )
                assert other_review.status_code == 200, other_review.text

            # ---- scenario template: create, submit, independent review, publish --
            template_payload = {
                'name': 'Oakridge inventory briefing',
                'description': 'Fictional library inventory scenario for acceptance.',
                'initial_situation': {
                    'location': 'Oakridge Community Library',
                    'status': 'catalog review',
                },
                'forces': [{'unit_id': 'shelf-team', 'name': 'Shelf team', 'strength': 3}],
                'objectives': ['Confirm the almanac publisher record'],
                'constraints': ['Use only catalog evidence'],
                'parameters': {'shelf': 'Reference Room'},
                'source_reference': 'synthetic-acceptance',
            }
            template_created = await client.post(
                f'{API}/scenarios/templates',
                headers=headers['catalog_admin'],
                json=template_payload,
            )
            assert template_created.status_code == 201, template_created.text
            template = template_created.json()
            template_id = template['template_id']
            assert template['version'] == 1
            assert template['status'] == 'draft'

            submitted = await client.post(
                f'{API}/scenarios/templates/{template_id}/versions/1/submit',
                headers=headers['catalog_admin'],
            )
            assert submitted.status_code == 200, submitted.text
            assert submitted.json()['status'] == 'in_review'

            # Review separation is enforced when enabled: the submitter cannot approve.
            self_review = await client.post(
                f'{API}/scenarios/templates/{template_id}/versions/1/review',
                headers=headers['catalog_admin'],
                json={'approved': True, 'note': 'Self review must be rejected.'},
            )
            assert self_review.status_code == 403, self_review.text

            approved_template = await client.post(
                f'{API}/scenarios/templates/{template_id}/versions/1/review',
                headers=headers['reviewer'],
                json={'approved': True, 'note': 'Catalog scenario content reviewed.'},
            )
            assert approved_template.status_code == 200, approved_template.text
            assert approved_template.json()['status'] == 'approved'

            published = await client.post(
                f'{API}/scenarios/templates/{template_id}/versions/1/publish',
                headers=headers['catalog_admin'],
            )
            assert published.status_code == 200, published.text
            assert published.json()['status'] == 'published'

            # ---- instantiate snapshot v1, then changed v2 under the same scenario --
            instance_v1 = await client.post(
                f'{API}/scenarios/instances',
                headers=headers['prep'],
                json={
                    'template_id': template_id,
                    'template_version': 1,
                    'graph_scope': group_id,
                    'input_parameters': {'shelf': 'Reference Room'},
                    'overrides': {'initial_situation': {'status': 'v1 frozen'}},
                },
            )
            assert instance_v1.status_code == 201, instance_v1.text
            snapshot_v1 = instance_v1.json()
            scenario_id = snapshot_v1['scenario_id']
            assert snapshot_v1['snapshot_version'] == 1
            assert snapshot_v1['data']['initial_situation']['status'] == 'v1 frozen'

            instance_v2 = await client.post(
                f'{API}/scenarios/instances',
                headers=headers['prep'],
                json={
                    'template_id': template_id,
                    'template_version': 1,
                    'graph_scope': group_id,
                    'scenario_id': scenario_id,
                    'overrides': {'initial_situation': {'status': 'v2 changed'}},
                },
            )
            assert instance_v2.status_code == 201, instance_v2.text
            snapshot_v2 = instance_v2.json()
            assert snapshot_v2['scenario_id'] == scenario_id
            assert snapshot_v2['snapshot_version'] == 2
            assert snapshot_v2['data']['initial_situation']['status'] == 'v2 changed'

            # The old snapshot is immutable: v2 creation must not rewrite v1.
            old_snapshot = await client.get(
                f'{API}/scenarios/instances/{scenario_id}/snapshots/1',
                headers=headers['prep'],
            )
            assert old_snapshot.status_code == 200, old_snapshot.text
            assert old_snapshot.json()['data']['initial_situation']['status'] == 'v1 frozen'
            assert old_snapshot.json()['snapshot_version'] == 1

            # ---- task pins snapshot v1 ----------------------------------------
            task_created = await client.post(
                f'{API}/tasks',
                headers=headers['prep'],
                json={
                    'task_type': 'dataset_generation',
                    'scenario_id': scenario_id,
                    'scenario_snapshot_version': 1,
                    'graph_scope': group_id,
                },
            )
            assert task_created.status_code == 201, task_created.text
            created_task = task_created.json()
            task_id = created_task['task_id']
            assert created_task['scenario_snapshot_version'] == 1
            assert created_task['status'] == 'queued'

            # ---- generate one coverage goal from the pinned v1 snapshot --------
            generation_request = {
                'scenario_id': scenario_id,
                'scenario_snapshot_version': 1,
                'question_count': 1,
                'coverage_goals': ['Harvest Notes Almanac publisher Northwind Press'],
                'think_template': 'Step 1: inspect the catalog evidence. Step 2: answer.',
                'think_template_version': 'acceptance-think-v1',
                'answer_template': 'Conclusion:\nEvidence:\nSources:',
                'answer_template_version': 'acceptance-answer-v1',
                'instruction': 'Answer from the catalog evidence only.',
                'include_think': True,
            }
            generation_job = await client.post(
                f'{API}/tasks/{task_id}/generate',
                headers=headers['prep'],
                json=generation_request,
            )
            assert generation_job.status_code == 202, generation_job.text
            generation = await _wait_job(client, headers['prep'], generation_job.json()['job_id'])
            assert generation['status'] == 'succeeded', generation
            generation_result = generation['result']
            assert generation_result['coverage_exhaustive'] is False
            assert generation_result['coverage'][0]['goal'] == (
                'Harvest Notes Almanac publisher Northwind Press'
            )
            assert generation_result['coverage'][0]['matched'] is True
            assert generation_result['coverage'][0]['status'] == 'covered'
            assert generation_result['stop_reason'] == 'question_budget_exhausted'

            task_after = await client.get(f'{API}/tasks/{task_id}', headers=headers['prep'])
            assert task_after.status_code == 200, task_after.text
            assert task_after.json()['status'] == 'review'

            samples_response = await client.get(
                f'{API}/samples', headers=headers['prep'], params={'task_id': task_id}
            )
            assert samples_response.status_code == 200, samples_response.text
            samples = samples_response.json()
            assert len(samples) == 1, samples
            sample = samples[0]
            sample_id = sample['sample_id']
            assert sample['status'] == 'needs_review'
            assert sample['scenario_id'] == scenario_id
            assert sample['scenario_version'] == '1'
            assert sample['question']
            assert sample['think']
            assert sample['answer']
            stages = sample['provenance']['generation_stages']
            assert set(stages) == {'question', 'think', 'answer'}
            assert all(stage['prompt_version'] for stage in stages.values())
            assert sample['metadata']['stage_sources']
            assert sample['metadata']['graph_scope'] == group_id
            evidence_kinds = {reference['kind'] for reference in sample['evidence']}
            assert 'graph_edge' in evidence_kinds, sample['evidence']
            assert 'episode' in evidence_kinds, sample['evidence']
            graph_evidence = next(
                reference for reference in sample['evidence'] if reference['kind'] == 'graph_edge'
            )
            assert graph_evidence['episode_source_ids'], graph_evidence

            # ---- a generation request for the wrong pinned snapshot fails ------
            # The documented contract is 202 at enqueue and a terminal failure
            # from the worker, not necessarily an immediate 4xx.
            mismatch_task_response = await client.post(
                f'{API}/tasks',
                headers=headers['prep'],
                json={
                    'task_type': 'dataset_generation',
                    'scenario_id': scenario_id,
                    'scenario_snapshot_version': 1,
                    'graph_scope': group_id,
                },
            )
            assert mismatch_task_response.status_code == 201, mismatch_task_response.text
            mismatch_task_id = mismatch_task_response.json()['task_id']
            mismatch_job = await client.post(
                f'{API}/tasks/{mismatch_task_id}/generate',
                headers=headers['prep'],
                json={**generation_request, 'scenario_snapshot_version': 2},
            )
            assert mismatch_job.status_code == 202, mismatch_job.text
            mismatch_result = await _wait_job(
                client, headers['prep'], mismatch_job.json()['job_id']
            )
            assert mismatch_result['status'] == 'failed', mismatch_result
            mismatch_task = await client.get(
                f'{API}/tasks/{mismatch_task_id}', headers=headers['prep']
            )
            assert mismatch_task.json()['status'] == 'failed'
            mismatch_samples = await client.get(
                f'{API}/samples', headers=headers['prep'], params={'task_id': mismatch_task_id}
            )
            assert mismatch_samples.json() == []

            # ---- score two candidates against a real rubric --------------------
            rubric = {
                'version': 'acceptance-rubric-v1',
                'dimensions': {
                    'evidence_grounding': 'Answer stays within the catalog evidence.',
                    'clarity': 'Answer is concise and clear.',
                },
                'weights': {'evidence_grounding': 0.7, 'clarity': 0.3},
                'minimum_score': 0.4,
            }
            scored = await client.post(
                f'{API}/samples/{sample_id}/score',
                headers=headers['prep'],
                json={
                    'rubric': rubric,
                    'candidates': [
                        {
                            'completion_id': 'candidate-a',
                            'answer': 'Harvest Notes Almanac is published by Northwind Press.',
                            'think': 'The catalog page states the publisher.',
                        },
                        {
                            'completion_id': 'candidate-b',
                            'answer': 'The library holds an almanac and other periodicals.',
                            'think': 'A general statement about the collection.',
                        },
                    ],
                },
            )
            assert scored.status_code == 200, scored.text
            scored_sample = scored.json()
            assert len(scored_sample['completions']) == 2
            assert {item['completion_id'] for item in scored_sample['completions']} == {
                'candidate-a',
                'candidate-b',
            }
            assert all(item['reward']['rationale'] for item in scored_sample['completions'])
            assert all(
                set(item['reward']['dimensions']) == set(rubric['dimensions'])
                for item in scored_sample['completions']
            )
            assert scored_sample['rubric'] == rubric

            # ---- export is disallowed before explicit human approval -----------
            export_request = {'format': 'alpaca', 'task_id': task_id, 'include_think': True}
            blocked_export = await client.post(
                f'{API}/datasets/export', headers=headers['prep'], json=export_request
            )
            assert blocked_export.status_code == 422, blocked_export.text

            # ---- approving human review chooses scored candidates --------------
            approval = await client.patch(
                f'{API}/samples/{sample_id}/review',
                headers=headers['reviewer'],
                json={
                    'status': 'approved',
                    'chosen': 'Harvest Notes Almanac is published by Northwind Press.',
                    'rejected': 'The library holds an almanac and other periodicals.',
                    'reason': 'Candidate A is grounded in the catalog page evidence.',
                },
            )
            assert approval.status_code == 200, approval.text
            approved_sample = approval.json()
            assert approved_sample['status'] == 'approved'
            assert approved_sample['chosen'] == (
                'Harvest Notes Almanac is published by Northwind Press.'
            )
            assert approved_sample['rejected'] == (
                'The library holds an almanac and other periodicals.'
            )
            assert (
                approved_sample['metadata']['preference_source']
                == 'teacher_scored_candidates_human_selected'
            )
            assert approved_sample['metadata']['chosen_completion_id'] == 'candidate-a'
            assert approved_sample['metadata']['rejected_completion_id'] == 'candidate-b'

            # ---- export, download, manifest, digest, schema, pinned v1 ---------
            exported = await client.post(
                f'{API}/datasets/export', headers=headers['prep'], json=export_request
            )
            assert exported.status_code == 200, exported.text
            export_id = exported.headers['X-Dataset-Export-ID']
            schema_version = exported.headers['X-Dataset-Schema-Version']
            assert schema_version == 'alpaca.single-turn.v3'

            manifests = await client.get(f'{API}/datasets/exports', headers=headers['prep'])
            assert manifests.status_code == 200, manifests.text
            manifest = next(item for item in manifests.json() if item['export_id'] == export_id)
            assert manifest['format'] == 'alpaca'
            assert manifest['schema_version'] == schema_version
            assert manifest['sample_ids'] == [sample_id]
            assert manifest['scenario_snapshot_versions'] == [f'{scenario_id}:1']
            assert manifest['source_document_ids'] == [document_id]
            assert manifest['code_version'] == stack.code_version
            assert manifest['validation']['approved_only'] is True
            assert manifest['validation']['source_provenance_verified'] is True
            assert manifest['file_sha256'] == hashlib.sha256(exported.content).hexdigest()

            downloaded = await client.get(
                f'{API}/datasets/exports/{export_id}/download', headers=headers['prep']
            )
            assert downloaded.status_code == 200, downloaded.text
            assert downloaded.content == exported.content

            records = read_alpaca_jsonl(downloaded.content)
            assert len(records) == 1
            record = records[0]
            assert record['metadata']['sample_id'] == sample_id
            assert record['metadata']['scenario_id'] == scenario_id
            assert record['metadata']['scenario_version'] == '1'
            assert record['metadata']['status'] == 'approved'
            assert record['output']

            # Out-of-scope accounts neither list nor reach the prepared sample.
            outsider_samples = await client.get(f'{API}/samples', headers=headers['outsider'])
            assert outsider_samples.status_code == 200
            assert outsider_samples.json() == []
            outsider_sample = await client.get(
                f'{API}/samples/{sample_id}', headers=headers['outsider']
            )
            assert outsider_sample.status_code in {403, 404}, outsider_sample.text
            outsider_exports = await client.get(
                f'{API}/datasets/exports', headers=headers['outsider']
            )
            assert outsider_exports.status_code == 200
            assert outsider_exports.json() == []

            # ---- disabling the source blocks new exports and prior downloads ---
            disabled = await client.put(
                f'{API}/documents/{document_id}/export-policy',
                headers=headers['catalog_admin'],
                json={
                    'export_enabled': False,
                    'reason': 'Synthetic acceptance source retirement.',
                },
            )
            assert disabled.status_code == 200, disabled.text
            assert disabled.json()['export_enabled'] is False

            second_export = await client.post(
                f'{API}/datasets/export', headers=headers['prep'], json=export_request
            )
            assert second_export.status_code in {409, 422}, second_export.text
            prior_download = await client.get(
                f'{API}/datasets/exports/{export_id}/download', headers=headers['prep']
            )
            assert prior_download.status_code in {409, 410}, prior_download.text

            succeeded = True
    finally:
        if stack is not None:
            stack.stop()
            if not succeeded:
                print(stack.logs()[-20_000:])
        fixture.stop()
        _delete_graph_scope(group_id)
        if succeeded:
            shutil.rmtree(run_dir, ignore_errors=True)
        else:
            print(f'acceptance run artifacts kept at {run_dir}')
