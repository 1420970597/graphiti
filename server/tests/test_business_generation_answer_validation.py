from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from business_core.documents import EvidenceRef

from graph_service.business.answer_validation import (
    ANSWER_VALIDATION_VERSION,
    answer_validation_errors,
    parse_template_contract,
    render_generation_template,
    validate_generated_answer,
    validate_generated_think,
    validate_scenario_binding,
)
from graph_service.business.generation import (
    DatasetSampleRepository,
    GenerationService,
    GenerationValidationError,
    _template_prompt,
)
from graph_service.business.generation_diagnostics import (
    GEN_JOB_TIMEOUT,
    GEN_MODEL_UNAVAILABLE,
    GEN_SOURCE_INVALIDATED,
    GEN_THINK_VALIDATION_FAILED,
    STAGE_ANSWER_GENERATION,
    STAGE_THINK_GENERATION,
    classify_generation_failure,
    make_generation_diagnostic,
)
from graph_service.business.generation_router import (
    _stage_source_validation_errors,
)
from graph_service.business.repository import BusinessRepository
from tests.test_business_generation_api import (
    EPISODE_ID,
    FakeDocumentStore,
    FakeGraphiti,
    create_snapshot_and_task,
    generation_request,
    save_relation_review_for_test,
)


@pytest.fixture
def generation_state(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'answer-validation.db'))
    samples = DatasetSampleRepository(repository)
    snapshot, task = create_snapshot_and_task(repository)
    yield repository, samples, snapshot, task
    repository.close()


def _service(
    repository: BusinessRepository,
    samples: DatasetSampleRepository,
    llm_call,
) -> GenerationService:
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    return GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(Any, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )


def _evidence() -> list[EvidenceRef]:
    return [
        EvidenceRef(
            kind='graph_edge',
            source_id='edge-1',
            document_id='book-1',
            source_title='Public book',
            page_start=8,
            page_end=8,
            excerpt='实体甲与实体乙存在关系。',
            episode_source_ids=(EPISODE_ID,),
        ),
        EvidenceRef(
            kind='scenario_field',
            source_id='scenario-field:example:/area',
            field_path='/area',
            excerpt='"training-area"',
        ),
    ]


def _scenario_binding_kwargs() -> dict[str, Any]:
    return {
        'scenario_id': 'scenario-1',
        'scenario_version': '2',
        'scenario_snapshot_id': 'scenario-1:2',
    }


def test_template_renderer_replaces_only_supported_placeholders():
    template = (
        '问题：{{question}}\n场景：{{scenario}}\n证据：{{evidence}}\n'
        'think：{{think}}\n保留 {unknown} 与 JSON {"key": 1}'
    )
    rendered = render_generation_template(
        template,
        question='实体关系是什么？',
        scenario='{"area":"x"}',
        evidence='[]',
        think=None,
    )
    assert '实体关系是什么？' in rendered
    assert '{"area":"x"}' in rendered
    assert 'think：\n' in rendered
    assert '{unknown}' in rendered
    assert '{"key": 1}' in rendered
    prompt = _template_prompt(
        '问题={{question}}\n证据={{evidence}}',
        '问题文本',
        '{"area":"x"}',
        '[]',
    )
    assert '模板版本内容：\n问题=问题文本\n证据=[]' in prompt


def test_template_contract_parses_directives_natural_structure_and_citations():
    contract = parse_template_contract(
        '[[required_sections: 结论|依据]]\n'
        '[[requires_citations: true]]\n'
        '请严格按模板输出，必须引用证据。\n'
        '结论：\n依据：'
    )
    assert contract.required_sections == ('结论', '依据')
    assert contract.citations_required is True
    assert '结论' in contract.required_sections

    json_contract = parse_template_contract('仅返回 JSON 对象，包含结论字段。')
    assert json_contract.requires_json is True

    legacy = parse_template_contract('按训练公文结构生成答案。')
    assert legacy.required_sections == ()
    assert legacy.citations_required is False
    assert legacy.requires_json is False


def test_citation_validation_resolves_source_keys_document_pages_and_scenario_fields():
    validation = validate_generated_answer(
        answer=(
            '结论：事实由图谱证据支持 [graph_edge:edge-1]，并见 book-1#page=8 与 field_path=/area。'
        ),
        template='[[required_sections: 结论]]\n必须引用证据。',
        template_version='answer-v1',
        question='事实是什么？',
        scenario_context=json.dumps({'area': 'training-area'}, ensure_ascii=False),
        evidence=_evidence(),
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )

    assert validation['status'] == 'passed', validation['issues']
    citations = validation['citations']
    assert citations['required'] is True
    assert citations['count'] == 3
    assert citations['valid'] is True
    assert 'graph_edge:edge-1' in citations['source_keys']
    assert 'scenario_field:scenario-field:example:/area' in citations['source_keys']
    items = citations['items']
    document_item = next(item for item in items if item['kind'] == 'document_page')
    assert document_item['document_id'] == 'book-1'
    assert document_item['page_start'] == 8
    field_item = next(item for item in items if item['kind'] == 'scenario_field')
    assert field_item['field_path'] == '/area'
    assert validation['evidence_support']['status'] == 'verified'
    assert validation['scenario_binding']['scenario_snapshot_id'] == 'scenario-1:2'


def test_citation_section_does_not_cover_uncited_body_claims():
    validation = validate_generated_answer(
        answer=('结论：实体甲与实体乙存在关系。\n依据：图谱关系证据。\n引用：[graph_edge:edge-1]'),
        template='结论：\n依据：\n引用：',
        template_version='answer-v1',
        question='事实是什么？',
        scenario_context='{}',
        evidence=_evidence(),
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )

    assert validation['status'] == 'needs_review'
    messages = [issue['message'] for issue in validation['issues']]
    assert any(
        'answer claim 1 has no supporting evidence citation' in message for message in messages
    )
    assert any(
        'answer claim 2 has no supporting evidence citation' in message for message in messages
    )
    assert validation['evidence_support']['unsupported_claim_count'] == 2


def test_explicit_bibliography_mapping_covers_each_body_claim():
    validation = validate_generated_answer(
        answer=(
            '结论：实体甲与实体乙存在关系 [1]。\n'
            '依据：场景字段给出补充信息 [2]。\n'
            '引用：\n'
            '[1] graph_edge:edge-1\n'
            '[2] field_path=/area'
        ),
        template='结论：\n依据：\n引用：',
        template_version='answer-v1',
        question='事实是什么？',
        scenario_context='{}',
        evidence=_evidence(),
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )

    assert validation['status'] == 'passed', validation['issues']
    assert validation['evidence_support']['status'] == 'verified'
    assert validation['evidence_support']['claim_count'] == 2
    assert validation['evidence_support']['unsupported_claim_count'] == 0
    assert validation['citations']['source_keys'] == [
        'graph_edge:edge-1',
        'scenario_field:scenario-field:example:/area',
    ]
    assert [item['kind'] for item in validation['citations']['items']] == [
        'bibliography',
        'bibliography',
    ]
    assert [item['marker'] for item in validation['citations']['items']] == ['[1]', '[2]']


def test_unresolved_bibliography_entry_does_not_cover_claim():
    validation = validate_generated_answer(
        answer='结论：实体甲与实体乙存在关系 [1]。\n引用：\n[1] graph_edge:missing-edge',
        template='结论：\n依据：\n引用：',
        template_version='answer-v1',
        question='事实是什么？',
        scenario_context='{}',
        evidence=_evidence(),
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )

    assert validation['status'] == 'needs_review'
    messages = [issue['message'] for issue in validation['issues']]
    assert any(
        'answer bibliography entry [1] does not resolve to supplied evidence' in message
        for message in messages
    )
    assert any(
        'answer claim 1 has no supporting evidence citation' in message for message in messages
    )


@pytest.mark.parametrize(
    ('marker', 'expected_error'),
    [
        ('[graph_edge:missing-edge]', 'undeclared evidence'),
        ('[book-9#page=2]', 'unknown document'),
        ('[book-9 p2]', 'unknown document'),
        ('[book-1#page=99]', 'outside supplied evidence'),
        ('field_path=/missing/path', 'unknown scenario field'),
    ],
)
def test_citation_validation_rejects_invalid_references(marker, expected_error):
    validation = validate_generated_answer(
        answer=f'结论：事实引用 {marker}。',
        template='[[required_sections: 结论]]\n必须引用证据。',
        template_version='answer-v1',
        question='事实是什么？',
        scenario_context=json.dumps({'area': 'training-area'}, ensure_ascii=False),
        evidence=_evidence(),
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )

    assert validation['status'] == 'needs_review'
    messages = [issue['message'] for issue in validation['issues']]
    assert any(expected_error in message for message in messages), messages
    assert validation['citations']['valid'] is False


def test_colon_ended_prose_is_not_exempt_from_citation_coverage():
    validation = validate_generated_answer(
        answer='结论：实体甲与实体乙存在关系 [graph_edge:edge-1]。\n敌方将在夜间转移：',
        template='[[required_sections: 结论]]\n必须引用证据。',
        template_version='answer-v1',
        question='事实是什么？',
        scenario_context='{}',
        evidence=_evidence(),
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )

    assert validation['status'] == 'needs_review'
    messages = [issue['message'] for issue in validation['issues']]
    assert any(
        'answer claim 2 has no supporting evidence citation' in message for message in messages
    )
    assert validation['evidence_support']['unsupported_claim_count'] == 1
    assert validation['citations']['valid'] is False


def test_unmatched_markdown_heading_is_still_an_uncited_claim():
    validation = validate_generated_answer(
        answer=('结论：实体甲与实体乙存在关系 [graph_edge:edge-1]。\n## 敌方将在夜间转移'),
        template='[[required_sections: 结论]]\n必须引用证据。',
        template_version='answer-v1',
        question='事实是什么？',
        scenario_context='{}',
        evidence=_evidence(),
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )

    assert validation['status'] == 'needs_review'
    messages = [issue['message'] for issue in validation['issues']]
    assert any(
        'answer claim 2 has no supporting evidence citation' in message for message in messages
    )
    assert validation['evidence_support']['unsupported_claim_count'] == 1
    assert validation['citations']['valid'] is False


def test_required_markdown_section_heading_remains_exempt():
    validation = validate_generated_answer(
        answer='## 结论\n\n实体甲与实体乙存在关系 [graph_edge:edge-1]。',
        template='## 结论\n必须引用证据。',
        template_version='answer-v1',
        question='事实是什么？',
        scenario_context='{}',
        evidence=_evidence(),
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )

    assert validation['status'] == 'passed', validation['issues']
    assert validation['evidence_support']['claim_count'] == 1
    assert validation['evidence_support']['unsupported_claim_count'] == 0


def test_single_citation_does_not_cover_multiple_sentences_on_same_line():
    validation = validate_generated_answer(
        answer='结论：实体甲与实体乙存在关系 [graph_edge:edge-1]。敌方将在夜间转移。',
        template='[[required_sections: 结论]]\n必须引用证据。',
        template_version='answer-v1',
        question='事实是什么？',
        scenario_context='{}',
        evidence=_evidence(),
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )

    assert validation['status'] == 'needs_review'
    messages = [issue['message'] for issue in validation['issues']]
    assert any(
        'answer claim 1 has no supporting evidence citation' in message for message in messages
    )
    assert validation['evidence_support']['claim_count'] == 2
    assert validation['evidence_support']['unsupported_claim_count'] == 1
    assert validation['citations']['valid'] is False


@pytest.mark.parametrize(
    'answer',
    [
        '结论：敌方已调动兵力。[graph_edge:edge-1]',
        '结论：Enemy troops have moved. [graph_edge:edge-1]',
        '结论：敌方已调动兵力。[graph_edge:edge-1]敌方正在集结。',
        '结论：Enemy troops have moved. [graph_edge:edge-1] More troops are gathering.',
    ],
)
def test_trailing_citation_after_punctuation_stays_fail_closed(answer):
    validation = validate_generated_answer(
        answer=answer,
        template='[[required_sections: 结论]]\n必须引用证据。',
        template_version='answer-v1',
        question='事实是什么？',
        scenario_context='{}',
        evidence=_evidence(),
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )

    assert validation['status'] == 'needs_review'
    messages = [issue['message'] for issue in validation['issues']]
    assert any(
        'answer claim 1 has no supporting evidence citation' in message for message in messages
    )
    assert validation['evidence_support']['unsupported_claim_count'] == 1
    assert validation['citations']['valid'] is False


def test_required_citations_check_each_claim_and_missing_template_sections():
    validation = validate_generated_answer(
        answer='结论：没有引用的事实。\n依据：另一条事实。',
        template='结论：\n依据：\n必须引用证据。',
        template_version='answer-v1',
        question='事实是什么？',
        scenario_context='{}',
        evidence=_evidence(),
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )

    codes = {issue['code'] for issue in validation['issues']}
    messages = [issue['message'] for issue in validation['issues']]
    assert 'evidence_support_invalid' in codes
    assert any('requires at least one evidence citation' in message for message in messages)
    assert any(
        'answer claim 1 has no supporting evidence citation' in message for message in messages
    )
    assert any(
        'answer claim 2 has no supporting evidence citation' in message for message in messages
    )
    assert validation['evidence_support']['unsupported_claim_count'] == 2


def test_template_adherence_checks_sections_json_and_placeholders():
    validation = validate_generated_answer(
        answer='只有结论且不是 JSON。',
        template=('[[required_sections: 结论|依据]]\n仅返回 JSON 对象，必须引用证据。'),
        template_version='answer-v1',
        question='问题？',
        scenario_context='{}',
        evidence=_evidence(),
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )
    codes = {issue['code'] for issue in validation['issues']}
    assert 'template_section_missing' in codes
    assert 'answer_format_invalid' in codes
    messages = [issue['message'] for issue in validation['issues']]
    assert any('missing required template section: 依据' in message for message in messages)

    think_validation = validate_generated_think(
        think='思考：{{question}}',
        template='必须引用证据。',
        template_version='think-v1',
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )
    assert think_validation['status'] == 'needs_review'
    assert any(
        issue['code'] == 'unresolved_template_placeholder' for issue in think_validation['issues']
    )


def test_scenario_binding_validation_rejects_version_and_context_mismatches():
    assert (
        validate_scenario_binding(
            scenario_id='scenario-1',
            scenario_version='2',
            scenario_snapshot_id='scenario-1:2',
            scenario_context=json.dumps({'area': 'x'}, ensure_ascii=False, sort_keys=True),
            snapshot_data={'area': 'x'},
            scenario_evidence_version='snapshot-fields.v2',
        )
        == []
    )
    errors = validate_scenario_binding(
        scenario_id='scenario-1',
        scenario_version='2',
        scenario_snapshot_id='scenario-1:3',
        scenario_context='{"area": "different"}',
        snapshot_data={'area': 'x'},
        scenario_evidence_version='snapshot-fields.v999',
    )
    assert any('snapshot id does not match scenario version' in error for error in errors)
    assert any('context does not match its snapshot' in error for error in errors)
    assert any('scenario evidence version is unknown or unsupported' in error for error in errors)


def _stored_sample(
    validation: dict[str, Any],
    *,
    answer: str,
    think: str | None = '分析。',
    metadata=None,
):
    return SimpleNamespace(
        sample_id='sample-1',
        question='问题？',
        think=think,
        answer=answer,
        scenario_id='scenario-1',
        scenario_version='2',
        scenario_context=json.dumps({'area': 'training-area'}, ensure_ascii=False),
        evidence=_evidence(),
        provenance=SimpleNamespace(scenario_snapshot_id='scenario-1:2'),
        metadata={
            'include_think': True,
            'answer_template_snapshot': '[[required_sections: 结论]]\n必须引用证据。',
            'answer_template_version': 'answer-v1',
            'think_template_snapshot': '按步骤整理。',
            'think_template_version': 'think-v1',
            'scenario_evidence_version': 'snapshot-fields.v2',
            'answer_validation_version': ANSWER_VALIDATION_VERSION,
            'answer_validation': validation,
            **(metadata or {}),
        },
    )


def _valid_stored_validation(*, answer: str, think: str = '分析。') -> dict[str, Any]:
    scenario_context = json.dumps({'area': 'training-area'}, ensure_ascii=False)
    think_validation = validate_generated_think(
        think=think,
        template='按步骤整理。',
        template_version='think-v1',
        evidence=_evidence(),
        scenario_context=scenario_context,
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )
    return validate_generated_answer(
        answer=answer,
        template='[[required_sections: 结论]]\n必须引用证据。',
        template_version='answer-v1',
        question='问题？',
        scenario_context=scenario_context,
        evidence=_evidence(),
        think_validation=think_validation,
        scenario_evidence_version='snapshot-fields.v2',
        **_scenario_binding_kwargs(),
    )


def test_stored_answer_validation_metadata_must_match_content_and_scenario_binding():
    valid_answer = '结论：事实引用 [graph_edge:edge-1]。'
    validation = _valid_stored_validation(answer=valid_answer)
    valid_sample = _stored_sample(validation, answer=valid_answer)
    assert answer_validation_errors(valid_sample) == []

    tampered_answer = _stored_sample(validation, answer='结论：事实引用 [graph_edge:missing]。')
    errors = answer_validation_errors(tampered_answer)
    assert any('undeclared evidence' in error for error in errors)
    assert any('status does not match' in error for error in errors)

    forged_status = _stored_sample(
        {**validation, 'status': 'needs_review', 'issues': []}, answer=valid_answer
    )
    assert 'sample answer validation status is not passed' in answer_validation_errors(
        forged_status
    )

    tampered_scenario = _stored_sample(
        {
            **validation,
            'scenario_binding': {
                **validation['scenario_binding'],
                'scenario_snapshot_id': 'scenario-1:3',
            },
        },
        answer=valid_answer,
    )
    assert any(
        'scenario binding does not match' in error
        for error in answer_validation_errors(tampered_scenario)
    )

    legacy_with_bad_citation = _stored_sample(validation, answer='结论：[graph_edge:nope]。')
    legacy_with_bad_citation.metadata = {
        'include_think': False,
        'answer_template_snapshot': '[[required_sections: 结论]]\n必须引用证据。',
        'answer_template_version': 'answer-v1',
    }
    assert any(
        'undeclared evidence' in error
        for error in answer_validation_errors(legacy_with_bad_citation)
    )


def test_answer_validation_errors_requires_and_recomputes_enabled_think():
    valid_answer = '结论：事实引用 [graph_edge:edge-1]。'
    validation = _valid_stored_validation(answer=valid_answer)
    assert answer_validation_errors(_stored_sample(validation, answer=valid_answer)) == []

    missing_think = _stored_sample(validation, answer=valid_answer, think=None)
    errors = answer_validation_errors(missing_think)
    assert any(
        'sample think field is required when include_think is enabled' in error for error in errors
    )
    assert any('think content must not be empty' in error for error in errors)
    assert any(
        'sample think field is required' in error
        for error in _stage_source_validation_errors(cast(Any, missing_think))
    )

    missing_think_validation = _stored_sample(
        {key: value for key, value in validation.items() if key != 'think'},
        answer=valid_answer,
    )
    assert any(
        'sample think validation metadata is required when include_think is enabled' in error
        for error in answer_validation_errors(missing_think_validation)
    )

    stale_think = _stored_sample(validation, answer=valid_answer, think='不同的分析内容。')
    assert any(
        'sample think validation does not match its current content' in error
        for error in answer_validation_errors(stale_think)
    )

    tampered_think_status = _stored_sample(
        {**validation, 'think': {**validation['think'], 'status': 'needs_review'}},
        answer=valid_answer,
    )
    assert any(
        'sample think validation status is not passed' in error
        for error in answer_validation_errors(tampered_think_status)
    )

    tampered_think_template = _stored_sample(
        validation,
        answer=valid_answer,
        metadata={'think_template_snapshot': '[[required_sections: 步骤]]'},
    )
    errors = answer_validation_errors(tampered_think_template)
    assert any('missing required template section: 步骤' in error for error in errors)
    assert any('think validation does not match its current content' in error for error in errors)


def test_v1_validation_metadata_requires_every_generated_answer_and_think_field():
    valid_answer = '结论：事实引用 [graph_edge:edge-1]。'
    validation = _valid_stored_validation(answer=valid_answer)
    assert answer_validation_errors(_stored_sample(validation, answer=valid_answer)) == []

    answer_fields = (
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
    required_messages = {
        'content_sha256': 'sample answer validation content digest is required',
        'template': 'sample answer validation template is required',
        'template_adherence': 'sample answer validation template adherence is required',
        'citations': 'sample answer validation citations is required',
        'evidence_support': 'sample answer validation evidence support is required',
        'scenario_binding': 'sample answer validation scenario binding is required',
    }
    for field in answer_fields:
        incomplete = _stored_sample(
            {key: value for key, value in validation.items() if key != field},
            answer=valid_answer,
        )
        errors = answer_validation_errors(incomplete)
        assert errors, field
        expected = required_messages.get(field)
        if expected is not None:
            assert expected in errors, (field, errors)

    think_required_messages = {
        'content_sha256': 'sample think validation content digest is required',
        'template': 'sample think validation template is required',
        'template_adherence': 'sample think validation template adherence is required',
        'citations': 'sample think validation citations is required',
        'evidence_support': 'sample think validation evidence support is required',
        'scenario_binding': 'sample think validation scenario binding is required',
    }
    for field in answer_fields:
        incomplete = _stored_sample(
            {
                **validation,
                'think': {key: value for key, value in validation['think'].items() if key != field},
            },
            answer=valid_answer,
        )
        errors = answer_validation_errors(incomplete)
        assert errors, field
        expected = think_required_messages.get(field)
        if expected is not None:
            assert expected in errors, (field, errors)


@pytest.mark.asyncio
async def test_generation_validates_answer_citations_and_preserves_stage_provenance(
    generation_state,
):
    repository, samples, snapshot, task = generation_state
    prompts: list[str] = []
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '依据图谱证据整理。',
            '结论：实体甲与实体乙存在关系 [graph_edge:edge-1]，'
            '见 book-1#page=8 与 field_path=/initial_situation/area。',
        ]
    )

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, llm_call)
    request = generation_request(snapshot).model_copy(
        update={
            'answer_template_version': 'answer-citations-v1',
            'answer_template': '[[required_sections: 结论]]\n必须引用证据。',
        }
    )
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    validation = sample.metadata['answer_validation']
    assert validation['version'] == ANSWER_VALIDATION_VERSION
    assert validation['status'] == 'passed', validation['issues']
    assert validation['attempts'] == 1
    assert validation['citations']['count'] == 3
    assert validation['scenario_binding']['scenario_snapshot_id'] == (
        f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
    )
    assert set(sample.provenance.generation_stages) == {'question', 'think', 'answer'}
    assert set(sample.metadata['stage_sources']) == {'question', 'think', 'answer'}
    assert _stage_source_validation_errors(sample) == []
    assert len(prompts) == 3


@pytest.mark.asyncio
async def test_generation_think_off_omits_think_and_preserves_two_stage_metadata(generation_state):
    repository, samples, snapshot, task = generation_state
    prompts: list[str] = []
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '仅依据证据生成的回答。'])

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, llm_call)
    request = generation_request(snapshot).model_copy(update={'include_think': False})
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    assert len(prompts) == 2
    assert all('思维过程字段：' not in prompt for prompt in prompts)
    assert sample.think is None
    assert 'think' not in sample.metadata['answer_validation']
    assert 'think' not in sample.metadata['stage_sources']
    assert set(sample.provenance.generation_stages) == {'question', 'answer'}
    assert 'think_template_version' not in sample.metadata
    assert 'think_template_snapshot' not in sample.metadata
    serialized = json.dumps(sample.model_dump(mode='json'), ensure_ascii=False)
    assert '按步骤整理证据依据。' not in serialized
    assert 'think-v1' not in serialized


@pytest.mark.asyncio
async def test_generation_retries_invalid_answer_once_then_accepts_valid_output(generation_state):
    repository, samples, snapshot, task = generation_state
    prompts: list[str] = []
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '依据图谱证据整理。',
            '结论：没有引用的事实。',
            '结论：实体甲与实体乙存在关系 [graph_edge:edge-1]。',
        ]
    )

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, llm_call)
    request = generation_request(snapshot).model_copy(
        update={
            'answer_template_version': 'answer-citations-v1',
            'answer_template': '[[required_sections: 结论]]\n必须引用证据。',
        }
    )
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    assert len(prompts) == 4
    assert '上次answer输出未通过校验' in prompts[-1]
    assert '没有引用的事实' not in prompts[-1]
    validation = sample.metadata['answer_validation']
    assert validation['status'] == 'passed'
    assert validation['attempts'] == 2
    assert 'graph_edge:edge-1' in validation['citations']['source_keys']


@pytest.mark.asyncio
async def test_generation_marks_persistent_invalid_answer_needs_review(generation_state):
    repository, samples, snapshot, task = generation_state
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '依据图谱证据整理。',
            '结论：没有引用的事实。',
            '结论：仍然没有引用的事实。',
        ]
    )

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = _service(repository, samples, llm_call)
    request = generation_request(snapshot).model_copy(
        update={
            'answer_template_version': 'answer-citations-v1',
            'answer_template': '[[required_sections: 结论]]\n必须引用证据。',
        }
    )
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    assert sample.status.value == 'needs_review'
    validation = sample.metadata['answer_validation']
    assert validation['status'] == 'needs_review'
    assert validation['attempts'] == 2
    assert validation['citations']['required'] is True
    assert any(issue['code'] == 'evidence_support_invalid' for issue in validation['issues'])
    assert set(sample.metadata['stage_sources']) == {'question', 'think', 'answer'}
    errors = _stage_source_validation_errors(sample)
    assert any('answer validation status is not passed' in error for error in errors)


@pytest.mark.asyncio
async def test_generation_think_validation_retries_then_accepts_valid_think(generation_state):
    repository, samples, snapshot, task = generation_state
    prompts: list[str] = []
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '缺少必需标题的分析。',
            '步骤：先核对证据再做结论。',
            '结论：实体甲与实体乙存在关系 [graph_edge:edge-1]。',
        ]
    )

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, llm_call)
    request = generation_request(snapshot).model_copy(
        update={
            'think_template_version': 'think-steps-v1',
            'think_template': '[[required_sections: 步骤]]\n逐步分析。',
            'answer_template_version': 'answer-citations-v1',
            'answer_template': '[[required_sections: 结论]]\n必须引用证据。',
        }
    )
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    assert len(prompts) == 4
    assert '上次think输出未通过校验' in prompts[2]
    validation = sample.metadata['answer_validation']
    assert validation['status'] == 'passed'
    assert validation['think']['status'] == 'passed'
    assert validation['think']['attempts'] == 2


@pytest.mark.asyncio
async def test_generation_invalid_think_fails_closed_after_bounded_retry(generation_state):
    repository, samples, snapshot, task = generation_state
    prompts: list[str] = []
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '缺少必需标题的分析。',
            '仍然缺少必需标题。',
        ]
    )

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, llm_call)
    request = generation_request(snapshot).model_copy(
        update={
            'think_template_version': 'think-steps-v1',
            'think_template': '[[required_sections: 步骤]]\n逐步分析。',
        }
    )
    with pytest.raises(GenerationValidationError, match='think-generation output failed'):
        await service.generate(str(task.task_id), request)
    assert len(prompts) == 3
    assert samples.list(task_id=str(task.task_id)) == []
    assert repository.get_task(task.task_id).status.value == 'failed'


@pytest.mark.asyncio
async def test_generation_renders_template_placeholders_without_changing_snapshot(
    generation_state,
):
    repository, samples, snapshot, task = generation_state
    prompts: list[str] = []
    template = '问题={{question}}\n证据={{evidence}}\n{{think}}'
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '仅依据证据生成的回答。'])

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, llm_call)
    request = generation_request(snapshot).model_copy(
        update={
            'include_think': False,
            'answer_template_version': 'answer-render-v1',
            'answer_template': template,
        }
    )
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    assert '问题=实体甲与实体乙有什么关系？' in prompts[-1]
    assert '{{question}}' not in prompts[-1]
    assert '{{think}}' not in prompts[-1]
    assert '思维过程字段：' not in prompts[-1]
    assert sample.metadata['answer_template_snapshot'] == template
    assert sample.metadata['answer_validation']['status'] == 'passed'


def test_generation_diagnostics_classify_validation_and_source_invalidation():
    validation_error = GenerationValidationError(
        'think-generation output failed validation',
        error_code=GEN_THINK_VALIDATION_FAILED,
    )
    diagnostic = classify_generation_failure(
        validation_error,
        stage='generating_answers',
        task_status='think_generation',
    )
    assert diagnostic.code == GEN_THINK_VALIDATION_FAILED
    assert diagnostic.stage == STAGE_THINK_GENERATION
    assert diagnostic.retryable is True

    source_error = ValueError('sample source evidence is no longer valid for generation scope')
    source_diagnostic = classify_generation_failure(
        source_error,
        stage='generating_answers',
        task_status='answer_generation',
    )
    assert source_diagnostic.code == GEN_SOURCE_INVALIDATED
    assert source_diagnostic.retryable is False
    assert 'no longer valid' not in source_diagnostic.public_message()

    timeout_diagnostic = classify_generation_failure(
        httpx.ReadTimeout('RAW_PROVIDER_MARKER'),
        stage='generating_answers',
        task_status='answer_generation',
    )
    assert timeout_diagnostic.code == GEN_MODEL_UNAVAILABLE
    assert timeout_diagnostic.retryable is True
    job_timeout = make_generation_diagnostic(GEN_JOB_TIMEOUT, stage=STAGE_ANSWER_GENERATION)
    assert job_timeout.retryable is True
