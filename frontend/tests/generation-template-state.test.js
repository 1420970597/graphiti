import assert from 'node:assert/strict'
import test from 'node:test'
import {
  emptyGenerationTemplateForm,
  generationTemplateFormFromVersion,
  generationTemplateKey,
  generationTemplateKindLabel,
  isPublishedGenerationTemplate,
  publishedGenerationTemplates,
  validateGenerationTemplateForm,
} from '../src/generation-template-state.js'

test('generation template form validation trims and bounds versioned template fields', () => {
  assert.deepEqual(validateGenerationTemplateForm({
    template_kind: 'think',
    name: '  Think steps  ',
    description: '  evidence first  ',
    content: '  inspect evidence\nmark limits  ',
    reviewer: '  reviewer-a  ',
  }), {
    valid: true,
    error: '',
    value: {
      template_kind: 'think',
      name: 'Think steps',
      description: 'evidence first',
      content: 'inspect evidence\nmark limits',
      reviewer: 'reviewer-a',
    },
  })
  assert.equal(
    validateGenerationTemplateForm({ ...emptyGenerationTemplateForm(), name: 'x', content: 'y' })
      .value.reviewer,
    null,
  )
  for (const [update, message] of [
    [{ template_kind: 'other' }, /模板类型/],
    [{ name: '   ' }, /名称不能为空/],
    [{ name: 'x'.repeat(201) }, /名称不能超过/],
    [{ content: '   ' }, /内容不能为空/],
    [{ content: 'x'.repeat(10001) }, /内容不能超过/],
    [{ reviewer: 'x'.repeat(201) }, /指定审核者不能超过/],
  ]) {
    const result = validateGenerationTemplateForm({
      template_kind: 'answer',
      name: 'Answer',
      content: 'body',
      ...update,
    })
    assert.equal(result.valid, false)
    assert.match(result.error, message)
  }
})

test('generation template form copies immutable version and published filtering stays explicit', () => {
  const template = {
    template_id: 'template-1',
    template_kind: 'answer',
    name: 'Official answer',
    description: 'Structured answer style',
    content: 'Answer body',
    reviewer: 'reviewer-a',
    version: 2,
    status: 'published',
    enabled: true,
  }
  assert.equal(generationTemplateKey(template), 'template-1:2')
  assert.equal(generationTemplateKindLabel('think'), 'Think 步骤模板')
  assert.equal(generationTemplateKindLabel('answer'), '公文答案模板')
  assert.equal(generationTemplateKindLabel('unknown'), '未知类型')
  assert.deepEqual(generationTemplateFormFromVersion(template), {
    template_kind: 'answer',
    name: 'Official answer',
    description: 'Structured answer style',
    content: 'Answer body',
    reviewer: 'reviewer-a',
  })
  assert.equal(isPublishedGenerationTemplate(template), true)
  assert.equal(isPublishedGenerationTemplate({ ...template, enabled: false }), false)
  assert.equal(isPublishedGenerationTemplate({ ...template, status: 'in_review' }), false)
  assert.deepEqual(publishedGenerationTemplates([
    template,
    { ...template, template_id: 'template-2', status: 'draft' },
    { ...template, template_id: 'template-3', enabled: false },
    null,
  ]).map(generationTemplateKey), ['template-1:2'])
})
