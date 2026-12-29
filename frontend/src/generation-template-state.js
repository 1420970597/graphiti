export const GENERATION_TEMPLATE_KINDS = ['think', 'answer']

export function generationTemplateKindLabel(kind) {
  return kind === 'think' ? 'Think 步骤模板' : kind === 'answer' ? '公文答案模板' : '未知类型'
}

export function generationTemplateKey(template) {
  if (!template?.template_id || template.version === undefined || template.version === null) return ''
  return `${template.template_id}:${template.version}`
}

export function isPublishedGenerationTemplate(template) {
  return template?.status === 'published' && template?.enabled === true
}

export function publishedGenerationTemplates(items) {
  return Array.isArray(items)
    ? items.filter((item) => item && isPublishedGenerationTemplate(item))
    : []
}

export function emptyGenerationTemplateForm() {
  return {
    template_kind: 'think',
    name: '',
    description: '',
    content: '',
    reviewer: '',
  }
}

export function generationTemplateFormFromVersion(template) {
  return {
    template_kind: GENERATION_TEMPLATE_KINDS.includes(template?.template_kind)
      ? template.template_kind
      : 'think',
    name: typeof template?.name === 'string' ? template.name : '',
    description: typeof template?.description === 'string' ? template.description : '',
    content: typeof template?.content === 'string' ? template.content : '',
    reviewer: typeof template?.reviewer === 'string' ? template.reviewer : '',
  }
}

export function validateGenerationTemplateForm(form = {}) {
  const templateKind = String(form.template_kind ?? '').trim()
  if (!GENERATION_TEMPLATE_KINDS.includes(templateKind)) {
    return { valid: false, value: null, error: '模板类型必须是 think 或 answer。' }
  }
  const name = String(form.name ?? '').trim()
  if (!name) return { valid: false, value: null, error: '模板名称不能为空。' }
  if (name.length > 200) return { valid: false, value: null, error: '模板名称不能超过 200 个字符。' }
  const description = String(form.description ?? '').trim()
  if (description.length > 2000) {
    return { valid: false, value: null, error: '模板说明不能超过 2000 个字符。' }
  }
  const content = String(form.content ?? '').trim()
  if (!content) return { valid: false, value: null, error: '模板内容不能为空。' }
  if (content.length > 10000) {
    return { valid: false, value: null, error: '模板内容不能超过 10000 个字符。' }
  }
  const reviewer = String(form.reviewer ?? '').trim()
  if (reviewer.length > 200) {
    return { valid: false, value: null, error: '指定审核者不能超过 200 个字符。' }
  }
  return {
    valid: true,
    error: '',
    value: {
      template_kind: templateKind,
      name,
      description,
      content,
      reviewer: reviewer || null,
    },
  }
}
