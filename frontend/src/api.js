const API_ROOT = '/api/v1'

function formatValidationDetail(detail) {
  if (!Array.isArray(detail) || detail.length === 0) return ''
  const messages = []
  for (const item of detail) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) return ''
    if (!Array.isArray(item.loc) || item.loc.length === 0) return ''
    const validLocation = item.loc.every((part) => (
      (typeof part === 'string' && part.trim() !== '')
      || (typeof part === 'number' && Number.isInteger(part))
    ))
    if (!validLocation) return ''
    if (typeof item.msg !== 'string' || item.msg.trim() === '') return ''
    messages.push(`${item.loc.join('.')}: ${item.msg.trim()}`)
  }
  return messages.join('; ')
}

function formatApiError(payload, fallback) {
  const detail = payload?.detail
  if (typeof detail === 'string' && detail.trim() !== '') return detail
  return formatValidationDetail(detail) || fallback
}

async function readErrorMessage(response, fallback) {
  try {
    return formatApiError(await response.json(), fallback)
  } catch {
    return fallback
  }
}

async function request(path, options = {}) {
  const token = sessionStorage.getItem('graphitiBusinessToken')
  const response = await fetch(`${API_ROOT}${path}`, {
    ...options,
    headers: {
      ...(options.body ? { 'Content-Type': 'application/json' } : {}),
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...options.headers,
    },
  })

  if (!response.ok) {
    const message = await readErrorMessage(response, `请求失败 (${response.status})`)
    const requestError = new Error(message)
    requestError.status = response.status
    throw requestError
  }

  return response.status === 204 ? null : response.json()
}

async function requestBlob(path) {
  const token = sessionStorage.getItem('graphitiBusinessToken')
  const response = await fetch(`${API_ROOT}${path}`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  })
  if (!response.ok) {
    const message = await readErrorMessage(response, `下载失败 (${response.status})`)
    throw new Error(message)
  }
  const disposition = response.headers.get('Content-Disposition') ?? ''
  return {
    blob: await response.blob(),
    fileName: disposition.match(/filename="?([^";]+)"?/i)?.[1] ?? 'dataset.jsonl',
    schemaVersion: response.headers.get('X-Dataset-Schema-Version') ?? '',
    exportId: response.headers.get('X-Dataset-Export-ID') ?? '',
  }
}

export const scenariosApi = {
  list(search = '', status = '') {
    const parameters = new URLSearchParams()
    if (search) parameters.set('search', search)
    if (status) parameters.set('status', status)
    const query = parameters.size ? `?${parameters}` : ''
    return request(`/scenarios/templates${query}`)
  },
  create(values) {
    return request('/scenarios/templates', { method: 'POST', body: JSON.stringify(values) })
  },
  createVersion(templateId, values, expectedVersion) {
    const parameters = new URLSearchParams()
    if (expectedVersion) parameters.set('expected_version', String(expectedVersion))
    const query = parameters.size ? `?${parameters}` : ''
    return request(`/scenarios/templates/${templateId}/versions${query}`, {
      method: 'POST',
      body: JSON.stringify(values),
    })
  },
  submitForReview(templateId, version) {
    return request(`/scenarios/templates/${templateId}/versions/${version}/submit`, { method: 'POST' })
  },
  review(templateId, version, decision) {
    return request(`/scenarios/templates/${templateId}/versions/${version}/review`, {
      method: 'POST',
      body: JSON.stringify(decision),
    })
  },
  diff(templateId, fromVersion, toVersion) {
    const parameters = new URLSearchParams({
      from_version: String(fromVersion),
      to_version: String(toVersion),
    })
    return request(`/scenarios/templates/${templateId}/versions/diff?${parameters}`)
  },
  publish(templateId, version) {
    return request(`/scenarios/templates/${templateId}/versions/${version}/publish`, { method: 'POST' })
  },
  deactivate(templateId, version) {
    return request(`/scenarios/templates/${templateId}/versions/${version}/deactivate`, { method: 'POST' })
  },
  getSnapshot(scenarioId, version) {
    return request(`/scenarios/instances/${encodeURIComponent(scenarioId)}/snapshots/${version}`)
  },
  getInstantiation(scenarioId, version) {
    return request(`/scenarios/instances/${encodeURIComponent(scenarioId)}/snapshots/${version}/instantiation`)
  },
}

export const generationApi = {
  createScenarioSnapshot(values) {
    return request('/scenarios/instances', { method: 'POST', body: JSON.stringify(values) })
  },
  createTask(values) {
    return request('/tasks', { method: 'POST', body: JSON.stringify(values) })
  },
  listTasks() {
    return request('/tasks')
  },
  getTask(taskId) {
    return request(`/tasks/${encodeURIComponent(taskId)}`)
  },
  generate(taskId, values, idempotencyKey) {
    return request(`/tasks/${encodeURIComponent(taskId)}/generate`, {
      method: 'POST',
      body: JSON.stringify(values),
      headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {},
    })
  },
}

export const jobsApi = {
  list({ status = [], jobType = '', limit = 100 } = {}) {
    const parameters = new URLSearchParams()
    for (const value of (Array.isArray(status) ? status : [status])) {
      if (value) parameters.append('status', value)
    }
    if (jobType) parameters.set('job_type', jobType)
    if (limit) parameters.set('limit', String(limit))
    const query = parameters.size ? `?${parameters}` : ''
    return request(`/jobs${query}`)
  },
  get(jobId) {
    return request(`/jobs/${encodeURIComponent(jobId)}`)
  },
  events(jobId, limit = 10) {
    const parameters = new URLSearchParams({ limit: String(limit) })
    return request(`/jobs/${encodeURIComponent(jobId)}/events?${parameters}`)
  },
  cancel(jobId) {
    return request(`/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' })
  },
}

export const samplesApi = {
  list({ taskId = '', status = '' } = {}) {
    const parameters = new URLSearchParams()
    if (taskId) parameters.set('task_id', taskId)
    if (status) parameters.set('status', status)
    const query = parameters.size ? `?${parameters}` : ''
    return request(`/samples${query}`)
  },
  get(sampleId) {
    return request(`/samples/${encodeURIComponent(sampleId)}`)
  },
  score(sampleId, values) {
    return request(`/samples/${encodeURIComponent(sampleId)}/score`, {
      method: 'POST',
      body: JSON.stringify(values),
    })
  },
  review(sampleId, values) {
    return request(`/samples/${encodeURIComponent(sampleId)}/review`, {
      method: 'PATCH',
      body: JSON.stringify(values),
    })
  },
}

export const datasetsApi = {
  preview(values) {
    return request('/datasets/export/preview', {
      method: 'POST',
      body: JSON.stringify(values),
    })
  },
  async export(values) {
    const token = sessionStorage.getItem('graphitiBusinessToken')
    const response = await fetch(`${API_ROOT}/datasets/export`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify(values),
    })
    if (!response.ok) {
      throw new Error(await readErrorMessage(response, `导出失败 (${response.status})`))
    }
    const disposition = response.headers.get('Content-Disposition') ?? ''
    const extension = values.format === 'grpo'
      ? 'parquet'
      : ['llamafactory_sft', 'llamafactory_dpo'].includes(values.format) ? 'zip' : 'jsonl'
    const fileName = disposition.match(/filename="?([^";]+)"?/i)?.[1] ?? `dataset.${extension}`
    return {
      blob: await response.blob(),
      fileName,
      schemaVersion: response.headers.get('X-Dataset-Schema-Version') ?? '',
      exportId: response.headers.get('X-Dataset-Export-ID') ?? '',
    }
  },
  listExports() {
    return request('/datasets/exports?limit=100')
  },
  downloadExport(exportId) {
    return requestBlob(`/datasets/exports/${encodeURIComponent(exportId)}/download`)
  },
  revokeExport(exportId, reason) {
    return request(`/datasets/exports/${encodeURIComponent(exportId)}/revoke`, {
      method: 'POST',
      body: JSON.stringify({ reason }),
    })
  },
}

export const authApi = {
  async login(username, password) {
    sessionStorage.removeItem('graphitiBusinessToken')
    try {
      const result = await request('/auth/login', {
        method: 'POST',
        body: JSON.stringify({ username, password }),
      })
      if (typeof result.access_token !== 'string' || !result.access_token) {
        throw new Error('登录响应缺少访问凭据')
      }
      sessionStorage.setItem('graphitiBusinessToken', result.access_token)
      return await request('/me')
    } catch (error) {
      sessionStorage.removeItem('graphitiBusinessToken')
      throw error
    }
  },
  me() {
    return request('/me')
  },
  async logout() {
    const pending = request('/auth/logout', { method: 'POST' })
    sessionStorage.removeItem('graphitiBusinessToken')
    await pending
  },
}

export const usersApi = {
  list() {
    return request('/users')
  },
  create(values) {
    return request('/users', { method: 'POST', body: JSON.stringify(values) })
  },
  update(userId, values) {
    return request(`/users/${encodeURIComponent(userId)}`, {
      method: 'PATCH',
      body: JSON.stringify(values),
    })
  },
}

export const documentsApi = {
  formats() {
    return request('/documents/formats')
  },
  list(corpusId = '') {
    const query = corpusId ? `?corpus_id=${encodeURIComponent(corpusId)}` : ''
    return request(`/documents${query}`)
  },
  get(documentId) {
    return request(`/documents/${encodeURIComponent(documentId)}`)
  },
  getExportPolicy(documentId) {
    return request(`/documents/${encodeURIComponent(documentId)}/export-policy`)
  },
  updateExportPolicy(documentId, values) {
    return request(`/documents/${encodeURIComponent(documentId)}/export-policy`, {
      method: 'PUT',
      body: JSON.stringify({
        export_enabled: values.export_enabled,
        reason: values.reason,
      }),
    })
  },
  getChunks(documentId, chunkIds) {
    return request(`/documents/${encodeURIComponent(documentId)}/chunks/lookup`, {
      method: 'POST',
      body: JSON.stringify({ chunk_ids: chunkIds }),
    })
  },
  previewChunkProfile(documentId, profile) {
    return request(`/documents/${encodeURIComponent(documentId)}/chunk-preview`, {
      method: 'POST',
      body: JSON.stringify(profile),
    })
  },
  applyChunkProfile(documentId, values) {
    return request(`/documents/${encodeURIComponent(documentId)}/chunk-profile`, {
      method: 'PUT',
      body: JSON.stringify(values),
    })
  },
  pageImage(documentId, pageNumber) {
    return requestBlob(`/documents/${encodeURIComponent(documentId)}/pages/${pageNumber}/image`)
  },
  async upload(file, metadata) {
    const parameters = new URLSearchParams(metadata)
    const token = sessionStorage.getItem('graphitiBusinessToken')
    const response = await fetch(`${API_ROOT}/documents?${parameters}`, {
      method: 'POST',
      headers: token ? { Authorization: `Bearer ${token}` } : {},
      body: (() => {
        const form = new FormData()
        form.append('file', file)
        return form
      })(),
    })
    if (!response.ok) {
      throw new Error(await readErrorMessage(response, `上传失败 (${response.status})`))
    }
    return response.json()
  },
  enrichPage(documentId, pageNumber) {
    return request(`/documents/${documentId}/pages/${pageNumber}/enrich`, { method: 'POST' })
  },
  enrichPages(documentId, pageNumbers) {
    return request(`/documents/${encodeURIComponent(documentId)}/page-enrichment-jobs`, {
      method: 'POST',
      body: JSON.stringify({ page_numbers: pageNumbers }),
    })
  },
  ingest(documentId, allowUnresolvedPages = false, idempotencyKey) {
    const query = allowUnresolvedPages ? '?allow_unresolved_pages=true' : ''
    return request(`/documents/${documentId}/ingest${query}`, {
      method: 'POST',
      headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {},
    })
  },
}

export const graphApi = {
  getExtractionProfile(graphScope) {
    const parameters = new URLSearchParams({ graph_scope: graphScope })
    return request(`/graph/extraction-profile?${parameters}`)
  },
  createExtractionProfile(graphScope, profile) {
    return request('/graph/extraction-profile', {
      method: 'POST',
      body: JSON.stringify({ graph_scope: graphScope, profile }),
    })
  },
  search(graphScope, query, limit = 10) {
    const parameters = new URLSearchParams({ graph_scope: graphScope, query, limit: String(limit) })
    return request(`/graph/search?${parameters}`)
  },
  reviewRelation(edgeUuid, graphScope, values) {
    const parameters = new URLSearchParams({ graph_scope: graphScope })
    return request(`/graph/relations/${encodeURIComponent(edgeUuid)}/review?${parameters}`, {
      method: 'PUT',
      body: JSON.stringify(values),
    })
  },
  getRelationCorrections(edgeUuid, graphScope) {
    const parameters = new URLSearchParams({ graph_scope: graphScope })
    return request(`/graph/relations/${encodeURIComponent(edgeUuid)}/corrections?${parameters}`)
  },
  updateRelationCorrection(edgeUuid, graphScope, values) {
    const parameters = new URLSearchParams({ graph_scope: graphScope })
    return request(`/graph/relations/${encodeURIComponent(edgeUuid)}/corrections?${parameters}`, {
      method: 'PUT',
      body: JSON.stringify(values),
    })
  },
  getEpisodeResolution(episodeId, graphScope) {
    const parameters = new URLSearchParams({ graph_scope: graphScope })
    return request(`/graph/episodes/${encodeURIComponent(episodeId)}/resolution?${parameters}`)
  },
}
