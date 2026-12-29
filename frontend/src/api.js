import { isVerifiedSessionIdentity } from './api-data.js'
import { parseContentDispositionFileName } from './content-disposition.js'
import { assertRequestPathLength } from './input-limits.js'
import { JOB_EVENTS_PAGE_SIZE, jobEventsMetadataFromHeaders, jobListMetadataFromHeaders, withJobEventsMetadata, withJobListMetadata } from './job-pagination.js'
import { listMetadataFromHeaders, withListMetadata } from './pagination.js'
import {
  createSessionExpiryGuard,
  isIdentityRevalidationExemptPath,
  isSessionExpiryExemptPath,
} from './session-expiry.js'

const API_ROOT = '/api/v1'
const SESSION_TOKEN_KEY = 'graphitiBusinessToken'
const IDENTITY_REVALIDATION_COOLDOWN_MS = 10_000

const sessionExpiryGuard = createSessionExpiryGuard()
let sessionExpiryHandler = null
let identityRefreshHandler = null
let identityRefreshInFlight = null
let identityRefreshSettled = null
let sessionActive = false
let currentCsrfToken = ''

// The workspace registers one handler that resets private state and shows the
// login recovery. It returns an unsubscribe for when the workspace unmounts.
export function registerSessionExpiryHandler(handler) {
  sessionExpiryHandler = typeof handler === 'function' ? handler : null
  return () => {
    if (sessionExpiryHandler === handler) sessionExpiryHandler = null
  }
}

// The workspace registers one handler that publishes a freshly verified
// identity after a forbidden response reveals a role or scope change.
export function registerIdentityRefreshHandler(handler) {
  identityRefreshHandler = typeof handler === 'function' ? handler : null
  return () => {
    if (identityRefreshHandler === handler) identityRefreshHandler = null
  }
}

function readSessionToken() {
  return sessionActive ? 'session' : ''
}

function captureSessionRequest() {
  return sessionExpiryGuard.capture(readSessionToken())
}

function readCookie(name) {
  try {
    const cookieString = globalThis.document?.cookie ?? ''
    const parts = String(cookieString).split(';')
    for (const part of parts) {
      const trimmed = part.trim()
      if (!trimmed) continue
      const separator = trimmed.indexOf('=')
      if (separator < 0) continue
      if (trimmed.slice(0, separator) !== name) continue
      return decodeURIComponent(trimmed.slice(separator + 1))
    }
  } catch {
    // Cookie access can be unavailable in restricted contexts.
  }
  return ''
}

function csrfToken() {
  return currentCsrfToken || readCookie('graphiti_business_csrf')
}

function isSameSession(left, right) {
  return Boolean(
    left
    && right
    && left.token
    && left.token === right.token
    && left.generation === right.generation,
  )
}

function isCurrentSession(session) {
  return isSameSession(session, sessionExpiryGuard.capture(readSessionToken()))
}

// A 401 (or a credential-rejecting revalidation response) ends the session
// only when it belongs to the current one. The session marker is cleared
// before the handler runs so recovery never depends on it, and the generation
// check makes concurrent or late responses transition at most once.
function endSession(session) {
  if (!sessionExpiryGuard.claim(session, readSessionToken())) return false
  sessionActive = false
  currentCsrfToken = ''
  identityRefreshSettled = null
  sessionExpiryHandler?.()
  return true
}

function expireSessionOnUnauthorized(session, path) {
  if (isSessionExpiryExemptPath(path)) return
  endSession(session)
}

// A 403 can mean an administrator changed roles or scopes while the current
// page kept its old identity. Revalidate /me at most once at a time per
// session, never recursively for /me itself, and not more often than the short
// cooldown after a completed attempt. The original 403 still settles with its
// own error; the refreshed identity is published separately.
function revalidateIdentityOnForbidden(session, path) {
  if (isIdentityRevalidationExemptPath(path)) return
  if (!isCurrentSession(session)) return
  if (identityRefreshInFlight && isSameSession(identityRefreshInFlight.session, session)) return
  if (
    identityRefreshSettled
    && isSameSession(identityRefreshSettled.session, session)
    && Date.now() - identityRefreshSettled.at < IDENTITY_REVALIDATION_COOLDOWN_MS
  ) {
    return
  }

  const entry = { session, promise: null }
  entry.promise = (async () => {
    try {
      const identity = await request('/me')
      // A login, logout, expiry, or another session transition supersedes this
      // response; it must not publish an identity into the new session.
      if (!isCurrentSession(session)) return null
      if (!isVerifiedSessionIdentity(identity)) return null
      identityRefreshHandler?.(identity)
      return identity
    } catch (error) {
      if (!isCurrentSession(session)) return null
      // A deactivated account or revoked session makes /me itself return a
      // credential rejection. Expire the same session lifecycle as a 401.
      if (error?.status === 401 || error?.status === 403) endSession(session)
      return null
    } finally {
      if (identityRefreshInFlight === entry) identityRefreshInFlight = null
      if (isCurrentSession(session)) {
        identityRefreshSettled = { session, at: Date.now() }
      }
    }
  })()
  identityRefreshInFlight = entry
}

// Every business fetch must settle, including while reading a response body.
// Ordinary reads, writes and polling use the short budget; endpoints that run a
// long job synchronously opt into the long budget explicitly. Keep these
// budgets below the matching nginx /api/ proxy timeouts in nginx.conf so the
// browser owns timeout handling and write recovery copy instead of nginx 504s.
const REQUEST_TIMEOUT_MS = 30_000
const LONG_REQUEST_TIMEOUT_MS = 10 * 60_000
// Uploads stream the file before the server parses and registers it. Apply the
// long synchronous budget plus one second per MiB of transfer allowance, capped
// so an upload always settles instead of hanging indefinitely.
const UPLOAD_TIMEOUT_PER_MIB_MS = 1_000
const UPLOAD_TIMEOUT_MAX_MS = 30 * 60_000
const WRITE_METHODS = new Set(['POST', 'PUT', 'PATCH', 'DELETE'])

const SAFE_VALIDATION_LOCATION = 'request'
const SAFE_CUSTOM_VALIDATION_MESSAGE = 'Invalid input'
const SAFE_LOCATION_ROOTS = new Set(['body', 'query', 'path', 'header', 'cookie'])
// Pydantic includes dictionary entry labels in loc for map value errors.
// These request maps take caller-supplied labels, so keep only the schema path.
const VALIDATION_MAP_CONTAINER_PATHS = [
  ['body', 'rubric', 'dimensions'],
  ['body', 'rubric', 'weights'],
]
const SAFE_LOCATION_SEGMENT = /^[A-Za-z_][A-Za-z0-9_-]{0,99}$/
const ORDINARY_VALIDATION_ERROR_TYPES = new Set([
  'arguments_type',
  'bool_parsing',
  'bool_type',
  'bytes_too_long',
  'bytes_too_short',
  'bytes_type',
  'callable_type',
  'complex_str_parsing',
  'complex_type',
  'date_future',
  'date_from_datetime_inexact',
  'date_past',
  'date_type',
  'datetime_future',
  'datetime_past',
  'datetime_type',
  'decimal_max_digits',
  'decimal_max_places',
  'decimal_multiple_of',
  'decimal_parsing',
  'decimal_too_big',
  'decimal_too_small',
  'decimal_type',
  'decimal_whole_digits',
  'dict_type',
  'enum',
  'enum_member',
  'extra_forbidden',
  'finite_number',
  'float_multiple_of',
  'float_parsing',
  'float_too_big',
  'float_too_small',
  'float_type',
  'frozen_field',
  'frozen_instance',
  'frozenset_type',
  'frozen_set_type',
  'greater_than',
  'greater_than_equal',
  'int_from_float',
  'int_multiple_of',
  'int_parsing',
  'int_parsing_size',
  'int_too_big',
  'int_too_small',
  'int_type',
  'int_unsigned',
  'is_instance_of',
  'is_subclass_of',
  'iterable_type',
  'json_invalid',
  'less_than',
  'less_than_equal',
  'list_type',
  'literal_error',
  'missing',
  'missing_sentinel_error',
  'multiple_of',
  'none_required',
  'set_item_not_hashable',
  'set_type',
  'string_pattern_mismatch',
  'string_sub_type',
  'string_too_long',
  'string_too_short',
  'string_type',
  'string_unicode',
  'time_delta_type',
  'time_type',
  'timezone_aware',
  'timezone_naive',
  'too_long',
  'too_short',
  'tuple_type',
  'url_scheme',
  'url_too_long',
  'url_type',
  'uuid_type',
  'uuid_version',
])

function safeValidationLocation(item) {
  let parts = item.loc
  if (item.type === 'extra_forbidden') {
    parts = parts.slice(0, -1)
  }
  if (parts.length === 0 || typeof parts[0] !== 'string' || !SAFE_LOCATION_ROOTS.has(parts[0])) {
    return SAFE_VALIDATION_LOCATION
  }
  const mapContainer = VALIDATION_MAP_CONTAINER_PATHS.find((prefix) => (
    parts.length > prefix.length
    && prefix.every((segment, index) => parts[index] === segment)
  ))
  if (mapContainer) {
    parts = mapContainer
  }
  const safePath = parts.every((part, index) => {
    if (index === 0) return true
    if (typeof part === 'number') return Number.isInteger(part) && part >= 0
    return typeof part === 'string' && SAFE_LOCATION_SEGMENT.test(part)
  })
  return safePath ? parts.join('.') : SAFE_VALIDATION_LOCATION
}

function safeValidationMessage(item) {
  const type = typeof item.type === 'string' ? item.type : ''
  if (!ORDINARY_VALIDATION_ERROR_TYPES.has(type)) return SAFE_CUSTOM_VALIDATION_MESSAGE
  return item.msg.trim()
}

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
    messages.push(`${safeValidationLocation(item)}: ${safeValidationMessage(item)}`)
  }
  return messages.join('; ')
}

function formatApiError(payload, fallback, status) {
  const detail = payload?.detail
  if (typeof detail === 'string' && detail.trim() !== '') return detail
  if (status !== 422) return fallback
  return formatValidationDetail(detail) || fallback
}

async function readErrorMessage(response, fallback) {
  try {
    return formatApiError(await response.json(), fallback, response.status)
  } catch (error) {
    if (isAbortError(error)) throw error
    return fallback
  }
}

function createTimeoutError(method) {
  const isWrite = WRITE_METHODS.has(String(method ?? 'GET').toUpperCase())
  const error = new Error(isWrite
    ? '请求超时，服务端可能已处理，请刷新确认后再操作'
    : '请求超时，请稍后重试')
  error.name = 'TimeoutError'
  return error
}

function createUploadTimeoutError() {
  const error = new Error('上传超时，文档可能已登记，请刷新文档列表确认后再重试')
  error.name = 'TimeoutError'
  return error
}

function resolveUploadTimeoutMs(fileSize, configuredTimeoutMs) {
  if (Number.isFinite(configuredTimeoutMs) && configuredTimeoutMs > 0) {
    return configuredTimeoutMs
  }
  const size = typeof fileSize === 'number' && Number.isFinite(fileSize) && fileSize > 0
    ? fileSize
    : 0
  const transferAllowanceMs = Math.floor(size / (1024 * 1024)) * UPLOAD_TIMEOUT_PER_MIB_MS
  return Math.min(UPLOAD_TIMEOUT_MAX_MS, LONG_REQUEST_TIMEOUT_MS + transferAllowanceMs)
}

// Bounds headers and body consumption together, while still honoring a caller
// signal. The timer and the caller listener are always released on settlement.
async function fetchBounded(url, options = {}, { timeoutMs = REQUEST_TIMEOUT_MS, readResponse } = {}) {
  const callerSignal = options.signal
  const controller = new AbortController()
  let timer
  const abortFromCaller = () => controller.abort(callerSignal?.reason)
  if (callerSignal?.aborted) {
    abortFromCaller()
  } else {
    callerSignal?.addEventListener('abort', abortFromCaller, { once: true })
    timer = setTimeout(() => controller.abort(createTimeoutError(options.method)), timeoutMs)
  }
  try {
    controller.signal.throwIfAborted()
    const response = await fetch(url, { ...options, signal: controller.signal })
    controller.signal.throwIfAborted()
    return await readResponse(response)
  } catch (error) {
    // Fetch may reject an interrupted body read with its own error.
    controller.signal.throwIfAborted()
    throw error
  } finally {
    clearTimeout(timer)
    callerSignal?.removeEventListener('abort', abortFromCaller)
  }
}

async function request(path, options = {}) {
  const { timeoutMs = REQUEST_TIMEOUT_MS, includeResponseMetadata = false, ...fetchOptions } = options
  // Reject an over-long target before it can become an nginx 414. Search
  // terms are percent-encoded, so multibyte text grows up to nine bytes per
  // character even when the field itself is within its character cap.
  assertRequestPathLength(`${API_ROOT}${path}`)
  const session = captureSessionRequest()
  const method = String(fetchOptions.method ?? 'GET').toUpperCase()
  const headers = {
    ...(fetchOptions.body ? { 'Content-Type': 'application/json' } : {}),
    ...fetchOptions.headers,
  }
  if (WRITE_METHODS.has(method)) {
    const token = csrfToken()
    if (token) headers['X-CSRF-Token'] = token
  }
  return fetchBounded(`${API_ROOT}${path}`, {
    ...fetchOptions,
    credentials: 'same-origin',
    headers,
  }, {
    timeoutMs,
    readResponse: async (response) => {
      if (!response.ok) {
        if (response.status === 401) expireSessionOnUnauthorized(session, path)
        else if (response.status === 403) revalidateIdentityOnForbidden(session, path)
        const message = await readErrorMessage(response, `请求失败 (${response.status})`)
        const requestError = new Error(message)
        requestError.status = response.status
        throw requestError
      }
      const payload = response.status === 204 ? null : await response.json()
      return includeResponseMetadata ? { data: payload, headers: response.headers } : payload
    },
  })
}

async function requestBlob(path, options = {}) {
  const { timeoutMs = REQUEST_TIMEOUT_MS, ...fetchOptions } = options
  assertRequestPathLength(`${API_ROOT}${path}`)
  const session = captureSessionRequest()
  const method = String(fetchOptions.method ?? 'GET').toUpperCase()
  const headers = { ...fetchOptions.headers }
  if (WRITE_METHODS.has(method)) {
    const token = csrfToken()
    if (token) headers['X-CSRF-Token'] = token
  }
  return fetchBounded(`${API_ROOT}${path}`, {
    ...fetchOptions,
    credentials: 'same-origin',
    headers,
  }, {
    timeoutMs,
    readResponse: async (response) => {
      if (!response.ok) {
        if (response.status === 401) expireSessionOnUnauthorized(session, path)
        else if (response.status === 403) revalidateIdentityOnForbidden(session, path)
        const message = await readErrorMessage(response, `下载失败 (${response.status})`)
        const error = new Error(message)
        error.status = response.status
        throw error
      }
      const disposition = response.headers.get('Content-Disposition') ?? ''
      return {
        blob: await response.blob(),
        fileName: parseContentDispositionFileName(disposition, 'dataset.jsonl'),
        schemaVersion: response.headers.get('X-Dataset-Schema-Version') ?? '',
        exportId: response.headers.get('X-Dataset-Export-ID') ?? '',
      }
    },
  })
}

export function isAbortError(error) {
  return error?.name === 'AbortError'
}

function createAbortError() {
  const error = new Error('上传已取消')
  error.name = 'AbortError'
  return error
}

function uploadDocumentWithProgress(form, {
  onProgress,
  signal,
  timeoutMs = LONG_REQUEST_TIMEOUT_MS,
} = {}) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(createAbortError())
      return
    }
    const session = captureSessionRequest()
    const xhr = new XMLHttpRequest()
    let settled = false
    let sentBytes = 0
    let totalBytes = null

    function cleanup() {
      signal?.removeEventListener('abort', handleAbort)
    }

    function settle(callback, value) {
      if (settled) return
      settled = true
      cleanup()
      callback(value)
    }

    function handleAbort() {
      if (settled) return
      settle(reject, createAbortError())
      xhr.abort()
    }

    function report(progress) {
      if (settled) return
      onProgress?.(progress)
    }

    xhr.open('POST', `${API_ROOT}/documents`)
    xhr.timeout = resolveUploadTimeoutMs(null, timeoutMs)
    xhr.withCredentials = true
    const uploadCsrfToken = csrfToken()
    if (uploadCsrfToken) xhr.setRequestHeader('X-CSRF-Token', uploadCsrfToken)
    xhr.upload.onprogress = (event) => {
      sentBytes = event.loaded
      totalBytes = event.lengthComputable ? event.total : null
      report({ phase: 'upload', loaded: sentBytes, total: totalBytes })
    }
    // Network send finished; the server is still parsing and registering the document.
    xhr.upload.onload = () => report({ phase: 'processing', loaded: sentBytes, total: totalBytes })
    xhr.onload = () => {
      if (settled) return
      if (xhr.status >= 200 && xhr.status < 300) {
        let document
        try {
          document = JSON.parse(xhr.responseText)
        } catch {
          // A successful HTTP status alone cannot confirm the registration.
        }
        if (typeof document?.document_id === 'string' && document.document_id.trim()) {
          settle(resolve, document)
        } else {
          settle(reject, new Error('无法确认文档登记结果，请刷新文档列表后再试。'))
        }
        return
      }
      let message = `上传失败 (${xhr.status})`
      try {
        message = formatApiError(JSON.parse(xhr.responseText), message, xhr.status)
      } catch {
        // Keep the operation fallback for non-JSON error bodies.
      }
      const error = new Error(message)
      error.status = xhr.status
      // Settle with the upload's own error first: the expiry handler resets the
      // workspace and may abort this upload controller.
      settle(reject, error)
      if (xhr.status === 401) expireSessionOnUnauthorized(session, '/documents')
      else if (xhr.status === 403) revalidateIdentityOnForbidden(session, '/documents')
    }
    xhr.onerror = () => settle(reject, new Error('网络错误，上传未完成，请检查连接后重试'))
    xhr.ontimeout = () => settle(reject, createUploadTimeoutError())
    xhr.onabort = () => settle(reject, createAbortError())
    signal?.addEventListener('abort', handleAbort, { once: true })
    xhr.send(form)
  })
}

export const scenariosApi = {
  list(search = '', status = '', { limit = null, offset = 0, signal = null } = {}) {
    const parameters = new URLSearchParams()
    if (search) parameters.set('search', search)
    if (status) parameters.set('status', status)
    if (limit !== null) parameters.set('limit', String(limit))
    if (offset) parameters.set('offset', String(offset))
    const query = parameters.size ? `?${parameters}` : ''
    return request(`/scenarios/templates${query}`, signal ? { signal } : {})
  },
  create(values) {
    return request('/scenarios/templates', { method: 'POST', body: JSON.stringify(values) })
  },
  createVersion(templateId, values, expectedVersion) {
    const parameters = new URLSearchParams()
    if (expectedVersion) parameters.set('expected_version', String(expectedVersion))
    const query = parameters.size ? `?${parameters}` : ''
    return request(`/scenarios/templates/${encodeURIComponent(templateId)}/versions${query}`, {
      method: 'POST',
      body: JSON.stringify(values),
    })
  },
  submitForReview(templateId, version) {
    return request(
      `/scenarios/templates/${encodeURIComponent(templateId)}/versions/${encodeURIComponent(version)}/submit`,
      { method: 'POST' },
    )
  },
  review(templateId, version, decision) {
    return request(
      `/scenarios/templates/${encodeURIComponent(templateId)}/versions/${encodeURIComponent(version)}/review`,
      {
        method: 'POST',
        body: JSON.stringify(decision),
      },
    )
  },
  diff(templateId, fromVersion, toVersion) {
    const parameters = new URLSearchParams({
      from_version: String(fromVersion),
      to_version: String(toVersion),
    })
    return request(`/scenarios/templates/${encodeURIComponent(templateId)}/versions/diff?${parameters}`)
  },
  publish(templateId, version) {
    return request(
      `/scenarios/templates/${encodeURIComponent(templateId)}/versions/${encodeURIComponent(version)}/publish`,
      { method: 'POST' },
    )
  },
  deactivate(templateId, version) {
    return request(
      `/scenarios/templates/${encodeURIComponent(templateId)}/versions/${encodeURIComponent(version)}/deactivate`,
      { method: 'POST' },
    )
  },
  instantiate(templateId, version, values) {
    return request(
      `/scenarios/templates/${encodeURIComponent(templateId)}/versions/${encodeURIComponent(version)}/instantiate`,
      { method: 'POST', body: JSON.stringify(values) },
    )
  },
  getSnapshot(scenarioId, version) {
    return request(
      `/scenarios/instances/${encodeURIComponent(scenarioId)}/snapshots/${encodeURIComponent(version)}`,
    )
  },
  getInstantiation(scenarioId, version) {
    return request(
      `/scenarios/instances/${encodeURIComponent(scenarioId)}/snapshots/${encodeURIComponent(version)}/instantiation`,
    )
  },
}

export const generationTemplatesApi = {
  list({ kind = '', status = '', search = '', enabled = null, limit = null, offset = 0 } = {}, options = {}) {
    const parameters = new URLSearchParams()
    if (kind) parameters.set('kind', kind)
    if (status) parameters.set('status', status)
    if (search) parameters.set('search', search)
    if (enabled === true || enabled === false) parameters.set('enabled', String(enabled))
    if (limit !== null) parameters.set('limit', String(limit))
    if (offset) parameters.set('offset', String(offset))
    const query = parameters.size ? `?${parameters}` : ''
    return request(`/generation/templates${query}`, options?.signal ? { signal: options.signal } : {})
  },
  get(templateId, version = null, options = {}) {
    const parameters = new URLSearchParams()
    if (version !== null) parameters.set('version', String(version))
    const query = parameters.size ? `?${parameters}` : ''
    return request(
      `/generation/templates/${encodeURIComponent(templateId)}${query}`,
      options?.signal ? { signal: options.signal } : {},
    )
  },
  create(values) {
    return request('/generation/templates', { method: 'POST', body: JSON.stringify(values) })
  },
  createVersion(templateId, values, expectedVersion) {
    const parameters = new URLSearchParams()
    if (expectedVersion) parameters.set('expected_version', String(expectedVersion))
    const query = parameters.size ? `?${parameters}` : ''
    return request(`/generation/templates/${encodeURIComponent(templateId)}/versions${query}`, {
      method: 'POST',
      body: JSON.stringify(values),
    })
  },
  submitForReview(templateId, version) {
    return request(
      `/generation/templates/${encodeURIComponent(templateId)}/versions/${encodeURIComponent(version)}/submit`,
      { method: 'POST' },
    )
  },
  review(templateId, version, decision) {
    return request(
      `/generation/templates/${encodeURIComponent(templateId)}/versions/${encodeURIComponent(version)}/review`,
      { method: 'POST', body: JSON.stringify(decision) },
    )
  },
  diff(templateId, fromVersion, toVersion) {
    const parameters = new URLSearchParams({
      from_version: String(fromVersion),
      to_version: String(toVersion),
    })
    return request(
      `/generation/templates/${encodeURIComponent(templateId)}/versions/diff?${parameters}`,
    )
  },
  publish(templateId, version) {
    return request(
      `/generation/templates/${encodeURIComponent(templateId)}/versions/${encodeURIComponent(version)}/publish`,
      { method: 'POST' },
    )
  },
  enable(templateId, version) {
    return request(
      `/generation/templates/${encodeURIComponent(templateId)}/versions/${encodeURIComponent(version)}/enable`,
      { method: 'POST' },
    )
  },
  deactivate(templateId, version) {
    return request(
      `/generation/templates/${encodeURIComponent(templateId)}/versions/${encodeURIComponent(version)}/deactivate`,
      { method: 'POST' },
    )
  },
  disable(templateId, version) {
    return request(
      `/generation/templates/${encodeURIComponent(templateId)}/versions/${encodeURIComponent(version)}/disable`,
      { method: 'POST' },
    )
  },
}

export const generationApi = {
  createScenarioSnapshot(values) {
    return request('/scenarios/instances', { method: 'POST', body: JSON.stringify(values) })
  },
  createTask(values) {
    return request('/tasks', { method: 'POST', body: JSON.stringify(values) })
  },
  async listTasks({ limit = null, offset = 0, signal = null } = {}) {
    const parameters = new URLSearchParams()
    if (limit !== null) parameters.set('limit', String(limit))
    if (offset) parameters.set('offset', String(offset))
    const query = parameters.size ? `?${parameters}` : ''
    const { data, headers } = await request(`/tasks${query}`, {
      includeResponseMetadata: true,
      ...(signal ? { signal } : {}),
    })
    if (!Array.isArray(data)) return data
    return withListMetadata(
      data,
      listMetadataFromHeaders(headers, { limit, offset }),
    )
  },
  getTask(taskId, options = {}) {
    return request(`/tasks/${encodeURIComponent(taskId)}`, options?.signal ? { signal: options.signal } : {})
  },
  generate(taskId, values, idempotencyKey, options = {}) {
    return request(`/tasks/${encodeURIComponent(taskId)}/generate`, {
      method: 'POST',
      body: JSON.stringify(values),
      headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {},
      ...(options?.signal ? { signal: options.signal } : {}),
    })
  },
}

export const jobsApi = {
  async list({ status = [], jobType = '', limit = 100, offset = 0 } = {}) {
    const parameters = new URLSearchParams()
    for (const value of (Array.isArray(status) ? status : [status])) {
      if (value) parameters.append('status', value)
    }
    if (jobType) parameters.set('job_type', jobType)
    if (limit) parameters.set('limit', String(limit))
    if (offset) parameters.set('offset', String(offset))
    const query = parameters.size ? `?${parameters}` : ''
    const { data, headers } = await request(`/jobs${query}`, { includeResponseMetadata: true })
    if (!Array.isArray(data)) return data
    return withJobListMetadata(data, jobListMetadataFromHeaders(headers, { limit, offset }))
  },
  get(jobId) {
    return request(`/jobs/${encodeURIComponent(jobId)}`)
  },
  async events(jobId, limit = JOB_EVENTS_PAGE_SIZE, { beforeEventId = null } = {}) {
    const parameters = new URLSearchParams({ limit: String(limit) })
    if (beforeEventId) parameters.set('before_event_id', String(beforeEventId))
    const { data, headers } = await request(
      `/jobs/${encodeURIComponent(jobId)}/events?${parameters}`,
      { includeResponseMetadata: true },
    )
    if (!Array.isArray(data)) return data
    return withJobEventsMetadata(
      data,
      jobEventsMetadataFromHeaders(headers, { limit }),
    )
  },
  cancel(jobId) {
    return request(`/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' })
  },
}

export const samplesApi = {
  list({ taskId = '', status = '', signal = null } = {}, options = {}) {
    const resolvedSignal = signal ?? options?.signal ?? null
    const parameters = new URLSearchParams()
    if (taskId) parameters.set('task_id', taskId)
    if (status) parameters.set('status', status)
    const query = parameters.size ? `?${parameters}` : ''
    return request(`/samples${query}`, resolvedSignal ? { signal: resolvedSignal } : {})
  },
  page({ taskId = '', status = '', search = '', limit = 50, offset = 0, signal = null } = {}, options = {}) {
    const resolvedSignal = signal ?? options?.signal ?? null
    const parameters = new URLSearchParams({ limit: String(limit) })
    if (taskId) parameters.set('task_id', taskId)
    if (status) parameters.set('status', status)
    if (search) parameters.set('search', search)
    if (offset) parameters.set('offset', String(offset))
    return request(`/samples/page?${parameters}`, resolvedSignal ? { signal: resolvedSignal } : {})
  },
  counts({ taskId = '', status = '', search = '', signal = null } = {}, options = {}) {
    const resolvedSignal = signal ?? options?.signal ?? null
    const parameters = new URLSearchParams()
    if (taskId) parameters.set('task_id', taskId)
    if (status) parameters.set('status', status)
    if (search) parameters.set('search', search)
    const query = parameters.size ? `?${parameters}` : ''
    return request(`/samples/counts${query}`, resolvedSignal ? { signal: resolvedSignal } : {})
  },
  get(sampleId, options = {}) {
    return request(`/samples/${encodeURIComponent(sampleId)}`, options?.signal ? { signal: options.signal } : {})
  },
  score(sampleId, values, options = {}) {
    const normalized = typeof options === 'string' ? { idempotencyKey: options } : (options ?? {})
    const signal = normalized.signal ?? null
    const idempotencyKey = normalized.idempotencyKey ?? normalized.idempotency_key ?? null
    return request(`/samples/${encodeURIComponent(sampleId)}/score`, {
      method: 'POST',
      body: JSON.stringify(values),
      headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {},
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
      ...(signal ? { signal } : {}),
    })
  },
  review(sampleId, values, { ifMatch = '' } = {}) {
    return request(`/samples/${encodeURIComponent(sampleId)}/review`, {
      method: 'PATCH',
      ...(ifMatch ? { headers: { 'If-Match': ifMatch } } : {}),
      body: JSON.stringify(values),
    })
  },
}

export const datasetsApi = {
  preview(values, options = {}) {
    const normalized = typeof options === 'string' ? { signal: options } : (options ?? {})
    const signal = normalized.signal ?? null
    const idempotencyKey = normalized.idempotencyKey ?? normalized.idempotency_key ?? null
    return request('/datasets/export/preview', {
      method: 'POST',
      body: JSON.stringify(values),
      headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {},
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
      ...(signal ? { signal } : {}),
    })
  },
  async export(values, options = {}) {
    const session = captureSessionRequest()
    const headers = { 'Content-Type': 'application/json' }
    const token = csrfToken()
    if (token) headers['X-CSRF-Token'] = token
    return fetchBounded(`${API_ROOT}/datasets/export`, {
      method: 'POST',
      credentials: 'same-origin',
      headers,
      body: JSON.stringify(values),
      signal: options.signal,
    }, {
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
      readResponse: async (response) => {
        if (!response.ok) {
          if (response.status === 401) expireSessionOnUnauthorized(session, '/datasets/export')
          else if (response.status === 403) revalidateIdentityOnForbidden(session, '/datasets/export')
          const error = new Error(await readErrorMessage(response, `导出失败 (${response.status})`))
          error.status = response.status
          throw error
        }
        const disposition = response.headers.get('Content-Disposition') ?? ''
        const extension = values.format === 'grpo'
          ? 'parquet'
          : ['llamafactory_sft', 'llamafactory_dpo'].includes(values.format) ? 'zip' : 'jsonl'
        const fileName = parseContentDispositionFileName(disposition, `dataset.${extension}`)
        return {
          blob: await response.blob(),
          fileName,
          schemaVersion: response.headers.get('X-Dataset-Schema-Version') ?? '',
          exportId: response.headers.get('X-Dataset-Export-ID') ?? '',
          artifactKind: response.headers.get('X-Dataset-Artifact-Kind') ?? 'canonical',
          projectionSchemaVersion: response.headers.get('X-Dataset-Projection-Schema-Version') ?? '',
          projectionOf: response.headers.get('X-Dataset-Projection-Of') ?? '',
        }
      },
    })
  },
  listExports({ limit = 100, offset = 0, signal = null } = {}, options = {}) {
    const resolvedSignal = signal ?? options?.signal ?? null
    const parameters = new URLSearchParams({ limit: String(limit) })
    if (offset) parameters.set('offset', String(offset))
    return request(`/datasets/exports?${parameters}`, resolvedSignal ? { signal: resolvedSignal } : {})
  },
  exportOptions({ limit = 100, signal = null } = {}, options = {}) {
    const resolvedSignal = signal ?? options?.signal ?? null
    const parameters = new URLSearchParams({ limit: String(limit) })
    return request(
      `/datasets/export/options?${parameters}`,
      resolvedSignal ? { signal: resolvedSignal } : {},
    )
  },
  downloadExport(exportId, options = {}) {
    return requestBlob(`/datasets/exports/${encodeURIComponent(exportId)}/download`, {
      ...options,
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
    })
  },
  revokeExport(exportId, reason) {
    return request(`/datasets/exports/${encodeURIComponent(exportId)}/revoke`, {
      method: 'POST',
      body: JSON.stringify({ reason }),
    })
  },
}

export const authApi = {
  async login(username, password, { shouldApply = () => true } = {}) {
    if (!shouldApply()) return null
    // Any request still in flight for the previous session must not end the
    // session this login is about to establish.
    sessionExpiryGuard.invalidate()
    sessionActive = false
    currentCsrfToken = ''
    try {
      const result = await request('/auth/login', {
        method: 'POST',
        body: JSON.stringify({ username, password }),
      })
      if (!shouldApply()) return null
      if (typeof result?.access_token !== 'string' || !result.access_token) {
        throw new Error('登录响应缺少访问凭据')
      }
      if (typeof result?.csrf_token === 'string' && result.csrf_token) {
        currentCsrfToken = result.csrf_token
      }
      const identity = await request('/me')
      if (!shouldApply()) return null
      if (!isVerifiedSessionIdentity(identity)) {
        throw new Error('登录响应缺少有效账户信息')
      }
      sessionActive = true
      sessionExpiryGuard.invalidate()
      return identity
    } catch (error) {
      if (!shouldApply()) return null
      throw error
    }
  },
  async me() {
    const session = captureSessionRequest()
    const identity = await request('/me')
    // Startup verification also restores the in-memory session marker for an
    // existing httpOnly cookie session so later 401/403 responses can end the
    // same session generation. A login/logout/expiry during the request has
    // already superseded this verification and must not be reactivated.
    if (!isVerifiedSessionIdentity(identity)) return identity
    const current = sessionExpiryGuard.capture(readSessionToken())
    if (session.token === current.token && session.generation === current.generation) {
      sessionActive = true
    }
    return identity
  },
  async logout() {
    sessionActive = false
    currentCsrfToken = ''
    sessionExpiryGuard.invalidate()
    await request('/auth/logout', { method: 'POST' })
  },
}

// Self-service account management: every call is scoped to the caller's own
// sessions by the API, so no user id is sent from the browser.
export const accountApi = {
  listSessions(options = {}) {
    return request('/auth/sessions', options?.signal ? { signal: options.signal } : {})
  },
  revokeSession(sessionId) {
    return request(`/auth/sessions/${encodeURIComponent(sessionId)}`, { method: 'DELETE' })
  },
  revokeOtherSessions() {
    return request('/auth/sessions/revoke-others', { method: 'POST' })
  },
  changePassword(currentPassword, newPassword) {
    return request('/auth/password', {
      method: 'POST',
      body: JSON.stringify({
        current_password: currentPassword,
        new_password: newPassword,
      }),
    })
  },
}

export const usersApi = {
  async list({ limit = null, offset = 0, signal = null } = {}) {
    const parameters = new URLSearchParams()
    if (limit !== null) parameters.set('limit', String(limit))
    if (offset) parameters.set('offset', String(offset))
    const query = parameters.size ? `?${parameters}` : ''
    const { data, headers } = await request(`/users${query}`, {
      includeResponseMetadata: true,
      ...(signal ? { signal } : {}),
    })
    if (!Array.isArray(data)) return data
    return withListMetadata(
      data,
      listMetadataFromHeaders(headers, { limit, offset }),
    )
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

export const systemSettingsApi = {
  get(options = {}) {
    return request('/system-settings', options?.signal ? { signal: options.signal } : {})
  },
  update(values) {
    return request('/system-settings', {
      method: 'PATCH',
      body: JSON.stringify(values),
    })
  },
}

export const documentsApi = {
  formats() {
    return request('/documents/formats')
  },
  stats(options = {}) {
    return request('/documents/stats', options?.signal ? { signal: options.signal } : {})
  },
  async list(corpusId = '', { search = '', limit = null, offset = 0, signal = null } = {}, options = {}) {
    const resolvedSignal = signal ?? options?.signal ?? null
    const parameters = new URLSearchParams()
    if (corpusId) parameters.set('corpus_id', corpusId)
    if (search) parameters.set('search', search)
    if (limit !== null) parameters.set('limit', String(limit))
    if (offset) parameters.set('offset', String(offset))
    const query = parameters.size ? `?${parameters}` : ''
    const { data, headers } = await request(`/documents${query}`, {
      includeResponseMetadata: true,
      ...(resolvedSignal ? { signal: resolvedSignal } : {}),
    })
    if (!Array.isArray(data)) return data
    return withListMetadata(
      data,
      listMetadataFromHeaders(headers, { limit, offset }),
    )
  },
  get(documentId, options = {}) {
    return request(`/documents/${encodeURIComponent(documentId)}`, options?.signal ? { signal: options.signal } : {})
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
  getDeletionRequest(documentId) {
    return request(`/documents/${encodeURIComponent(documentId)}/deletion-request`)
  },
  createDeletionRequest(documentId, values) {
    return request(`/documents/${encodeURIComponent(documentId)}/deletion-request`, {
      method: 'POST',
      body: JSON.stringify({
        source_snapshot_sha256: values.source_snapshot_sha256,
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
  previewChunkProfile(documentId, profile, options = {}) {
    const normalized = typeof options === 'string' ? { signal: options } : (options ?? {})
    const signal = normalized.signal ?? null
    const idempotencyKey = normalized.idempotencyKey ?? normalized.idempotency_key ?? null
    return request(`/documents/${encodeURIComponent(documentId)}/chunk-preview`, {
      method: 'POST',
      body: JSON.stringify(profile),
      headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {},
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
      ...(signal ? { signal } : {}),
    })
  },
  applyChunkProfile(documentId, values, options = {}) {
    const normalized = typeof options === 'string' ? { signal: options } : (options ?? {})
    const signal = normalized.signal ?? null
    const idempotencyKey = normalized.idempotencyKey ?? normalized.idempotency_key ?? null
    return request(`/documents/${encodeURIComponent(documentId)}/chunk-profile`, {
      method: 'PUT',
      body: JSON.stringify(values),
      headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {},
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
      ...(signal ? { signal } : {}),
    })
  },
  pageImage(documentId, pageNumber, options = {}) {
    const { region, ...requestOptions } = options
    const query = Array.isArray(region) && region.length === 4
      ? `?region=${encodeURIComponent(region.join(','))}`
      : ''
    return requestBlob(
      `/documents/${encodeURIComponent(documentId)}/pages/${encodeURIComponent(pageNumber)}/image${query}`,
      requestOptions,
    )
  },
  async upload(file, metadata, options = {}) {
    const form = new FormData()
    form.append('file', file)
    for (const [key, value] of Object.entries(metadata ?? {})) {
      if (value === undefined || value === null || value === '') continue
      form.append(key, String(value))
    }
    const timeoutMs = resolveUploadTimeoutMs(file?.size, options.timeoutMs)
    return uploadDocumentWithProgress(form, { ...options, timeoutMs })
  },
  enrichPage(documentId, pageNumber, options = {}) {
    const normalized = typeof options === 'string' ? { signal: options } : (options ?? {})
    const signal = normalized.signal ?? null
    const idempotencyKey = normalized.idempotencyKey ?? normalized.idempotency_key ?? null
    return request(
      `/documents/${encodeURIComponent(documentId)}/pages/${encodeURIComponent(pageNumber)}/enrich`,
      {
        method: 'POST',
        timeoutMs: LONG_REQUEST_TIMEOUT_MS,
        headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {},
        ...(signal ? { signal } : {}),
      },
    )
  },
  enrichPages(documentId, pageNumbers, options = {}) {
    const normalized = typeof options === 'string' ? { signal: options } : (options ?? {})
    const signal = normalized.signal ?? null
    const idempotencyKey = normalized.idempotencyKey ?? normalized.idempotency_key ?? null
    return request(`/documents/${encodeURIComponent(documentId)}/page-enrichment-jobs`, {
      method: 'POST',
      body: JSON.stringify({ page_numbers: pageNumbers }),
      headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {},
      ...(signal ? { signal } : {}),
    })
  },
  ingest(documentId, allowUnresolvedPages = false, idempotencyKey, options = {}) {
    const normalized = typeof idempotencyKey === 'object' && idempotencyKey !== null
      ? { ...idempotencyKey, ...options }
      : options
    const resolvedIdempotencyKey = typeof idempotencyKey === 'string'
      ? idempotencyKey
      : (normalized.idempotencyKey ?? normalized.idempotency_key ?? null)
    const signal = normalized.signal ?? null
    const query = allowUnresolvedPages ? '?allow_unresolved_pages=true' : ''
    return request(`/documents/${encodeURIComponent(documentId)}/ingest${query}`, {
      method: 'POST',
      headers: resolvedIdempotencyKey ? { 'Idempotency-Key': resolvedIdempotencyKey } : {},
      ...(signal ? { signal } : {}),
    })
  },
}

export const graphApi = {
  getExtractionProfile(graphScope, options = {}) {
    const parameters = new URLSearchParams({ graph_scope: graphScope })
    return request(`/graph/extraction-profile?${parameters}`, options?.signal ? { signal: options.signal } : {})
  },
  createExtractionProfile(graphScope, profile) {
    return request('/graph/extraction-profile', {
      method: 'POST',
      body: JSON.stringify({ graph_scope: graphScope, profile }),
    })
  },
  search(graphScope, query, limit = 10, filters = {}, options = {}) {
    const normalized = typeof filters === 'object' && filters !== null ? filters : {}
    const signal = options?.signal ?? normalized.signal ?? null
    const parameters = new URLSearchParams({ graph_scope: graphScope, query, limit: String(limit) })
    const entityUuid = typeof normalized.entity_uuid === 'string' ? normalized.entity_uuid.trim() : ''
    // Relation names are exact identifiers; only blank values are omitted.
    const relationType = typeof normalized.relation_type === 'string' ? normalized.relation_type : ''
    if (entityUuid) parameters.set('entity_uuid', entityUuid)
    if (relationType.trim()) parameters.set('relation_type', relationType)
    return request(`/graph/search?${parameters}`, { timeoutMs: LONG_REQUEST_TIMEOUT_MS, ...(signal ? { signal } : {}) })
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
