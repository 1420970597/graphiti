// Minimal synthetic XMLHttpRequest used by the document upload transport tests.
// It records requests and lets a test drive progress, completion, failure, and abort.
export class FakeXMLHttpRequest {
  static instances = []

  static reset() {
    FakeXMLHttpRequest.instances = []
  }

  constructor() {
    this.method = ''
    this.url = ''
    this.headers = {}
    this.body = null
    this.status = 0
    this.responseText = ''
    this.timeout = 0
    this.aborted = false
    this.sent = false
    this.upload = {}
    FakeXMLHttpRequest.instances.push(this)
  }

  open(method, url) {
    this.method = method
    this.url = url
  }

  setRequestHeader(name, value) {
    this.headers[name] = value
  }

  send(body) {
    this.sent = true
    this.body = body
  }

  abort() {
    if (this.aborted) return
    this.aborted = true
    this.onabort?.({})
  }

  emitUploadProgress({ loaded, total, lengthComputable = true }) {
    this.upload.onprogress?.({ loaded, total, lengthComputable })
  }

  emitUploadLoad() {
    this.upload.onload?.({})
  }

  respond({ status = 201, body = '' } = {}) {
    this.status = status
    this.responseText = typeof body === 'string' ? body : JSON.stringify(body)
    this.onload?.({})
  }

  fail() {
    this.onerror?.({})
  }

  emitTimeout() {
    this.ontimeout?.({})
  }
}
