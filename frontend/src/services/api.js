/**
 * Central API client for the Flood Damage Assessment backend.
 * All requests are relative so that the Vite dev proxy (or a reverse proxy)
 * can route them to the FastAPI service.
 */
const BASE = import.meta.env.VITE_API_BASE ?? ''

class ApiError extends Error {
  constructor(message, status, payload) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.payload = payload
  }
}

async function request(path, options = {}) {
  let response
  try {
    response = await fetch(`${BASE}${path}`, options)
  } catch (err) {
    throw new ApiError(
      'Cannot reach the backend service. Make sure the API is running on http://127.0.0.1:8000.',
      0,
      null,
    )
  }

  const contentType = response.headers.get('content-type') || ''
  let payload = null
  if (contentType.includes('application/json')) {
    payload = await response.json().catch(() => null)
  }

  if (!response.ok) {
    const message =
      (payload && (payload.error || payload.detail || payload.message)) ||
      `Request failed with status ${response.status}`
    throw new ApiError(message, response.status, payload)
  }
  return payload
}

function jsonInit(method, body) {
  return {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }
}

export const api = {
  health: () => request('/api/health'),

  dashboardStats: () => request('/api/dashboard/stats'),

  listAssessments: ({ severity, status, search, limit = 100, offset = 0 } = {}) => {
    const params = new URLSearchParams()
    if (severity) params.set('severity', severity)
    if (status) params.set('status', status)
    if (search) params.set('search', search)
    params.set('limit', String(limit))
    params.set('offset', String(offset))
    return request(`/api/assessments?${params.toString()}`)
  },

  getAssessment: (id) => request(`/api/assessments/${id}`),

  deleteAssessment: (id) => request(`/api/assessments/${id}`, { method: 'DELETE' }),

  uploadImage: (file, onProgress) =>
    new Promise((resolve, reject) => {
      const form = new FormData()
      form.append('file', file)
      const xhr = new XMLHttpRequest()
      xhr.open('POST', `${BASE}/api/assessments/upload`)
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable && onProgress) {
          onProgress(Math.round((e.loaded / e.total) * 100))
        }
      }
      xhr.onload = () => {
        let payload = null
        try {
          payload = JSON.parse(xhr.responseText)
        } catch {
          payload = null
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(payload)
        } else {
          reject(
            new ApiError(
              (payload && (payload.error || payload.detail)) || `Upload failed (${xhr.status})`,
              xhr.status,
              payload,
            ),
          )
        }
      }
      xhr.onerror = () =>
        reject(new ApiError('Network error during upload.', 0, null))
      xhr.send(form)
    }),

  analyze: (assessmentId, extra = {}) =>
    request('/api/assessments/analyze', jsonInit('POST', { assessment_id: assessmentId, ...extra })),

  compare: (preFile, postFile) => {
    const form = new FormData()
    form.append('pre_image', preFile)
    form.append('post_image', postFile)
    return request('/api/assessments/compare', { method: 'POST', body: form })
  },

  generateReport: (assessmentId) =>
    request(`/api/reports/generate/${assessmentId}`, { method: 'POST' }),

  listReports: () => request('/api/reports'),

  reportDownloadUrl: (reportId) => `${BASE}/api/reports/${reportId}/download`,
}

/** Resolve a server artefact path (e.g. "/files/storage/results/1/x.png"). */
export const fileUrl = (path) => (path ? `${BASE}${path}` : null)

export { ApiError }
