
const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/$/, '')

async function readResponse(response, fallbackMessage) {
  const contentType = response.headers.get('content-type') || ''

  const data = contentType.includes('application/json')
    ? await response.json()
    : await response.text()

  if (!response.ok) {
    const message =
      typeof data === 'object' && data !== null
        ? data.detail || fallbackMessage
        : data || fallbackMessage

    throw new Error(message)
  }

  return data
}

export async function uploadImage(file) {
  const formData = new FormData()
  formData.append('file', file)

  const response = await fetch(`${API_BASE_URL}/api/v1/upload`, {
    method: 'POST',
    body: formData,
  })

  return readResponse(response, 'Image upload failed.')
}

export async function analyzeImage(fileId, method) {
  const response = await fetch(
    `${API_BASE_URL}/api/v1/analyze/${method}/${encodeURIComponent(fileId)}`,
    { method: 'POST' }
  )

  return readResponse(response, `${method} analysis failed.`)
}

export async function analyzeAll(fileId) {
  return analyzeImage(fileId, 'combined')
}

export async function getAnalysisHistory() {
  const response = await fetch(`${API_BASE_URL}/api/v1/history`)
  return readResponse(response, 'Could not load analysis history.')
}

export async function getEvaluationSummary() {
  const response = await fetch(
    `${API_BASE_URL}/api/v1/evaluation/summary`
  )
  return readResponse(response, 'Could not load evaluation data.')
}

export function getOutputUrl(relativePath) {
  if (!relativePath) return ''

  const cleanPath = String(relativePath).replace(/^\/+/, '')
  return `${API_BASE_URL}/${cleanPath}`
}
