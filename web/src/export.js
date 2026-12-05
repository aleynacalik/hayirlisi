// F12: GLB + değişiklik JSON'u dışa aktarma

/**
 * Araç değerlerini JSON olarak indirir.
 * @param {string} modelUrl  - sunucudan gelen model_url
 * @param {Object} tools     - regions.tools
 * @param {Object} values    - { toolName: number }
 */
export function exportJSON(modelUrl, tools, values) {
  const filename = modelUrl ? modelUrl.split('/').pop() : 'model.glb'
  const payload = {
    model: filename,
    created: new Date().toISOString(),
    units: { length: 'mm', angle: 'deg' },
    tools: Object.entries(tools).map(([name, tool]) => ({
      name,
      label: tool.label,
      value: values[name] ?? 0,
      unit: tool.unit,
    })),
  }
  _download(
    JSON.stringify(payload, null, 2),
    'application/json',
    'changes.json'
  )
}

/**
 * Orijinal GLB'yi indirir (sunucu URL'sinden fetch).
 * @param {string} modelUrl
 */
export async function exportGLB(modelUrl) {
  if (!modelUrl) { alert('Model henüz yüklenmedi.'); return }
  try {
    const res = await fetch(modelUrl)
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    const blob = await res.blob()
    _download(blob, 'model/gltf-binary', 'model.glb')
  } catch (err) {
    alert(`GLB indirilemedi: ${err.message}`)
  }
}

function _download(data, type, filename) {
  const blob = data instanceof Blob ? data : new Blob([data], { type })
  const url  = URL.createObjectURL(blob)
  const a    = document.createElement('a')
  a.href     = url
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
