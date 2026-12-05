const PANEL_STYLE = `
#tool-panel {
  position: fixed; top: 0; right: 0; height: 100vh;
  width: 240px; background: #111; color: #fff;
  font-family: system-ui, -apple-system, sans-serif; font-size: 12px;
  padding: 20px 16px 16px; overflow-y: auto;
  display: flex; flex-direction: column; gap: 2px;
  border-left: 1px solid rgba(255,255,255,.08);
}
#tool-panel::-webkit-scrollbar { width: 0; }
.tool-row {
  display: flex; flex-direction: column; gap: 4px;
  padding: 10px 0; border-bottom: 1px solid rgba(255,255,255,.06);
}
.tool-row:last-of-type { border-bottom: none; }
.tool-row label { font-weight: 400; color: rgba(255,255,255,.55); font-size: 11px; letter-spacing: .02em; }
.tool-row input[type=range] { width: 100%; accent-color: #fff; cursor: pointer; }
.tool-row .val { font-size: 10px; color: rgba(255,255,255,.35); text-align: right; font-variant-numeric: tabular-nums; letter-spacing: .03em; }
.tool-row .reset-btn {
  display: none;
}
#panel-reset {
  margin-top: 16px; padding: 10px; background: transparent;
  border: 1px solid rgba(255,255,255,.12); border-radius: 8px;
  color: rgba(255,255,255,.4); font-size: 11px; cursor: pointer;
  transition: all .2s; letter-spacing: .04em;
}
#panel-reset:hover { border-color: rgba(255,255,255,.25); color: rgba(255,255,255,.8); }
`

/**
 * nose_regions.json tools nesnesinden slider paneli oluşturur.
 * @param {Object} regions   - nose_regions.json içeriği
 * @param {Function} onChange - (toolName, value) => void
 * @param {Function} onReset  - () => void
 * @returns {{ panel: HTMLElement, getValues: () => Object, resetAll: () => void }}
 */
export function buildToolPanel(regions, onChange, onReset, onToolFocus) {
  const style = document.createElement('style')
  style.textContent = PANEL_STYLE
  document.head.appendChild(style)

  const panel = document.createElement('div')
  panel.id = 'tool-panel'

  const header = document.createElement('div')
  header.style.cssText = 'color:#fff;font-weight:700;font-size:.95rem;letter-spacing:.04em;padding-bottom:6px;border-bottom:1px solid #334;'
  header.textContent = 'Burun Araçları'
  panel.appendChild(header)

  const sliders = {}

  for (const [name, tool] of Object.entries(regions.tools)) {
    const row = document.createElement('div')
    row.className = 'tool-row'

    const label = document.createElement('label')
    label.textContent = tool.label

    const slider = document.createElement('input')
    slider.type = 'range'
    slider.min = tool.min
    slider.max = tool.max
    slider.step = tool.unit === 'deg' ? 0.5 : 0.1
    slider.value = 0

    const valDisplay = document.createElement('div')
    valDisplay.className = 'val'
    valDisplay.textContent = `0.0 ${tool.unit}`

    const resetBtn = document.createElement('button')
    resetBtn.className = 'reset-btn'
    resetBtn.textContent = 'sıfırla'
    resetBtn.addEventListener('click', () => {
      slider.value = 0
      valDisplay.textContent = `0.0 ${tool.unit}`
      onChange(name, 0)
    })

    slider.addEventListener('focus', () => onToolFocus?.(name, tool.view))
    slider.addEventListener('pointerdown', () => onToolFocus?.(name, tool.view))
    slider.addEventListener('input', () => {
      const val = parseFloat(slider.value)
      valDisplay.textContent = `${val.toFixed(1)} ${tool.unit}`
      onChange(name, val)
    })

    row.append(label, slider, valDisplay, resetBtn)
    panel.appendChild(row)
    sliders[name] = slider
  }

  const resetAll = document.createElement('button')
  resetAll.id = 'panel-reset'
  resetAll.textContent = 'Tümünü Sıfırla'
  resetAll.addEventListener('click', () => {
    for (const [name, sl] of Object.entries(sliders)) {
      sl.value = 0
      sl.dispatchEvent(new Event('input'))
    }
    onReset?.()
  })
  panel.appendChild(resetAll)

  document.body.appendChild(panel)

  return {
    panel,
    getValues: () => Object.fromEntries(
      Object.entries(sliders).map(([k, sl]) => [k, parseFloat(sl.value)])
    ),
    resetAll: () => resetAll.click(),
    setToolValue: (name, val) => {
      const sl = sliders[name]
      if (!sl) return
      sl.value = val
      sl.dispatchEvent(new Event('input'))
    },
  }
}
