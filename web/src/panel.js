const PANEL_STYLE = `
#tool-panel {
  position: fixed; top: 0; left: 0; height: 100vh;
  width: 220px; background: rgba(10,10,20,.85); color: #eee;
  font-family: system-ui, sans-serif; font-size: 13px;
  padding: 14px 12px; overflow-y: auto;
  display: flex; flex-direction: column; gap: 14px;
  backdrop-filter: blur(6px);
}
.tool-row { display: flex; flex-direction: column; gap: 4px; }
.tool-row label { font-weight: 600; color: #adf; }
.tool-row input[type=range] { width: 100%; accent-color: #5af; cursor: pointer; }
.tool-row .val { font-size: 11px; color: #8cf; text-align: right; }
.tool-row .reset-btn {
  align-self: flex-end; font-size: 10px; padding: 1px 7px;
  background: #333; border: 1px solid #555; border-radius: 3px;
  color: #ccc; cursor: pointer;
}
.tool-row .reset-btn:hover { background: #555; }
#panel-reset {
  margin-top: auto; padding: 7px; background: #1a3a6a;
  border: none; border-radius: 6px; color: #fff;
  font-size: 13px; cursor: pointer; font-weight: 600;
}
#panel-reset:hover { background: #2a5aaa; }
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
