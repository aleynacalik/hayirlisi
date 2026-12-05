const PANEL_STYLE = `
#tool-panel {
  position: fixed; top: 0; right: 0; height: 100vh;
  width: 230px; background: rgba(14,14,20,0.96); color: #d8d8e8;
  font-family: system-ui, -apple-system, sans-serif; font-size: 12.5px;
  padding: 18px 14px 14px; overflow-y: auto;
  display: flex; flex-direction: column; gap: 16px;
  border-left: 1px solid #1e1e2e;
}
.tool-row { display: flex; flex-direction: column; gap: 5px; }
.tool-row label { font-weight: 500; color: #b8b8cc; font-size: 11.5px; letter-spacing: .02em; }
.tool-row input[type=range] {
  width: 100%; accent-color: #6a9ab8; cursor: pointer;
  height: 3px;
}
.tool-row .val { font-size: 10.5px; color: #6868848; text-align: right; color: #72728a; font-variant-numeric: tabular-nums; }
.tool-row .reset-btn {
  align-self: flex-end; font-size: 10px; padding: 2px 8px;
  background: transparent; border: 1px solid #2a2a3a; border-radius: 4px;
  color: #60607a; cursor: pointer; transition: all .15s;
}
.tool-row .reset-btn:hover { border-color: #4a4a65; color: #9898b8; }
#panel-reset {
  margin-top: auto; padding: 9px; background: transparent;
  border: 1px solid #2a2a3a; border-radius: 7px; color: #8888a8;
  font-size: 12px; cursor: pointer; transition: all .15s; letter-spacing: .02em;
}
#panel-reset:hover { border-color: #4a4a65; color: #c8c8e0; background: rgba(255,255,255,.03); }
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
