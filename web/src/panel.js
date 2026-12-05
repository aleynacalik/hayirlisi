const PANEL_STYLE = `
#tool-panel {
  width: 100%; height: 100%;
  background: #fff; color: #1d1d1f;
  font-family: system-ui, -apple-system, sans-serif; font-size: 12px;
  padding: 14px 16px 16px; overflow-y: auto;
  display: flex; flex-direction: column; gap: 2px;
}
#tool-panel::-webkit-scrollbar { width: 4px; }
#tool-panel::-webkit-scrollbar-thumb { background: #d1d1d6; border-radius: 2px; }
.tool-row {
  display: flex; flex-direction: column; gap: 4px;
  padding: 10px 0; border-bottom: 1px solid #f2f2f7;
}
.tool-row:last-of-type { border-bottom: none; }
.tool-row label { font-weight: 500; color: #3a3a3c; font-size: .75rem; letter-spacing: .01em; }
.tool-row input[type=range] { width: 100%; accent-color: #1d1d1f; cursor: pointer; }
.tool-row .val { font-size: .68rem; color: #8e8e93; text-align: right; font-variant-numeric: tabular-nums; letter-spacing: .03em; }
.tool-row .reset-btn { display: none; }
#panel-header {
  font-weight: 600; font-size: .78rem; color: #8e8e93;
  letter-spacing: .04em; text-transform: uppercase;
  padding-bottom: 10px; border-bottom: 1px solid #e5e5ea;
  margin-bottom: 2px;
}
#panel-reset {
  margin-top: 14px; padding: 9px; background: transparent;
  border: 1px solid #e5e5ea; border-radius: 8px;
  color: #6e6e73; font-size: .72rem; cursor: pointer;
  transition: all .15s; letter-spacing: .02em;
}
#panel-reset:hover { border-color: #d1d1d6; color: #1d1d1f; background: #f2f2f7; }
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
  header.id = 'panel-header'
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

  const rightPanel = document.getElementById('right-panel')
  if (rightPanel) rightPanel.appendChild(panel)
  else document.body.appendChild(panel)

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
