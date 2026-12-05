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
  padding: 9px 0; border-bottom: 1px solid #f2f2f7;
  position: relative;
}
.tool-row:last-of-type { border-bottom: none; }
.tool-row .label-row {
  display: flex; justify-content: space-between; align-items: baseline; gap: 6px;
}
.tool-row label {
  font-weight: 500; color: #3a3a3c; font-size: .75rem;
  letter-spacing: .01em; cursor: help;
}
.tool-row .info {
  color: #c7c7cc; font-size: .72rem; cursor: help;
  position: relative;
  transition: color .15s;
  display: inline-flex; align-items: center; justify-content: center;
  width: 16px; height: 16px; border-radius: 50%;
  border: 1px solid #d1d1d6;
  user-select: none;
}
.tool-row .info:hover { color: #1d1d1f; border-color: #8e8e93; }
.tool-row .info .info-tip {
  display: none;
  position: absolute;
  right: -4px; bottom: calc(100% + 8px);
  background: #1d1d1f; color: #fff;
  padding: 8px 10px; border-radius: 7px;
  font-size: .68rem; font-weight: 400;
  white-space: normal; width: 210px;
  line-height: 1.45; letter-spacing: 0;
  z-index: 50; text-transform: none; text-align: left;
  pointer-events: none;
  box-shadow: 0 2px 8px rgba(0,0,0,.18);
}
.tool-row .info .info-tip::after {
  content: ''; position: absolute;
  right: 8px; top: 100%;
  border: 5px solid transparent;
  border-top-color: #1d1d1f;
}
.tool-row .info .info-tip .range {
  display: block; margin-top: 5px; color: #a1a1a6;
  font-variant-numeric: tabular-nums; letter-spacing: .02em;
  padding-top: 5px; border-top: 1px solid #3a3a3c;
}
.tool-row .info:hover .info-tip { display: block; }
.tool-row input[type=range] { width: 100%; accent-color: #1d1d1f; cursor: pointer; }
.tool-row .val {
  font-size: .68rem; color: #8e8e93; text-align: right;
  font-variant-numeric: tabular-nums; letter-spacing: .03em;
}
.tool-row .reset-btn { display: none; }
.panel-section {
  font-weight: 600; font-size: .68rem; color: #8e8e93;
  letter-spacing: .08em; text-transform: uppercase;
  padding: 14px 0 6px;
}
.panel-section:first-of-type { padding-top: 4px; }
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
.panel-hint {
  margin-top: 10px; padding: 8px 10px; background: #f2f2f7; border-radius: 7px;
  font-size: .65rem; color: #8e8e93; letter-spacing: .02em; line-height: 1.5;
}
.panel-hint kbd {
  display: inline-block; padding: 1px 5px; margin: 0 1px;
  background: #fff; border: 1px solid #d1d1d6; border-radius: 4px;
  font-family: ui-monospace, Menlo, monospace; font-size: .62rem; color: #3a3a3c;
}
`

const BASIC_TOOLS = new Set([
  'dorsum', 'tip_projection', 'tip_rotation', 'tip_width', 'alar_base', 'dorsum_width',
])

const TOOL_HINTS = {
  dorsum:         'Burun sırtını öne/arkaya kaydırır. + öne çıkar, − basık',
  tip_projection: 'Burun ucunu öne/arkaya iter. + çıkık, − basık',
  tip_rotation:   'Burun ucunu yukarı/aşağı döndürür. + kalkık, − düşük',
  tip_width:      'Burun ucunun yatay genişliği. + geniş, − dar',
  alar_base:      'Burun kanadı tabanı genişliği. + geniş, − dar',
  dorsum_width:   'Burun sırtı yatay genişliği. + geniş, − dar',
  radix:          'Burun kökü (göz hizası) derinliği. + öne, − içeri',
  length:         'Burnun toplam uzunluğu. + uzun, − kısa',
  columella:      'Burun kolumellası (uç altı). + aşağı, − yukarı',
  alar_flare:     'Kanatların dışarı açılması. + açık, − toplu',
  deviation:      'Burnu yana kaydırır (sağ/sol asimetri). + sağa, − sola',
  supratip:       'Uç üstü çukurluğu. + çukur, − dolgun',
}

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
  const displays = {}

  const basicSection = document.createElement('div')
  basicSection.className = 'panel-section'
  basicSection.textContent = 'Temel'
  panel.appendChild(basicSection)

  let extraAdded = false

  for (const [name, tool] of Object.entries(regions.tools)) {
    if (!BASIC_TOOLS.has(name) && !extraAdded) {
      const extraSection = document.createElement('div')
      extraSection.className = 'panel-section'
      extraSection.textContent = 'Ek Araçlar'
      panel.appendChild(extraSection)
      extraAdded = true
    }

    const row = document.createElement('div')
    row.className = 'tool-row'

    const labelRow = document.createElement('div')
    labelRow.className = 'label-row'

    const unitLabel = tool.unit === 'deg' ? 'derece' : 'mm'
    const hint = TOOL_HINTS[name] ?? `${tool.label} ayarlar`
    const rangeText = `Aralık: ${tool.min} … ${tool.max} ${unitLabel}`

    const label = document.createElement('label')
    label.textContent = tool.label

    const info = document.createElement('span')
    info.className = 'info'
    info.textContent = 'i'

    const tip = document.createElement('span')
    tip.className = 'info-tip'
    const tipText = document.createElement('span')
    tipText.textContent = hint
    const tipRange = document.createElement('span')
    tipRange.className = 'range'
    tipRange.textContent = rangeText
    tip.append(tipText, tipRange)
    info.appendChild(tip)

    labelRow.append(label, info)

    const slider = document.createElement('input')
    slider.type = 'range'
    slider.min = tool.min
    slider.max = tool.max
    slider.step = tool.unit === 'deg' ? 0.5 : 0.1
    slider.value = 0
    slider.title = `${tool.label} (${tool.min} … ${tool.max} ${unitLabel})`

    const unitSuffix = tool.unit === 'deg' ? '°' : ' mm'
    const valDisplay = document.createElement('div')
    valDisplay.className = 'val'
    valDisplay.textContent = `0.0${unitSuffix}`

    slider.addEventListener('focus', () => onToolFocus?.(name, tool.view))
    slider.addEventListener('pointerdown', () => onToolFocus?.(name, tool.view))
    slider.addEventListener('input', () => {
      const val = parseFloat(slider.value)
      valDisplay.textContent = `${val.toFixed(1)}${unitSuffix}`
      onChange(name, val)
    })

    row.append(labelRow, slider, valDisplay)
    panel.appendChild(row)
    sliders[name] = slider
    displays[name] = { el: valDisplay, suffix: unitSuffix }
  }

  const resetAll = document.createElement('button')
  resetAll.id = 'panel-reset'
  resetAll.textContent = 'Tümünü Sıfırla'
  resetAll.addEventListener('click', () => {
    for (const [name, sl] of Object.entries(sliders)) {
      sl.value = 0
      const d = displays[name]
      if (d) d.el.textContent = `0.0${d.suffix}`
    }
    onReset?.()
  })
  panel.appendChild(resetAll)

  const shortcutHint = document.createElement('div')
  shortcutHint.className = 'panel-hint'
  shortcutHint.innerHTML = `<kbd>⌘Z</kbd> geri al · <kbd>i</kbd> üzerine gel: ne işe yarar`
  panel.appendChild(shortcutHint)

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
      const d = displays[name]
      if (d) d.el.textContent = `${Number(val).toFixed(1)}${d.suffix}`
    },
  }
}
