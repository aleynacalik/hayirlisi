const SLOTS = [
  {
    id: 'front',
    label: 'Ön (0°)',
    hint: 'Kameraya düz bakın, nötr ifade',
    icon: '👤',
  },
  {
    id: 'right45',
    label: 'Sağ 45°',
    hint: 'Başı sağa 45° çevirin',
    icon: '↗',
  },
  {
    id: 'left45',
    label: 'Sol 45°',
    hint: 'Başı sola 45° çevirin',
    icon: '↖',
  },
]

const STYLE = `
#upload-screen {
  position: fixed; inset: 0; background: #0c0c14;
  display: flex; flex-direction: column;
  align-items: center; justify-content: center;
  gap: 32px; z-index: 100; font-family: system-ui, -apple-system, sans-serif;
}
#upload-screen h1 {
  color: #c8c8da; font-size: 1.25rem; font-weight: 400;
  letter-spacing: .06em; text-transform: uppercase;
}
#slot-row {
  display: flex; gap: 16px; flex-wrap: wrap; justify-content: center;
}
.slot-card {
  width: 172px; background: #111118; border: 1px dashed #252535;
  border-radius: 10px; padding: 18px 14px; display: flex;
  flex-direction: column; align-items: center; gap: 10px;
  cursor: pointer; transition: border-color .2s, background .2s;
}
.slot-card:hover, .slot-card.drag-over {
  border-color: #42425a; background: #161620;
}
.slot-card.filled { border-style: solid; border-color: #3a4a3a; background: #121a14; }
.slot-card .slot-icon { font-size: 2rem; opacity: .5; }
.slot-card .slot-label { color: #9898b8; font-weight: 500; font-size: .85rem; letter-spacing: .03em; }
.slot-card .slot-hint { color: #48485e; font-size: .72rem; text-align: center; line-height: 1.4; }
.slot-card .preview {
  width: 120px; height: 90px; object-fit: cover;
  border-radius: 6px; display: none; opacity: .92;
}
.slot-card.filled .preview { display: block; }
.slot-card.filled .slot-icon { display: none; }
.slot-warnings { width: 100%; display: flex; flex-direction: column; gap: 3px; }
.warn-item {
  font-size: .68rem; color: #a07840; background: rgba(160,120,60,.08);
  border-left: 2px solid #60482a; padding: 3px 7px; border-radius: 3px;
}
.warn-item.ok { color: #507a60; background: rgba(60,120,80,.08); border-color: #2a5a40; }
#reconstruct-btn {
  padding: 12px 42px; background: transparent; color: #6868888;
  border: 1px solid #252535; border-radius: 8px; font-size: .9rem;
  font-weight: 500; letter-spacing: .04em;
  cursor: pointer; opacity: .35; pointer-events: none; transition: all .2s;
  color: #686880;
}
#reconstruct-btn.ready { opacity: 1; pointer-events: auto; border-color: #38384e; color: #b8b8d0; }
#reconstruct-btn.ready:hover { background: rgba(255,255,255,.04); border-color: #50506a; color: #d8d8f0; }
#progress-overlay {
  position: fixed; inset: 0; background: rgba(8,8,14,.92);
  display: none; flex-direction: column;
  align-items: center; justify-content: center; gap: 20px; z-index: 200;
}
#progress-overlay.visible { display: flex; }
.spinner {
  width: 40px; height: 40px; border: 2px solid #1e1e2e;
  border-top-color: #6a7a8a; border-radius: 50%;
  animation: spin .9s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
#progress-step { color: #9898b0; font-size: .9rem; font-family: system-ui; letter-spacing: .03em; }
#progress-time { color: #484860; font-size: .78rem; font-family: 'SF Mono', monospace; }
#progress-warnings { color: #806040; font-size: .75rem; max-width: 340px; text-align: center; }
`

export function buildUploadScreen(onReady) {
  // onReady(formData, files) çağrılır, { model_url, anchors, seconds, warnings } döner

  const style = document.createElement('style')
  style.textContent = STYLE
  document.head.appendChild(style)

  const screen = document.createElement('div')
  screen.id = 'upload-screen'

  const title = document.createElement('h1')
  title.textContent = 'Fotoğraftan 3D Burun Simülasyonu'
  screen.appendChild(title)

  const slotRow = document.createElement('div')
  slotRow.id = 'slot-row'

  const fileMap = {}  // slotId -> File
  const cards = {}

  SLOTS.forEach(slot => {
    const card = document.createElement('div')
    card.className = 'slot-card'
    card.title = `${slot.label} fotoğrafı yükle`

    const icon = document.createElement('div')
    icon.className = 'slot-icon'
    icon.textContent = slot.icon

    const preview = document.createElement('img')
    preview.className = 'preview'
    preview.alt = slot.label

    const label = document.createElement('div')
    label.className = 'slot-label'
    label.textContent = slot.label

    const hint = document.createElement('div')
    hint.className = 'slot-hint'
    hint.textContent = slot.hint

    const warnings = document.createElement('div')
    warnings.className = 'slot-warnings'

    card.append(icon, preview, label, hint, warnings)

    // Gizli file input
    const input = document.createElement('input')
    input.type = 'file'
    input.accept = 'image/*,.heic,.heif'
    input.style.display = 'none'
    card.appendChild(input)

    // Tıklama
    card.addEventListener('click', () => input.click())

    // Drag & drop
    card.addEventListener('dragover', e => { e.preventDefault(); card.classList.add('drag-over') })
    card.addEventListener('dragleave', () => card.classList.remove('drag-over'))
    card.addEventListener('drop', e => {
      e.preventDefault()
      card.classList.remove('drag-over')
      const file = e.dataTransfer.files[0]
      if (file) handleFile(slot.id, file, preview, warnings, card)
    })

    input.addEventListener('change', () => {
      if (input.files[0]) handleFile(slot.id, input.files[0], preview, warnings, card)
    })

    slotRow.appendChild(card)
    cards[slot.id] = { card, warnings }
  })

  const btn = document.createElement('button')
  btn.id = 'reconstruct-btn'
  btn.textContent = '3D Model Oluştur'

  screen.append(slotRow, btn)
  document.body.appendChild(screen)

  // İlerleme overlay
  const overlay = document.createElement('div')
  overlay.id = 'progress-overlay'
  const spinner = document.createElement('div')
  spinner.className = 'spinner'
  const stepEl = document.createElement('div')
  stepEl.id = 'progress-step'
  const timeEl = document.createElement('div')
  timeEl.id = 'progress-time'
  const warnEl = document.createElement('div')
  warnEl.id = 'progress-warnings'
  overlay.append(spinner, stepEl, timeEl, warnEl)
  document.body.appendChild(overlay)

  // --- Yardımcılar ---
  function handleFile(slotId, file, preview, warningsEl, card) {
    fileMap[slotId] = file
    card.classList.add('filled')
    preview.src = URL.createObjectURL(file)
    warningsEl.innerHTML = ''
    updateBtn()
    checkSlot(slotId, file, warningsEl)
  }

  function updateBtn() {
    const allFilled = SLOTS.every(s => fileMap[s.id])
    btn.classList.toggle('ready', allFilled)
  }

  async function checkSlot(slotId, file, warningsEl) {
    try {
      const fd = new FormData()
      fd.append('image', file)
      fd.append('slot', slotId)
      const res = await fetch('/api/check', { method: 'POST', body: fd })
      if (!res.ok) return
      const data = await res.json()

      warningsEl.innerHTML = ''
      if (data.ok && data.warnings.length === 0) {
        addWarn(warningsEl, '✓ Fotoğraf uygun', true)
      }
      data.warnings.forEach(w => addWarn(warningsEl, w, false))

      // Yanlış yuvaya konulduysa uyar
      if (data.slot_detected && data.slot_detected !== slotId) {
        addWarn(warningsEl, `Bu fotoğraf "${labelOf(data.slot_detected)}" gibi görünüyor`, false)
      }
    } catch {
      // Sunucu henüz çalışmıyor; sessizce geç
    }
  }

  function addWarn(container, text, ok) {
    const el = document.createElement('div')
    el.className = ok ? 'warn-item ok' : 'warn-item'
    el.textContent = text
    container.appendChild(el)
  }

  function labelOf(id) {
    return SLOTS.find(s => s.id === id)?.label ?? id
  }

  // --- Reconstruct ---
  btn.addEventListener('click', async () => {
    btn.classList.remove('ready')
    overlay.classList.add('visible')
    stepEl.textContent = 'Fotoğraflar gönderiliyor…'
    timeEl.textContent = '0.0 sn'
    warnEl.textContent = ''

    const start = Date.now()
    const timer = setInterval(() => {
      timeEl.textContent = `${((Date.now() - start) / 1000).toFixed(1)} sn`
    }, 100)

    try {
      const fd = new FormData()
      SLOTS.forEach(s => fd.append(s.id, fileMap[s.id]))
      stepEl.textContent = 'Model oluşturuluyor…'

      const res = await fetch('/api/reconstruct', { method: 'POST', body: fd })
      clearInterval(timer)

      if (!res.ok) {
        const err = await res.text()
        throw new Error(err || `HTTP ${res.status}`)
      }

      const data = await res.json()
      overlay.classList.remove('visible')
      screen.remove()
      onReady(data)
    } catch (err) {
      clearInterval(timer)
      stepEl.textContent = '⚠ Hata'
      warnEl.textContent = err.message
      btn.classList.add('ready')
    }
  })

  return screen
}
