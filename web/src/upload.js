const REQUIRED_SLOTS = [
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

const OPTIONAL_SLOTS = [
  {
    id: 'right90',
    label: 'Sağ Yan (55–75°)',
    hint: 'İsteğe bağlı · kulak ve yan kafa (tam 90° değil)',
    icon: '→',
    optional: true,
  },
  {
    id: 'left90',
    label: 'Sol Yan (55–75°)',
    hint: 'İsteğe bağlı · kulak ve yan kafa (tam 90° değil)',
    icon: '←',
    optional: true,
  },
]

const ALL_SLOTS = [...REQUIRED_SLOTS, ...OPTIONAL_SLOTS]

const STYLE = `
#upload-screen {
  position: fixed; inset: 0; background: #000;
  display: flex; flex-direction: column;
  align-items: center; justify-content: center;
  gap: 24px; padding: 24px 16px; overflow-y: auto;
  z-index: 100; font-family: system-ui, -apple-system, sans-serif;
}
#upload-screen h1 {
  color: rgba(255,255,255,.85); font-size: 1.1rem; font-weight: 300;
  letter-spacing: .1em; text-transform: uppercase;
}
.slot-row {
  display: flex; gap: 12px; flex-wrap: wrap; justify-content: center;
}
.optional-heading {
  color: rgba(255,255,255,.35); font-size: .7rem; letter-spacing: .08em;
  text-transform: uppercase; margin-top: 2px;
}
.slot-card {
  position: relative;
  width: 168px; background: #111; border: 1px solid rgba(255,255,255,.1);
  border-radius: 12px; padding: 20px 14px; display: flex;
  flex-direction: column; align-items: center; gap: 10px;
  cursor: pointer; transition: all .2s;
}
.slot-card.optional {
  border-style: dashed; border-color: rgba(255,255,255,.12);
  padding: 14px 12px; width: 160px;
}
.slot-card.optional.filled { border-style: solid; }
.slot-clear {
  position: absolute; top: 6px; right: 6px;
  width: 20px; height: 20px; border-radius: 50%;
  border: 1px solid rgba(255,255,255,.2); background: rgba(0,0,0,.7);
  color: rgba(255,255,255,.7); font-size: .75rem; line-height: 1;
  display: none; align-items: center; justify-content: center;
  cursor: pointer; padding: 0;
}
.slot-clear:hover { background: rgba(255,255,255,.15); color: #fff; }
.slot-card.filled .slot-clear { display: flex; }
.slot-card:hover, .slot-card.drag-over {
  background: #1a1a1a; border-color: rgba(255,255,255,.25);
}
.slot-card.filled { border-color: rgba(255,255,255,.2); background: #141414; }
.slot-card .slot-icon { font-size: 1.8rem; opacity: .3; }
.slot-card .slot-label { color: rgba(255,255,255,.6); font-weight: 400; font-size: .82rem; letter-spacing: .04em; }
.slot-card .slot-hint { color: rgba(255,255,255,.25); font-size: .7rem; text-align: center; line-height: 1.5; }
.slot-card .preview {
  width: 118px; height: 88px; object-fit: cover;
  border-radius: 7px; display: none;
}
.slot-card.filled .preview { display: block; }
.slot-card.filled .slot-icon { display: none; }
.slot-warnings { width: 100%; display: flex; flex-direction: column; gap: 3px; }
.warn-item {
  font-size: .66rem; color: rgba(255,200,100,.6);
  padding: 3px 0; border-radius: 3px;
}
.warn-item.ok { color: rgba(100,200,130,.5); }
#reconstruct-btn {
  padding: 12px 44px; background: transparent;
  border: 1px solid rgba(255,255,255,.15); border-radius: 980px;
  font-size: .82rem; font-weight: 400; letter-spacing: .06em;
  cursor: pointer; opacity: .3; pointer-events: none; transition: all .25s;
  color: rgba(255,255,255,.5); text-transform: uppercase;
}
#reconstruct-btn.ready { opacity: 1; pointer-events: auto; border-color: rgba(255,255,255,.3); color: rgba(255,255,255,.85); }
#reconstruct-btn.ready:hover { background: rgba(255,255,255,.07); border-color: rgba(255,255,255,.5); color: #fff; }
#pose-warning {
  min-height: 1em; color: rgba(255,180,80,.7); font-size: .72rem;
  letter-spacing: .03em; text-align: center; max-width: 360px;
}
#progress-overlay {
  position: fixed; inset: 0; background: rgba(0,0,0,.92);
  display: none; flex-direction: column;
  align-items: center; justify-content: center; gap: 20px; z-index: 200;
}
#progress-overlay.visible { display: flex; }
.spinner {
  width: 32px; height: 32px; border: 1.5px solid rgba(255,255,255,.1);
  border-top-color: rgba(255,255,255,.6); border-radius: 50%;
  animation: spin .8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
#progress-step { color: rgba(255,255,255,.5); font-size: .82rem; font-family: system-ui; letter-spacing: .05em; }
#progress-time { color: rgba(255,255,255,.25); font-size: .72rem; font-family: system-ui; }
#progress-warnings { color: rgba(255,180,80,.5); font-size: .72rem; max-width: 320px; text-align: center; }
#progress-close {
  display: none; padding: 9px 28px; background: transparent;
  border: 1px solid rgba(255,255,255,.3); border-radius: 980px;
  color: rgba(255,255,255,.85); font-size: .78rem; letter-spacing: .05em;
  cursor: pointer; transition: all .2s; text-transform: uppercase;
}
#progress-close:hover { background: rgba(255,255,255,.08); border-color: rgba(255,255,255,.55); color: #fff; }
`

// Her yuva için kabul edilen baş açısı (yaw, derece).
// Sunucu ideal aralığı daha dar tutar (ön ±12°, çapraz 25-65°); burada hafif sınır
// sapmalarına uyarı ile izin verilir, çok yanlış açı (ör. ön yuvada yan yüz, ters çapraz)
// kesinlikle engellenir.
const ALLOWED_YAW = {
  front:   [-20, 20],
  right45: [15, 75],
  left45:  [-75, -15],
  right90: [40, 115],
  left90:  [-115, -40],
}

function isAngleAcceptable(slotId, data) {
  if (!data?.ok) return false
  if (typeof data.yaw === 'number' && Number.isFinite(data.yaw)) {
    const range = ALLOWED_YAW[slotId]
    if (range) return data.yaw >= range[0] && data.yaw <= range[1]
  }
  return data.slot_detected === slotId
}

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
  slotRow.className = 'slot-row'

  const optHeading = document.createElement('div')
  optHeading.className = 'optional-heading'
  optHeading.textContent = 'İsteğe bağlı yan açı (55–75°, kulak ve yan kafa için)'

  const optRow = document.createElement('div')
  optRow.id = 'optional-slot-row'
  optRow.className = 'slot-row'

  const fileMap = {}       // slotId -> File
  const stateMap = {}      // slotId -> 'pending' | 'ok' | 'invalid' | 'offline'
  const reasonMap = {}     // slotId -> 'wrong' | 'noface' | 'error' | null
  const checkSeq = {}      // slotId -> son istek numarası (eski yanıtları yoksay)
  const cards = {}

  function createSlotCard(slot) {
    const card = document.createElement('div')
    card.className = slot.optional ? 'slot-card optional' : 'slot-card'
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

    if (slot.optional) {
      const clearBtn = document.createElement('button')
      clearBtn.type = 'button'
      clearBtn.className = 'slot-clear'
      clearBtn.title = 'Fotoğrafı kaldır'
      clearBtn.textContent = '×'
      clearBtn.addEventListener('click', e => {
        e.stopPropagation()
        clearSlot(slot.id, preview, warnings, card)
      })
      card.appendChild(clearBtn)
    }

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
      input.value = ''
    })

    cards[slot.id] = { card, warnings }
    return card
  }

  REQUIRED_SLOTS.forEach(slot => slotRow.appendChild(createSlotCard(slot)))
  OPTIONAL_SLOTS.forEach(slot => optRow.appendChild(createSlotCard(slot)))

  const btn = document.createElement('button')
  btn.id = 'reconstruct-btn'
  btn.textContent = '3D Model Oluştur'

  const poseWarning = document.createElement('div')
  poseWarning.id = 'pose-warning'

  screen.append(slotRow, optHeading, optRow, btn, poseWarning)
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
  const closeBtn = document.createElement('button')
  closeBtn.id = 'progress-close'
  closeBtn.type = 'button'
  closeBtn.textContent = 'Geri Dön'
  closeBtn.addEventListener('click', () => {
    overlay.classList.remove('visible')
    updateBtn()
  })
  overlay.append(spinner, stepEl, timeEl, warnEl, closeBtn)
  document.body.appendChild(overlay)

  // --- Yardımcılar ---
  function handleFile(slotId, file, preview, warningsEl, card) {
    fileMap[slotId] = file
    stateMap[slotId] = 'pending'
    reasonMap[slotId] = null
    const seq = (checkSeq[slotId] ?? 0) + 1
    checkSeq[slotId] = seq
    card.classList.add('filled')
    preview.src = URL.createObjectURL(file)
    warningsEl.innerHTML = ''
    updateBtn()
    checkSlot(slotId, file, warningsEl, seq)
  }

  function clearSlot(slotId, preview, warningsEl, card) {
    delete fileMap[slotId]
    delete stateMap[slotId]
    delete reasonMap[slotId]
    checkSeq[slotId] = (checkSeq[slotId] ?? 0) + 1
    card.classList.remove('filled')
    preview.removeAttribute('src')
    warningsEl.innerHTML = ''
    updateBtn()
  }

  function updateBtn() {
    const reqFilled = REQUIRED_SLOTS.every(s => fileMap[s.id])
    if (!reqFilled) {
      btn.classList.remove('ready')
      poseWarning.textContent = ''
      return
    }
    const filledSlots = ALL_SLOTS.filter(s => fileMap[s.id])
    if (filledSlots.some(s => stateMap[s.id] === 'pending')) {
      btn.classList.remove('ready')
      poseWarning.textContent = 'Fotoğraflar kontrol ediliyor…'
      return
    }
    // Yalnız zorunlu 3 yuva butonu kilitleyebilir; isteğe bağlı yan kartlar asla kilitlemez.
    const wrong = REQUIRED_SLOTS.filter(s => stateMap[s.id] === 'invalid' && reasonMap[s.id] === 'wrong')
    const bad = REQUIRED_SLOTS.filter(s => stateMap[s.id] === 'invalid' && reasonMap[s.id] !== 'wrong')
    if (wrong.length || bad.length) {
      btn.classList.remove('ready')
      const parts = []
      if (wrong.length) {
        parts.push('Yanlış açı: ' + wrong.map(s => s.label).join(', '))
      }
      if (bad.length) {
        parts.push('Geçersiz fotoğraf: ' + bad.map(s => s.label).join(', '))
      }
      poseWarning.textContent = parts.join(' · ') + ' — doğru açıdan fotoğraf yükleyin.'
      return
    }
    btn.classList.add('ready')
    const skippedOpt = OPTIONAL_SLOTS.filter(s => fileMap[s.id] && stateMap[s.id] === 'invalid')
    if (skippedOpt.length) {
      poseWarning.textContent =
        'Atlanacak isteğe bağlı fotoğraf: ' + skippedOpt.map(s => s.label).join(', ') +
        ' — 3 zorunlu fotoğrafla devam edebilirsiniz.'
    } else if (filledSlots.some(s => stateMap[s.id] === 'offline')) {
      poseWarning.textContent = 'Sunucu kontrolü yapılamadı, devam edebilirsiniz.'
    } else {
      poseWarning.textContent = ''
    }
  }

  async function checkSlot(slotId, file, warningsEl, seq) {
    try {
      const fd = new FormData()
      fd.append('image', file)
      fd.append('slot', slotId)
      const res = await fetch('/api/check', { method: 'POST', body: fd })
      if (checkSeq[slotId] !== seq) return

      if (!res.ok) {
        const msg = await _parseError(res)
        stateMap[slotId] = 'invalid'
        reasonMap[slotId] = 'error'
        warningsEl.innerHTML = ''
        addWarn(warningsEl, msg, false)
        updateBtn()
        return
      }

      const data = await res.json()
      if (checkSeq[slotId] !== seq) return

      const accepted = isAngleAcceptable(slotId, data)
      stateMap[slotId] = accepted ? 'ok' : 'invalid'
      reasonMap[slotId] = accepted ? null : (data.ok ? 'wrong' : 'noface')

      warningsEl.innerHTML = ''
      const isOptional = OPTIONAL_SLOTS.some(s => s.id === slotId)
      const rawWarnings = Array.isArray(data.warnings) ? data.warnings : []
      // İsteğe bağlı yan kartta 40°-65° arası fotoğraf sunucuda "çapraz gibi görünüyor"
      // uyarısı üretir; kabul edilen yan açıda bu yanıltıcı yuva uyarısını gizle.
      const serverWarnings = (isOptional && accepted)
        ? rawWarnings.filter(w => !w.includes('gibi görünüyor') && !w.includes('beklenen pozlardan farklı'))
        : rawWarnings

      if (data.ok && accepted && serverWarnings.length === 0) {
        const deg = typeof data.yaw === 'number' ? ` (${Math.abs(data.yaw).toFixed(0)}°)` : ''
        addWarn(warningsEl, `Fotoğraf uygun${deg}`, true)
      }
      serverWarnings.forEach(w => addWarn(warningsEl, w, false))

      if (!data.ok && isOptional) {
        addWarn(warningsEl, 'Tam 90° algılanmaz; 55–75° deneyin ya da olmadan devam edin', false)
      } else if (data.ok && !accepted) {
        const extra = data.slot_detected && data.slot_detected !== slotId
          ? `Bu fotoğraf "${labelOf(data.slot_detected)}" gibi görünüyor`
          : `Baş açısı bu alan için çok farklı (${typeof data.yaw === 'number' ? `${data.yaw.toFixed(0)}°` : 'belirsiz'})`
        if (!serverWarnings.some(w => w.includes('gibi görünüyor'))) {
          addWarn(warningsEl, extra, false)
        }
      }
      updateBtn()
    } catch {
      if (checkSeq[slotId] !== seq) return
      // Sunucu henüz çalışmıyor; kontrolü kilitleme
      stateMap[slotId] = 'offline'
      reasonMap[slotId] = null
      updateBtn()
    }
  }

  async function _parseError(res) {
    try {
      const data = await res.json()
      if (data?.detail) return data.detail
    } catch { /* metin döndü */ }
    try {
      const text = await res.text()
      if (text) return text
    } catch { /* boş */ }
    return `Sunucu hatası (${res.status})`
  }

  function addWarn(container, text, ok) {
    const el = document.createElement('div')
    el.className = ok ? 'warn-item ok' : 'warn-item'
    el.textContent = text
    container.appendChild(el)
  }

  function labelOf(id) {
    return ALL_SLOTS.find(s => s.id === id)?.label ?? id
  }

  // --- Reconstruct ---
  btn.addEventListener('click', async () => {
    btn.classList.remove('ready')
    overlay.classList.add('visible')
    spinner.style.display = ''
    closeBtn.style.display = 'none'
    stepEl.textContent = 'Fotoğraflar gönderiliyor…'
    timeEl.textContent = '0.0 sn'
    warnEl.textContent = ''

    const start = Date.now()
    const timer = setInterval(() => {
      timeEl.textContent = `${((Date.now() - start) / 1000).toFixed(1)} sn`
    }, 100)

    try {
      const fd = new FormData()
      REQUIRED_SLOTS.forEach(s => fd.append(s.id, fileMap[s.id]))
      OPTIONAL_SLOTS.forEach(s => {
        if (fileMap[s.id] && stateMap[s.id] !== 'invalid') {
          fd.append(s.id, fileMap[s.id])
        }
      })
      stepEl.textContent = 'Model oluşturuluyor…'

      const res = await fetch('/api/reconstruct', { method: 'POST', body: fd })
      clearInterval(timer)

      if (!res.ok) {
        const msg = await _parseError(res)
        throw new Error(msg)
      }

      const data = await res.json()
      overlay.classList.remove('visible')
      screen.remove()
      onReady(data)
    } catch (err) {
      clearInterval(timer)
      spinner.style.display = 'none'
      stepEl.textContent = '⚠ Hata'
      warnEl.textContent = err.message || 'Model oluşturulamadı'
      closeBtn.style.display = 'inline-block'
    }
  })

  return screen
}
