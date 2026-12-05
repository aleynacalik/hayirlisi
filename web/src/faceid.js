// Face ID tarzı dairesel rehberli kamera taraması.
// Ön kamerayı açar, kullanıcı başını yavaşça sağa-sola çevirdikçe /api/check ile
// baş açısını (yaw) okuyup Ön, Sağ Çapraz ve Sol Çapraz karelerini otomatik yakalar.

const FACEID_STYLE = `
#faceid-panel {
  display: none; flex-direction: column; align-items: center; gap: 18px;
  max-width: 440px; width: 100%;
}
#faceid-panel.active { display: flex; }
.fid-stage {
  position: relative; width: 296px; height: 296px;
  display: flex; align-items: center; justify-content: center;
}
.fid-ring {
  position: absolute; inset: 0; width: 100%; height: 100%;
  pointer-events: none;
}
.fid-tick {
  stroke: rgba(255,255,255,.16); stroke-width: 3; stroke-linecap: round;
  transition: stroke .22s, stroke-width .22s;
}
.fid-tick.active { stroke: rgba(255,255,255,.72); stroke-width: 3.5; }
.fid-tick.done   { stroke: #34c759; stroke-width: 3.5; }
.fid-video-wrap {
  width: 238px; height: 238px; border-radius: 50%; overflow: hidden;
  background: #111; border: 1.5px solid rgba(255,255,255,.12);
  position: relative;
}
.fid-video {
  width: 100%; height: 100%; object-fit: cover;
  transform: scaleX(-1);
}
.fid-yaw-pill {
  position: absolute; bottom: 10px; left: 50%; transform: translateX(-50%);
  background: rgba(0,0,0,.68); color: rgba(255,255,255,.8);
  padding: 2px 10px; border-radius: 12px; font-size: .68rem;
  font-variant-numeric: tabular-nums; pointer-events: none;
  border: 1px solid rgba(255,255,255,.12); white-space: nowrap;
}
.fid-prompt {
  color: rgba(255,255,255,.9); font-size: .92rem; font-weight: 400;
  text-align: center; min-height: 1.4em; letter-spacing: .01em;
}
.fid-sub {
  color: rgba(255,255,255,.45); font-size: .74rem; text-align: center;
  min-height: 1.2em; margin-top: -10px;
}
.fid-chips {
  display: flex; gap: 10px; justify-content: center; flex-wrap: wrap;
}
.fid-chip {
  display: flex; align-items: center; gap: 6px;
  padding: 5px 12px; border-radius: 980px; font-size: .72rem;
  background: #141414; border: 1px solid rgba(255,255,255,.12);
  color: rgba(255,255,255,.5); transition: all .2s;
}
.fid-chip.done {
  border-color: rgba(52,199,89,.55); color: #7ee29a;
  background: rgba(52,199,89,.1);
}
.fid-chip img {
  width: 22px; height: 22px; border-radius: 50%; object-fit: cover;
  display: none;
}
.fid-chip.done img { display: block; }
.fid-actions {
  display: flex; gap: 10px; flex-wrap: wrap; justify-content: center;
}
.fid-btn {
  padding: 8px 18px; border-radius: 980px; font-size: .74rem;
  background: transparent; border: 1px solid rgba(255,255,255,.2);
  color: rgba(255,255,255,.78); cursor: pointer; transition: all .2s;
  letter-spacing: .03em;
}
.fid-btn:hover { background: rgba(255,255,255,.08); border-color: rgba(255,255,255,.45); color: #fff; }
.fid-btn:disabled { opacity: .35; pointer-events: none; }
.fid-cam-select {
  display: none; padding: 6px 12px; border-radius: 980px; font-size: .72rem;
  background: #141414; border: 1px solid rgba(255,255,255,.2);
  color: rgba(255,255,255,.82); cursor: pointer; max-width: 240px;
}
.fid-cam-select.visible { display: inline-block; }
`

const TOTAL_TICKS = 48

// Her hedef için halka tik aralığı (0 = üst, saat yönünde artar) ve otomatik yakalama yaw aralığı.
// Aynalı kamera görüntüsünde burun ekranın SOLUNA dönünce sağ yanak (yaw > 0, right45),
// ekranın SAĞINA dönünce sol yanak (yaw < 0, left45) görünür; tikler bakış yönüyle eşleşir.
const TARGETS = [
  { id: 'front',   label: 'Ön (0°)',    minYaw: -15, maxYaw: 15,  ticks: [...range(42, 48), ...range(0, 6)] },
  { id: 'right45', label: 'Sağ Çapraz', minYaw: 20,  maxYaw: 70,  ticks: range(25, 41) },
  { id: 'left45',  label: 'Sol Çapraz', minYaw: -70, maxYaw: -20, ticks: range(7, 23) },
]

function range(start, end) {
  const out = []
  for (let i = start; i < end; i++) out.push(i)
  return out
}

export function buildFaceIdCapture({ onCapture, onResetAll }) {
  const style = document.createElement('style')
  style.textContent = FACEID_STYLE
  document.head.appendChild(style)

  const panel = document.createElement('div')
  panel.id = 'faceid-panel'

  // Dairesel sahne + Face ID SVG halkası
  const stage = document.createElement('div')
  stage.className = 'fid-stage'

  const svgNS = 'http://www.w3.org/2000/svg'
  const svg = document.createElementNS(svgNS, 'svg')
  svg.setAttribute('viewBox', '0 0 300 300')
  svg.setAttribute('class', 'fid-ring')

  const tickEls = []
  for (let i = 0; i < TOTAL_TICKS; i++) {
    const angle = (i / TOTAL_TICKS) * Math.PI * 2 - Math.PI / 2
    const r1 = 131
    const r2 = 144
    const line = document.createElementNS(svgNS, 'line')
    line.setAttribute('x1', (150 + r1 * Math.cos(angle)).toFixed(1))
    line.setAttribute('y1', (150 + r1 * Math.sin(angle)).toFixed(1))
    line.setAttribute('x2', (150 + r2 * Math.cos(angle)).toFixed(1))
    line.setAttribute('y2', (150 + r2 * Math.sin(angle)).toFixed(1))
    line.setAttribute('class', 'fid-tick')
    svg.appendChild(line)
    tickEls.push(line)
  }

  const videoWrap = document.createElement('div')
  videoWrap.className = 'fid-video-wrap'
  const video = document.createElement('video')
  video.className = 'fid-video'
  video.autoplay = true
  video.playsInline = true
  video.muted = true
  const yawPill = document.createElement('div')
  yawPill.className = 'fid-yaw-pill'
  yawPill.textContent = 'Kamera hazırlanıyor…'
  videoWrap.append(video, yawPill)

  stage.append(svg, videoWrap)

  const promptEl = document.createElement('div')
  promptEl.className = 'fid-prompt'
  promptEl.textContent = 'Yüzünüzü dairenin ortasına yerleştirin'

  const subEl = document.createElement('div')
  subEl.className = 'fid-sub'
  subEl.textContent = 'Başınızı yavaşça sağa ve sola çevirdikçe halkalar yeşile döner'

  // Durum çipleri
  const chipsRow = document.createElement('div')
  chipsRow.className = 'fid-chips'
  const chipEls = {}
  for (const t of TARGETS) {
    const chip = document.createElement('div')
    chip.className = 'fid-chip'
    const thumb = document.createElement('img')
    thumb.alt = t.label
    const txt = document.createElement('span')
    txt.textContent = t.label
    chip.append(thumb, txt)
    chipsRow.appendChild(chip)
    chipEls[t.id] = { chip, thumb }
  }

  // Yardımcı butonlar (kamera seçici + manuel çek + sıfırla)
  const actions = document.createElement('div')
  actions.className = 'fid-actions'
  const camSelect = document.createElement('select')
  camSelect.className = 'fid-cam-select'
  camSelect.title = 'Kamera seç'
  const manualBtn = document.createElement('button')
  manualBtn.type = 'button'
  manualBtn.className = 'fid-btn'
  manualBtn.textContent = 'Bu Açıyı Şimdi Yakala'
  const resetBtn = document.createElement('button')
  resetBtn.type = 'button'
  resetBtn.className = 'fid-btn'
  resetBtn.textContent = 'Taramayı Sıfırla'
  actions.append(camSelect, manualBtn, resetBtn)

  panel.append(stage, promptEl, subEl, chipsRow, actions)

  // --- Durum ---
  let stream = null
  let timer = null
  let checking = false
  let active = false
  const captured = {}     // slotId -> true
  const blurRetries = {}  // slotId -> count

  const probeCanvas = document.createElement('canvas')
  const fullCanvas  = document.createElement('canvas')

  function updateRing(currentYaw = null) {
    for (let i = 0; i < TOTAL_TICKS; i++) {
      tickEls[i].setAttribute('class', 'fid-tick')
    }
    for (const t of TARGETS) {
      const isDone = Boolean(captured[t.id])
      const isHit = !isDone && typeof currentYaw === 'number' &&
        currentYaw >= t.minYaw && currentYaw <= t.maxYaw
      const cls = isDone ? 'fid-tick done' : (isHit ? 'fid-tick active' : 'fid-tick')
      for (const idx of t.ticks) {
        tickEls[idx].setAttribute('class', cls)
      }
    }
  }

  function nextMissing() {
    return TARGETS.find(t => !captured[t.id]) ?? null
  }

  function updatePrompt() {
    const missing = TARGETS.filter(t => !captured[t.id])
    if (missing.length === 0) {
      promptEl.textContent = '✓ Tüm açılar yakalandı'
      subEl.textContent = 'Aşağıdaki "3D Model Oluştur" butonuna basabilirsiniz'
      manualBtn.disabled = true
      return
    }
    manualBtn.disabled = !stream
    if (!captured.front) {
      promptEl.textContent = 'Kameraya düz bakın (Ön)'
      subEl.textContent = 'Nötr ifade, başınız dik olsun'
    } else if (!captured.right45 && !captured.left45) {
      promptEl.textContent = 'Başınızı yavaşça bir yana çevirin (~45°)'
      subEl.textContent = 'Hangi yana dönerseniz o dilim otomatik yeşile döner'
    } else {
      promptEl.textContent = 'Harika! Şimdi diğer yana yavaşça çevirin (~45°)'
      subEl.textContent = 'Kalan açı: ' + missing[0].label
    }
  }

  function captureCanvasBlob(canvas, maxSide, quality) {
    return new Promise(resolve => {
      const vw = video.videoWidth
      const vh = video.videoHeight
      if (!vw || !vh) { resolve(null); return }
      const scale = maxSide ? Math.min(1, maxSide / Math.max(vw, vh)) : 1
      canvas.width  = Math.max(1, Math.round(vw * scale))
      canvas.height = Math.max(1, Math.round(vh * scale))
      const ctx = canvas.getContext('2d')
      // Aynasız gerçek kamera görüntüsünü çiz (sunucu yaw işaretiyle %100 uyumlu)
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
      canvas.toBlob(blob => resolve(blob), 'image/jpeg', quality)
    })
  }

  async function saveSlotFrame(slotId, checkData = null) {
    const blob = await captureCanvasBlob(fullCanvas, 1600, 0.92)
    if (!blob) return
    const file = new File([blob], `${slotId}.jpg`, { type: 'image/jpeg' })
    captured[slotId] = true
    const c = chipEls[slotId]
    if (c) {
      c.chip.classList.add('done')
      c.thumb.src = URL.createObjectURL(blob)
    }
    updateRing()
    updatePrompt()
    onCapture(slotId, file, checkData)

    if (TARGETS.every(t => captured[t.id])) {
      stopPolling()
      yawPill.textContent = 'Tarama tamamlandı'
    }
  }

  async function pollFrame() {
    if (!active || checking || !stream || video.readyState < 2) return
    const target = nextMissing()
    if (!target) { stopPolling(); return }

    checking = true
    try {
      const probe = await captureCanvasBlob(probeCanvas, 640, 0.8)
      if (!probe || !active) return

      const fd = new FormData()
      fd.append('image', probe, 'probe.jpg')
      fd.append('slot', target.id)
      const res = await fetch('/api/check', { method: 'POST', body: fd })
      if (!active) return
      if (!res.ok) {
        yawPill.textContent = res.status >= 500
          ? 'Sunucu bağlı değil — manuel yakala'
          : `Kontrol hatası (${res.status})`
        return
      }

      const data = await res.json()
      if (!active) return

      if (!data.ok || typeof data.yaw !== 'number') {
        yawPill.textContent = 'Yüz aranıyor…'
        updateRing(null)
        return
      }

      const yaw = data.yaw
      const isMock = Array.isArray(data.warnings) && data.warnings.some(w => w.includes('Sahte'))
      yawPill.textContent = isMock ? 'Önizleme modu (manuel yakala)' : `Açı: ${yaw.toFixed(0)}°`
      updateRing(yaw)

      if (isMock) return

      // Hangi eksik hedef aralığına girdiyse onu yakala (kullanıcı önce sağa ya da sola dönebilir)
      const matched = TARGETS.find(
        t => !captured[t.id] && yaw >= t.minYaw && yaw <= t.maxYaw
      )
      if (matched) {
        const blurry = Array.isArray(data.warnings) && data.warnings.some(w => w.includes('bulanık'))
        if (blurry && (blurRetries[matched.id] ?? 0) < 2) {
          blurRetries[matched.id] = (blurRetries[matched.id] ?? 0) + 1
          subEl.textContent = 'Bir saniye sabit durun, net kare yakalanıyor…'
          return
        }
        await saveSlotFrame(matched.id, data)
      }
    } catch {
      yawPill.textContent = 'Sunucu yok — manuel yakalayabilirsiniz'
    } finally {
      checking = false
    }
  }

  function stopPolling() {
    if (timer) { clearInterval(timer); timer = null }
  }

  const VIRTUAL_CAM_RE = /\b(obs|virtual|snap|manycam|camo|ndi|epoccam|mmhmm|loom)\b/i
  const BUILTIN_CAM_RE = /(facetime|built-?in|macbook|integrated|hd camera|webcam)/i
  let selectedDeviceId = null

  function stopStream() {
    if (stream) {
      stream.getTracks().forEach(t => t.stop())
      stream = null
    }
    video.srcObject = null
  }

  async function openCamera(deviceId = null) {
    stopStream()
    const videoConstraint = deviceId
      ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
      : { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }
    const nextStream = await navigator.mediaDevices.getUserMedia({
      video: videoConstraint,
      audio: false,
    })
    if (!active) {
      nextStream.getTracks().forEach(t => t.stop())
      return null
    }
    stream = nextStream
    video.srcObject = stream
    await video.play().catch(() => {})
    return stream
  }

  async function refreshCameras() {
    if (!navigator.mediaDevices?.enumerateDevices) return
    const devices = await navigator.mediaDevices.enumerateDevices()
    const cams = devices.filter(d => d.kind === 'videoinput')
    if (cams.length <= 1) {
      camSelect.classList.remove('visible')
      return
    }

    const activeTrack = stream?.getVideoTracks?.()[0]
    const currentId = activeTrack?.getSettings?.().deviceId || ''
    const currentLabel = activeTrack?.label || ''

    // OBS / sanal kamera açıldıysa otomatik olarak gerçek (FaceTime / dahili) kameraya geç
    if (!selectedDeviceId && VIRTUAL_CAM_RE.test(currentLabel)) {
      const preferred =
        cams.find(c => BUILTIN_CAM_RE.test(c.label) && !VIRTUAL_CAM_RE.test(c.label)) ||
        cams.find(c => !VIRTUAL_CAM_RE.test(c.label))
      if (preferred && preferred.deviceId !== currentId) {
        selectedDeviceId = preferred.deviceId
        await openCamera(preferred.deviceId)
      }
    }

    const finalId = stream?.getVideoTracks?.()[0]?.getSettings?.().deviceId || selectedDeviceId || ''
    camSelect.innerHTML = ''
    cams.forEach((c, idx) => {
      const opt = document.createElement('option')
      opt.value = c.deviceId
      opt.textContent = c.label || `Kamera ${idx + 1}`
      if (c.deviceId === finalId) opt.selected = true
      camSelect.appendChild(opt)
    })
    camSelect.classList.add('visible')
  }

  camSelect.addEventListener('change', async () => {
    selectedDeviceId = camSelect.value || null
    if (!active || !selectedDeviceId) return
    try {
      yawPill.textContent = 'Kamera değiştiriliyor…'
      await openCamera(selectedDeviceId)
      yawPill.textContent = 'Hazır'
      updatePrompt()
    } catch {
      yawPill.textContent = 'Seçilen kamera açılamadı'
    }
  })

  async function start() {
    active = true
    panel.classList.add('active')
    updateRing()
    updatePrompt()

    if (!navigator.mediaDevices?.getUserMedia) {
      promptEl.textContent = 'Tarayıcı kamera erişimini desteklemiyor'
      subEl.textContent = 'Fotoğraf Yükle sekmesinden dosya seçebilirsiniz'
      yawPill.textContent = 'Kamera yok'
      manualBtn.disabled = true
      return
    }

    try {
      const opened = await openCamera(selectedDeviceId)
      if (!opened) return
      await refreshCameras()
      yawPill.textContent = 'Hazır'
      updatePrompt()
      stopPolling()
      timer = setInterval(pollFrame, 350)
    } catch {
      promptEl.textContent = 'Kamera açılamadı'
      subEl.textContent = 'Tarayıcı kamera iznini kontrol edin veya Fotoğraf Yükle sekmesini kullanın'
      yawPill.textContent = 'İzin gerekli'
      manualBtn.disabled = true
    }
  }

  function stop() {
    active = false
    stopPolling()
    stopStream()
    panel.classList.remove('active')
  }

  function reset() {
    for (const t of TARGETS) {
      delete captured[t.id]
      delete blurRetries[t.id]
      const c = chipEls[t.id]
      if (c) {
        c.chip.classList.remove('done')
        c.thumb.removeAttribute('src')
      }
    }
    updateRing()
    updatePrompt()
    onResetAll?.()
    if (active && stream && !timer) {
      timer = setInterval(pollFrame, 350)
    }
  }

  manualBtn.addEventListener('click', () => {
    const target = nextMissing()
    if (target) saveSlotFrame(target.id, null)
  })

  resetBtn.addEventListener('click', reset)

  function syncFromExternal(validSlotIds, previewUrls = {}) {
    for (const t of TARGETS) {
      const ok = validSlotIds.includes(t.id)
      captured[t.id] = ok
      const c = chipEls[t.id]
      if (c) {
        c.chip.classList.toggle('done', ok)
        if (ok && previewUrls[t.id]) c.thumb.src = previewUrls[t.id]
        else if (!ok) c.thumb.removeAttribute('src')
      }
    }
    updateRing()
    updatePrompt()
  }

  return { panel, start, stop, reset, syncFromExternal }
}
