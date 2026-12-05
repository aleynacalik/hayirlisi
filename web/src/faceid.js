// iPhone Face ID tarzı sürekli çoklu-kare kamera taraması.
// Kullanıcı başını yavaşça sağa-sola-yukarı-aşağı çevirdikçe saniyede ~4 kare analiz eder,
// mesafe (yaklaşın/uzaklaşın) ve ışık uyarısı verir; her açı bölgesi için en net ve en
// doğru açılı kareyi otomatik seçip günceller.

const FACEID_STYLE = `
#faceid-panel {
  display: none; flex-direction: column; align-items: center; gap: 14px;
  max-width: 480px; width: 100%;
}
#faceid-panel.active { display: flex; }
.fid-coach {
  padding: 5px 14px; border-radius: 980px; font-size: .74rem; font-weight: 500;
  letter-spacing: .02em; transition: all .2s;
  background: rgba(255,255,255,.08); color: rgba(255,255,255,.78);
  border: 1px solid rgba(255,255,255,.14); min-height: 28px;
  display: inline-flex; align-items: center; gap: 6px;
}
.fid-coach.ok   { background: rgba(52,199,89,.14); color: #7ee29a; border-color: rgba(52,199,89,.4); }
.fid-coach.warn { background: rgba(255,159,10,.16); color: #ffd080; border-color: rgba(255,159,10,.45); }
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
  transition: stroke .18s, stroke-width .18s;
}
.fid-tick.guide  { stroke: rgba(255,255,255,.45); stroke-width: 3.4; }
.fid-tick.active { stroke: #ffd080; stroke-width: 3.8; }
.fid-tick.done   { stroke: #34c759; stroke-width: 3.6; }
.fid-video-wrap {
  width: 234px; height: 234px; border-radius: 50%; overflow: hidden;
  background: #111; border: 2px solid rgba(255,255,255,.15);
  position: relative; transition: border-color .22s;
}
.fid-video-wrap.center-done { border-color: rgba(52,199,89,.75); }
.fid-video-wrap.dist-warn   { border-color: rgba(255,159,10,.8); }
.fid-video {
  width: 100%; height: 100%; object-fit: cover;
  transform: scaleX(-1);
}
.fid-dir-hint {
  position: absolute; top: 10px; left: 50%; transform: translateX(-50%);
  background: rgba(0,0,0,.62); color: rgba(255,255,255,.9);
  padding: 2px 10px; border-radius: 12px; font-size: .7rem;
  pointer-events: none; border: 1px solid rgba(255,255,255,.12);
  white-space: nowrap;
}
.fid-yaw-pill {
  position: absolute; bottom: 10px; left: 50%; transform: translateX(-50%);
  background: rgba(0,0,0,.68); color: rgba(255,255,255,.82);
  padding: 2px 10px; border-radius: 12px; font-size: .66rem;
  font-variant-numeric: tabular-nums; pointer-events: none;
  border: 1px solid rgba(255,255,255,.12); white-space: nowrap;
}
.fid-prompt {
  color: rgba(255,255,255,.92); font-size: .92rem; font-weight: 400;
  text-align: center; min-height: 1.4em; letter-spacing: .01em;
}
.fid-sub {
  color: rgba(255,255,255,.48); font-size: .73rem; text-align: center;
  min-height: 1.2em; margin-top: -8px;
}
.fid-chips {
  display: flex; gap: 7px; justify-content: center; flex-wrap: wrap;
}
.fid-chip {
  display: flex; align-items: center; gap: 5px;
  padding: 4px 10px; border-radius: 980px; font-size: .7rem;
  background: #141414; border: 1px solid rgba(255,255,255,.12);
  color: rgba(255,255,255,.5); transition: all .2s;
}
.fid-chip.done {
  border-color: rgba(52,199,89,.55); color: #7ee29a;
  background: rgba(52,199,89,.1);
}
.fid-chip img {
  width: 20px; height: 20px; border-radius: 50%; object-fit: cover;
  display: none;
}
.fid-chip.done img { display: block; }
.fid-actions {
  display: flex; gap: 8px; flex-wrap: wrap; justify-content: center; align-items: center;
}
.fid-btn {
  padding: 7px 16px; border-radius: 980px; font-size: .73rem;
  background: transparent; border: 1px solid rgba(255,255,255,.2);
  color: rgba(255,255,255,.8); cursor: pointer; transition: all .2s;
  letter-spacing: .03em;
}
.fid-btn:hover { background: rgba(255,255,255,.08); border-color: rgba(255,255,255,.45); color: #fff; }
.fid-btn:disabled { opacity: .35; pointer-events: none; }
.fid-cam-select {
  display: none; padding: 6px 12px; border-radius: 980px; font-size: .72rem;
  background: #141414; border: 1px solid rgba(255,255,255,.2);
  color: rgba(255,255,255,.82); cursor: pointer; max-width: 220px;
}
.fid-cam-select.visible { display: inline-block; }
`

const TOTAL_TICKS = 48

function range(start, end) {
  const out = []
  for (let i = start; i < end; i++) out.push(i)
  return out
}

// 7 rehberli yön (Ön + Çaprazlar + Burun Profili için ~60° Yanlar + Yukarı/Aşağı):
// - yaw + = sağ yanak kameraya dönük (aynalı ekranda burun sola döner -> sol yay)
// - yaw - = sol yanak kameraya dönük (aynalı ekranda burun sağa döner -> sağ yay)
// - pitch - = çene yukarı (yukarı bakış -> burun altı görünür -> 'down' kamerası, üst yay)
// - pitch + = çene aşağı (aşağı bakış -> alın/sırt görünür -> 'up' kamerası, alt yay)
const MAIN_TARGETS = [
  {
    id: 'front', label: 'Ön', dir: '● Düz bakın',
    idealYaw: 0, idealPitch: 0,
    match: (yaw, pitch) => Math.abs(yaw) <= 13 && Math.abs(pitch) <= 11,
    ticks: [], // merkez daire kenarı
  },
  {
    id: 'right45', label: 'Sağ Çapraz', dir: '← Başınızı sola çevirin',
    idealYaw: 38, idealPitch: 0,
    match: (yaw, pitch) => yaw >= 18 && yaw < 52 && Math.abs(pitch) <= 18,
    ticks: range(31, 36),
  },
  {
    id: 'right90', label: 'Sağ Profil', dir: '⇐ Biraz daha sola (60°–90° profil)',
    idealYaw: 68, idealPitch: 0,
    match: (yaw, pitch) => yaw >= 52 && yaw <= 105 && Math.abs(pitch) <= 24,
    ticks: range(36, 42),
  },
  {
    id: 'left45', label: 'Sol Çapraz', dir: '→ Başınızı sağa çevirin',
    idealYaw: -38, idealPitch: 0,
    match: (yaw, pitch) => yaw <= -18 && yaw > -52 && Math.abs(pitch) <= 18,
    ticks: range(6, 11),
  },
  {
    id: 'left90', label: 'Sol Profil', dir: '⇒ Biraz daha sağa (60°–90° profil)',
    idealYaw: -68, idealPitch: 0,
    match: (yaw, pitch) => yaw <= -52 && yaw >= -105 && Math.abs(pitch) <= 24,
    ticks: range(11, 17),
  },
  {
    id: 'down', label: 'Yukarı Bakış', dir: '↑ Çenenizi hafif yukarı kaldırın',
    idealYaw: 0, idealPitch: -18,
    match: (yaw, pitch) => pitch <= -10 && pitch >= -42 && Math.abs(yaw) <= 28,
    ticks: [...range(43, 48), ...range(0, 5)],
  },
  {
    id: 'up', label: 'Aşağı Bakış', dir: '↓ Çenenizi hafif aşağı eğin',
    idealYaw: 0, idealPitch: 18,
    match: (yaw, pitch) => pitch >= 10 && pitch <= 42 && Math.abs(yaw) <= 28,
    ticks: range(19, 29),
  },
]

const BONUS_TARGETS = []

const ALL_TARGETS = MAIN_TARGETS

export function buildFaceIdCapture({ onCapture, onResetAll }) {
  const style = document.createElement('style')
  style.textContent = FACEID_STYLE
  document.head.appendChild(style)

  const panel = document.createElement('div')
  panel.id = 'faceid-panel'

  // Canlı mesafe / kalite yönlendirme hapı
  const coachEl = document.createElement('div')
  coachEl.className = 'fid-coach'
  coachEl.textContent = 'Kamera hazırlanıyor…'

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
  const dirHint = document.createElement('div')
  dirHint.className = 'fid-dir-hint'
  dirHint.textContent = '● Düz bakın'
  const yawPill = document.createElement('div')
  yawPill.className = 'fid-yaw-pill'
  yawPill.textContent = '0 kare tarandı'
  videoWrap.append(video, dirHint, yawPill)

  stage.append(svg, videoWrap)

  const promptEl = document.createElement('div')
  promptEl.className = 'fid-prompt'
  promptEl.textContent = 'Başınızı yavaşça daire çizerek çevirin'

  const subEl = document.createElement('div')
  subEl.className = 'fid-sub'
  subEl.textContent = 'Her açıdan en net kareler otomatik seçilir (Ön, Sağ, Sol tamamlanınca oluşturabilirsiniz)'

  // 5 ana açı çipi + bonus yan etiketleri
  const chipsRow = document.createElement('div')
  chipsRow.className = 'fid-chips'
  const chipEls = {}
  for (const t of MAIN_TARGETS) {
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

  // Yardımcı kontroller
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

  panel.append(coachEl, stage, promptEl, subEl, chipsRow, actions)

  // --- Durum ---
  let stream = null
  let timer = null
  let checking = false
  let active = false
  let scannedFrames = 0
  const captured = {}      // slotId -> true
  const bestScore = {}     // slotId -> number
  const upgrades = {}      // slotId -> count

  const probeCanvas = document.createElement('canvas')
  const fullCanvas  = document.createElement('canvas')

  const VIRTUAL_CAM_RE = /\b(obs|virtual|snap|manycam|camo|ndi|epoccam|mmhmm|loom)\b/i
  const BUILTIN_CAM_RE = /(facetime|built-?in|macbook|integrated|hd camera|webcam)/i
  let selectedDeviceId = null

  function nextMissingMain() {
    return MAIN_TARGETS.find(t => !captured[t.id]) ?? null
  }

  function updateRing(currentYaw = null, currentPitch = null) {
    const next = nextMissingMain()
    for (let i = 0; i < TOTAL_TICKS; i++) {
      tickEls[i].setAttribute('class', 'fid-tick')
    }
    for (const t of MAIN_TARGETS) {
      if (!t.ticks.length) continue
      const isDone = Boolean(captured[t.id])
      const isHit = typeof currentYaw === 'number' && typeof currentPitch === 'number' &&
        t.match(currentYaw, currentPitch)
      const isNext = next && next.id === t.id
      const cls = isDone ? 'fid-tick done' : (isHit ? 'fid-tick active' : (isNext ? 'fid-tick guide' : 'fid-tick'))
      for (const idx of t.ticks) {
        tickEls[idx].setAttribute('class', cls)
      }
    }
    videoWrap.classList.toggle('center-done', Boolean(captured.front))
  }

  function updatePrompt() {
    const total = MAIN_TARGETS.length
    const doneMain = MAIN_TARGETS.filter(t => captured[t.id]).length
    const coreReady = Boolean(captured.front && captured.right45 && captured.left45)
    const next = nextMissingMain()

    if (!next) {
      dirHint.textContent = `✓ ${total}/${total} açı tamamlandı`
      promptEl.textContent = '✓ Tüm açılar tarandı — en net kareler seçildi'
      subEl.textContent = 'Aşağıdaki "3D Model Oluştur" butonuna basabilirsiniz'
      manualBtn.disabled = true
      return
    }
    manualBtn.disabled = !stream
    dirHint.textContent = next.dir
    if (!captured.front) {
      promptEl.textContent = 'Kameraya düz bakın (Ön)'
      subEl.textContent = 'Nötr ifade, yüzünüz dairenin ortasında olsun'
    } else if (!coreReady) {
      promptEl.textContent = 'Başınızı yavaşça sağa ve sola çevirin'
      subEl.textContent = `${doneMain}/${total} açı tamamlandı · çevirdikçe en net kareler otomatik seçilir`
    } else if (next.id === 'right90' || next.id === 'left90') {
      promptEl.textContent = next.id === 'right90'
        ? 'Burun kemeri ve profili için biraz daha sola çevirin (~60°)'
        : 'Burun kemeri ve profili için biraz daha sağa çevirin (~60°)'
      subEl.textContent = `${doneMain}/${total} açı hazır · yan profil burun kemerini çok daha net yakalar`
    } else {
      promptEl.textContent = next.id === 'down'
        ? 'Şimdi çenenizi hafif yukarı kaldırın (isteğe bağlı)'
        : 'Şimdi çenenizi hafif aşağı eğin (isteğe bağlı)'
      subEl.textContent = `${doneMain}/${total} açı hazır · dilerseniz şimdi "3D Model Oluştur"a basabilirsiniz`
    }
  }

  function evaluateDistance(data) {
    const warnings = Array.isArray(data.warnings) ? data.warnings : []
    const ratio = typeof data.face_ratio === 'number' ? data.face_ratio : null
    const clipped = warnings.some(w => w.includes('kadrajdan taşıyor'))

    if (clipped || (ratio !== null && ratio > 0.66)) {
      videoWrap.classList.add('dist-warn')
      coachEl.className = 'fid-coach warn'
      coachEl.textContent = 'Kameradan biraz uzaklaşın (50–70 cm ideal)'
      return { ok: ratio === null || ratio <= 0.74, ideal: false }
    }
    if ((ratio !== null && ratio < 0.28) || warnings.some(w => w.includes('çok küçük'))) {
      videoWrap.classList.add('dist-warn')
      coachEl.className = 'fid-coach warn'
      coachEl.textContent = 'Kameraya biraz yaklaşın'
      return { ok: false, ideal: false }
    }
    videoWrap.classList.remove('dist-warn')
    if (warnings.some(w => w.includes('çok karanlık'))) {
      coachEl.className = 'fid-coach warn'
      coachEl.textContent = 'Ortam karanlık — ışığa dönün'
      return { ok: true, ideal: false }
    }
    if (warnings.some(w => w.includes('Nötr ifade'))) {
      coachEl.className = 'fid-coach warn'
      coachEl.textContent = 'Nötr ifade tutun (ağzınız kapalı)'
      return { ok: true, ideal: false }
    }
    coachEl.className = 'fid-coach ok'
    coachEl.textContent = 'Mesafe ideal ✓ · yavaşça çevirin'
    return { ok: true, ideal: true }
  }

  function scoreFrame(target, data, distIdeal) {
    const yaw = typeof data.yaw === 'number' ? data.yaw : 0
    const pitch = typeof data.pitch === 'number' ? data.pitch : 0
    const sharp = typeof data.sharpness === 'number' ? data.sharpness : 80
    const warnings = Array.isArray(data.warnings) ? data.warnings : []

    const sharpScore = Math.min(sharp, 320) / 320 * 50
    const angleErr = Math.hypot(yaw - target.idealYaw, pitch - target.idealPitch)
    const angleScore = Math.max(0, 35 - angleErr * 0.9)
    const distScore = distIdeal ? 15 : 5
    const blurryPen = warnings.some(w => w.includes('bulanık')) ? 25 : 0
    const exprPen = warnings.some(w => w.includes('Nötr ifade')) ? 15 : 0
    return sharpScore + angleScore + distScore - blurryPen - exprPen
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
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
      canvas.toBlob(blob => resolve(blob), 'image/jpeg', quality)
    })
  }

  async function saveSlotFrame(slotId, checkData = null, score = 50) {
    const blob = await captureCanvasBlob(fullCanvas, 1600, 0.92)
    if (!blob) return
    const file = new File([blob], `${slotId}.jpg`, { type: 'image/jpeg' })
    captured[slotId] = true
    bestScore[slotId] = score
    upgrades[slotId] = (upgrades[slotId] ?? 0) + 1

    const c = chipEls[slotId]
    if (c) {
      c.chip.classList.add('done')
      c.thumb.src = URL.createObjectURL(blob)
    }
    updateRing()
    updatePrompt()
    onCapture(slotId, file, checkData)
  }

  async function pollFrame() {
    if (!active || checking || !stream || video.readyState < 2) return

    checking = true
    try {
      const probe = await captureCanvasBlob(probeCanvas, 512, 0.78)
      if (!probe || !active) return

      const fd = new FormData()
      fd.append('image', probe, 'probe.jpg')
      fd.append('slot', 'front')
      const res = await fetch('/api/check', { method: 'POST', body: fd })
      if (!active) return
      if (!res.ok) {
        coachEl.className = 'fid-coach warn'
        coachEl.textContent = res.status >= 500
          ? 'Sunucu bağlı değil — manuel yakalayabilirsiniz'
          : `Kontrol hatası (${res.status})`
        return
      }

      const data = await res.json()
      if (!active) return

      if (!data.ok || typeof data.yaw !== 'number') {
        coachEl.className = 'fid-coach warn'
        coachEl.textContent = 'Yüzünüzü dairenin içine getirin'
        updateRing(null, null)
        return
      }

      const isMock = Array.isArray(data.warnings) && data.warnings.some(w => w.includes('Sahte'))
      if (isMock) {
        coachEl.className = 'fid-coach'
        coachEl.textContent = 'Önizleme modu — manuel yakalayın'
        return
      }

      scannedFrames += 1
      const yaw = data.yaw
      const pitch = typeof data.pitch === 'number' ? data.pitch : 0
      const dist = evaluateDistance(data)
      const doneMain = MAIN_TARGETS.filter(t => captured[t.id]).length
      yawPill.textContent = `${scannedFrames} kare · ${doneMain}/${MAIN_TARGETS.length} açı`
      updateRing(yaw, pitch)

      if (!dist.ok) return

      // Sürekli çoklu-kare seçimi: mevcut kare hangi açıya uyuyorsa puanla;
      // ilk kez yakalanıyorsa veya daha net/doğru kare geldiyse kaydet.
      const matched = ALL_TARGETS.find(t => t.match(yaw, pitch))
      if (matched) {
        const sc = scoreFrame(matched, data, dist.ideal)
        const prev = bestScore[matched.id] ?? -1e9
        const count = upgrades[matched.id] ?? 0
        const isFirst = !captured[matched.id]
        const isBetter = count < 4 && sc > prev + 3.5
        if (isFirst || isBetter) {
          await saveSlotFrame(matched.id, data, sc)
        }
      }
    } catch {
      coachEl.className = 'fid-coach warn'
      coachEl.textContent = 'Sunucuya ulaşılamadı — manuel yakalayabilirsiniz'
    } finally {
      checking = false
    }
  }

  function stopPolling() {
    if (timer) { clearInterval(timer); timer = null }
  }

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
      coachEl.className = 'fid-coach'
      coachEl.textContent = 'Kamera değiştiriliyor…'
      await openCamera(selectedDeviceId)
      coachEl.textContent = 'Hazır · başınızı yavaşça çevirin'
      updatePrompt()
    } catch {
      coachEl.className = 'fid-coach warn'
      coachEl.textContent = 'Seçilen kamera açılamadı'
    }
  })

  async function start() {
    active = true
    panel.classList.add('active')
    updateRing()
    updatePrompt()

    if (!navigator.mediaDevices?.getUserMedia) {
      coachEl.className = 'fid-coach warn'
      coachEl.textContent = 'Tarayıcı kamera erişimini desteklemiyor'
      manualBtn.disabled = true
      return
    }

    try {
      const opened = await openCamera(selectedDeviceId)
      if (!opened) return
      await refreshCameras()
      coachEl.className = 'fid-coach'
      coachEl.textContent = 'Yüzünüzü daireye ortalayın (50–70 cm)'
      updatePrompt()
      stopPolling()
      timer = setInterval(pollFrame, 220)
    } catch {
      coachEl.className = 'fid-coach warn'
      coachEl.textContent = 'Kamera açılamadı — tarayıcı iznini kontrol edin'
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
    scannedFrames = 0
    for (const t of ALL_TARGETS) {
      delete captured[t.id]
      delete bestScore[t.id]
      delete upgrades[t.id]
      const c = chipEls[t.id]
      if (c) {
        c.chip.classList.remove('done')
        c.thumb.removeAttribute('src')
      }
    }
    yawPill.textContent = '0 kare tarandı'
    updateRing()
    updatePrompt()
    onResetAll?.()
    if (active && stream && !timer) {
      timer = setInterval(pollFrame, 220)
    }
  }

  function syncFromExternal(validSlotIds, previewUrls = {}) {
    for (const t of ALL_TARGETS) {
      const ok = validSlotIds.includes(t.id)
      captured[t.id] = ok
      if (!ok) {
        delete bestScore[t.id]
        delete upgrades[t.id]
      }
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

  manualBtn.addEventListener('click', () => {
    const target = nextMissingMain()
    if (target) saveSlotFrame(target.id, null, 40)
  })

  resetBtn.addEventListener('click', reset)

  return { panel, start, stop, reset, syncFromExternal }
}
