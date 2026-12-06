import { buildFaceIdCapture } from './faceid.js'

const REQUIRED_SLOTS = [
  {
    id: 'front',
    checkSlot: 'front',
    label: 'Ön (0°)',
    hint: 'Kameraya düz bakın, nötr ifade',
    icon: '👤',
  },
  {
    id: 'right45',
    checkSlot: 'right45',
    label: 'Sağ Çapraz',
    hint: 'Başı sağa doğru çevirin',
    icon: '↗',
  },
  {
    id: 'left45',
    checkSlot: 'left45',
    label: 'Sol Çapraz',
    hint: 'Başı sola doğru çevirin',
    icon: '↖',
  },
]

const OPTIONAL_SLOTS = [
  {
    id: 'right90',
    checkSlot: 'right90',
    label: 'Sağ Yan',
    hint: 'Zorunlu · 60°–90° yan profil',
    icon: '→',
    mustUpload: true,
  },
  {
    id: 'left90',
    checkSlot: 'left90',
    label: 'Sol Yan',
    hint: 'Zorunlu · 60°–90° yan profil',
    icon: '←',
    mustUpload: true,
  },
  {
    id: 'up',
    checkSlot: 'front',
    label: 'Yukarıdan',
    hint: 'İsteğe bağlı · üst açı/alın',
    icon: '↑',
    optional: true,
    allowPitch: true,
  },
  {
    id: 'down',
    checkSlot: 'front',
    label: 'Aşağıdan',
    hint: 'İsteğe bağlı · burun altı',
    icon: '↓',
    optional: true,
    allowPitch: true,
  },
  {
    id: 'right_side',
    checkSlot: 'right_side',
    label: 'Sağ Dik',
    hint: 'İsteğe bağlı · 90° kulak/yan kafa',
    icon: '⇥',
    optional: true,
    noFaceRequired: true,
  },
  {
    id: 'left_side',
    checkSlot: 'left_side',
    label: 'Sol Dik',
    hint: 'İsteğe bağlı · 90° kulak/yan kafa',
    icon: '⇤',
    optional: true,
    noFaceRequired: true,
  },
  {
    id: 'back',
    checkSlot: 'back',
    label: 'Kafa Arkası',
    hint: 'İsteğe bağlı · arkadan 180°',
    icon: '↺',
    optional: true,
    noFaceRequired: true,
  },
]

const ALL_SLOTS = [...REQUIRED_SLOTS, ...OPTIONAL_SLOTS]
// Fotoğraf modunda yüklenmesi zorunlu yuvalar: temel 3 açı + sağ ve sol yan profil.
// Yan profiller kontrolden geçemezse (ör. 90° profilde yüz noktası yok) düğmeyi kilitlemez, yalnız atlanır.
const MUST_UPLOAD_SLOTS = [...REQUIRED_SLOTS, ...OPTIONAL_SLOTS.filter(s => s.mustUpload)]

// İsteğe bağlı kısa video (F13). Sunucu yalnız MP4/MOV ("ftyp" kapsayıcısı) okur.
const VIDEO_ACCEPT = 'video/mp4,video/quicktime,.mp4,.mov,.m4v'
const VIDEO_MAX_BYTES = 300 * 1024 * 1024
const VIDEO_SECONDS = [3, 30]   // önerilen 5–10 sn; bu aralığın dışında yalnız uyarı

const STYLE = `
#upload-screen {
  position: fixed; inset: 0; background: #000;
  display: flex; flex-direction: column;
  align-items: center; justify-content: center;
  gap: 20px; padding: 24px 16px; overflow-y: auto;
  z-index: 100; font-family: system-ui, -apple-system, sans-serif;
}
#upload-screen h1 {
  color: rgba(255,255,255,.85); font-size: 1.05rem; font-weight: 300;
  letter-spacing: .1em; text-transform: uppercase;
}
.mode-tabs {
  display: inline-flex; padding: 3px; border-radius: 980px;
  background: #141414; border: 1px solid rgba(255,255,255,.12);
  gap: 2px;
}
.mode-tab {
  padding: 7px 18px; border-radius: 980px; border: none;
  background: transparent; color: rgba(255,255,255,.5);
  font-size: .74rem; letter-spacing: .04em; cursor: pointer;
  transition: all .2s;
}
.mode-tab:hover { color: rgba(255,255,255,.8); }
.mode-tab.active { background: rgba(255,255,255,.14); color: #fff; }
#files-panel {
  display: flex; flex-direction: column; align-items: center; gap: 16px;
}
#files-panel.hidden { display: none; }
.slot-row {
  display: flex; gap: 12px; flex-wrap: wrap; justify-content: center;
}
.optional-heading {
  color: rgba(255,255,255,.35); font-size: .68rem; letter-spacing: .08em;
  text-transform: uppercase; margin-top: 2px; text-align: center;
}
.slot-card {
  position: relative;
  width: 164px; background: #111; border: 1px solid rgba(255,255,255,.1);
  border-radius: 12px; padding: 18px 12px; display: flex;
  flex-direction: column; align-items: center; gap: 8px;
  cursor: pointer; transition: all .2s;
}
.slot-card.optional {
  border-style: dashed; border-color: rgba(255,255,255,.12);
  padding: 12px 10px; width: 136px;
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
.slot-card .slot-icon { font-size: 1.55rem; opacity: .3; }
.slot-card .slot-label { color: rgba(255,255,255,.68); font-weight: 400; font-size: .8rem; letter-spacing: .03em; text-align: center; }
.slot-card .slot-hint { color: rgba(255,255,255,.28); font-size: .67rem; text-align: center; line-height: 1.45; }
.slot-card .preview {
  width: 112px; height: 82px; object-fit: cover;
  border-radius: 7px; display: none;
}
.slot-card.optional .preview { width: 96px; height: 70px; }
.slot-card.filled .preview { display: block; }
.slot-card.video-card { width: 290px; }
.slot-card.video-card .preview { width: 180px; height: 100px; background: #000; }
.slot-card.filled .slot-icon { display: none; }
.slot-warnings { width: 100%; display: flex; flex-direction: column; gap: 3px; }
.warn-item {
  font-size: .65rem; color: rgba(255,200,100,.7);
  padding: 2px 0; border-radius: 3px; text-align: center;
}
.warn-item.ok { color: rgba(110,215,140,.75); }
#reconstruct-btn {
  padding: 12px 44px; background: transparent;
  border: 1px solid rgba(255,255,255,.15); border-radius: 980px;
  font-size: .82rem; font-weight: 400; letter-spacing: .06em;
  cursor: pointer; opacity: .3; pointer-events: none; transition: all .25s;
  color: rgba(255,255,255,.5); text-transform: uppercase;
}
#reconstruct-btn.ready { opacity: 1; pointer-events: auto; border-color: rgba(255,255,255,.32); color: rgba(255,255,255,.9); }
#reconstruct-btn.ready:hover { background: rgba(255,255,255,.08); border-color: rgba(255,255,255,.55); color: #fff; }
#pose-warning {
  min-height: 1em; color: rgba(255,180,80,.75); font-size: .72rem;
  letter-spacing: .02em; text-align: center; max-width: 460px;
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
#progress-step { color: rgba(255,255,255,.55); font-size: .82rem; font-family: system-ui; letter-spacing: .05em; }
#progress-time { color: rgba(255,255,255,.28); font-size: .72rem; font-family: system-ui; }
#progress-warnings { color: rgba(255,180,80,.65); font-size: .72rem; max-width: 340px; text-align: center; }
#progress-close {
  display: none; padding: 9px 28px; background: transparent;
  border: 1px solid rgba(255,255,255,.3); border-radius: 980px;
  color: rgba(255,255,255,.85); font-size: .78rem; letter-spacing: .05em;
  cursor: pointer; transition: all .2s; text-transform: uppercase;
}
#progress-close:hover { background: rgba(255,255,255,.08); border-color: rgba(255,255,255,.55); color: #fff; }
`

// Geniş açı toleransları: ince derece farklarıyla kullanıcıyı uğraştırmaz,
// yalnızca yüz bulunamayan veya tamamen ters yöndeki fotoğrafları engeller.
const ALLOWED_YAW = {
  front:   [-35, 35],
  right45: [5, 85],
  left45:  [-85, -5],
  right90:    [25, 120],
  left90:     [-120, -25],
  right_side: [25, 120],
  left_side:  [-120, -25],
  back:       [-180, 180],
  up:         [-60, 60],
  down:    [-60, 60],
}

function isAngleAcceptable(slotId, data) {
  if (!data?.ok) return false
  if (typeof data.yaw === 'number' && Number.isFinite(data.yaw)) {
    const range = ALLOWED_YAW[slotId]
    if (range) return data.yaw >= range[0] && data.yaw <= range[1]
  }
  return true
}

function filterWarnings(slot, rawWarnings, accepted) {
  if (!accepted) return rawWarnings
  return rawWarnings.filter(w => {
    if (
      w.includes('gibi görünüyor') ||
      w.includes('beklenen pozlardan farklı') ||
      w.includes('ara bölgede') ||
      w.includes('hafif dönük')
    ) {
      return false
    }
    if (slot.allowPitch && w.includes('yukarı veya aşağı eğik')) {
      return false
    }
    return true
  })
}

export function buildUploadScreen(onReady) {
  const style = document.createElement('style')
  style.textContent = STYLE
  document.head.appendChild(style)

  const screen = document.createElement('div')
  screen.id = 'upload-screen'

  const title = document.createElement('h1')
  title.textContent = 'Fotoğraftan 3D Burun Simülasyonu'

  // Mod seçici: Fotoğraf Yükle | Kamerayla Tara (Face ID)
  const modeTabs = document.createElement('div')
  modeTabs.className = 'mode-tabs'
  const tabFiles = document.createElement('button')
  tabFiles.type = 'button'
  tabFiles.className = 'mode-tab active'
  tabFiles.textContent = 'Fotoğraf Yükle'
  const tabCam = document.createElement('button')
  tabCam.type = 'button'
  tabCam.className = 'mode-tab'
  tabCam.textContent = 'Kamerayla Tara'
  const tabVideo = document.createElement('button')
  tabVideo.type = 'button'
  tabVideo.className = 'mode-tab'
  tabVideo.textContent = 'Yalnız Video'
  modeTabs.append(tabFiles, tabCam, tabVideo)
  let mode = 'files'   // 'files' | 'camera' | 'video'

  // Dosya yükleme paneli
  const filesPanel = document.createElement('div')
  filesPanel.id = 'files-panel'

  const slotRow = document.createElement('div')
  slotRow.id = 'slot-row'
  slotRow.className = 'slot-row'

  const optHeading = document.createElement('div')
  optHeading.className = 'optional-heading'
  optHeading.textContent = 'Zorunlu yan profiller (burun profili için)'

  const optRow = document.createElement('div')
  optRow.id = 'optional-slot-row'
  optRow.className = 'slot-row'

  const fileMap = {}       // slotId -> File
  const stateMap = {}      // slotId -> 'pending' | 'ok' | 'invalid' | 'offline'
  const reasonMap = {}     // slotId -> 'wrong' | 'noface' | 'error' | null
  const yawMap = {}        // slotId -> ölçülen yaw (derece)
  const checkSeq = {}      // slotId -> son istek numarası
  const cards = {}         // slotId -> { card, preview, warnings }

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
        clearSlot(slot.id)
      })
      card.appendChild(clearBtn)
    }

    const input = document.createElement('input')
    input.type = 'file'
    input.accept = 'image/*,.heic,.heif'
    input.style.display = 'none'
    card.appendChild(input)

    card.addEventListener('click', () => input.click())
    card.addEventListener('dragover', e => { e.preventDefault(); card.classList.add('drag-over') })
    card.addEventListener('dragleave', () => card.classList.remove('drag-over'))
    card.addEventListener('drop', e => {
      e.preventDefault()
      card.classList.remove('drag-over')
      const file = e.dataTransfer.files[0]
      if (file) handleFile(slot, file)
    })

    input.addEventListener('change', () => {
      if (input.files[0]) handleFile(slot, input.files[0])
      input.value = ''
    })

    cards[slot.id] = { card, preview, warnings, slot }
    return card
  }

  const headHeading = document.createElement('div')
  headHeading.className = 'optional-heading'
  headHeading.textContent = 'Kafa ve kulak tamamlama (isteğe bağlı · yüz algılama gerekmez)'
  const headRow = document.createElement('div')
  headRow.className = 'slot-row'

  REQUIRED_SLOTS.forEach(slot => slotRow.appendChild(createSlotCard(slot)))
  // Zorunlu yan profiller üst satırda; yukarıdan/aşağıdan ayrı isteğe bağlı satırda.
  const pitchHeading = document.createElement('div')
  pitchHeading.className = 'optional-heading'
  pitchHeading.textContent = 'İsteğe bağlı ek açılar (alın ve burun altı için)'
  const pitchRow = document.createElement('div')
  pitchRow.className = 'slot-row'
  OPTIONAL_SLOTS.filter(s => s.mustUpload).forEach(slot => optRow.appendChild(createSlotCard(slot)))
  OPTIONAL_SLOTS.filter(s => !s.mustUpload && !s.noFaceRequired).forEach(slot => pitchRow.appendChild(createSlotCard(slot)))
  OPTIONAL_SLOTS.filter(s => s.noFaceRequired).forEach(slot => headRow.appendChild(createSlotCard(slot)))
  filesPanel.append(slotRow, optHeading, optRow, pitchHeading, pitchRow, headHeading, headRow)

  // --- İsteğe bağlı video (F13) ---
  // Fotoğraf kontrolünden (/api/check) bağımsızdır; yalnız 3D Model Oluştur'da gönderilir.
  // Sunucu videodan fotoğraflarda olmayan en fazla iki net açı seçer.
  let videoFile = null
  let videoSeq = 0
  const videoHeading = document.createElement('div')
  videoHeading.className = 'optional-heading'
  videoHeading.textContent = 'İsteğe bağlı kısa video'
  const videoRow = document.createElement('div')
  videoRow.className = 'slot-row'
  const videoCard = document.createElement('div')
  videoCard.className = 'slot-card optional video-card'
  videoCard.id = 'video-slot'
  videoCard.title = 'Video yükle'
  const videoIcon = document.createElement('div')
  videoIcon.className = 'slot-icon'
  videoIcon.textContent = '🎞'
  const videoPreview = document.createElement('video')
  videoPreview.className = 'preview'
  videoPreview.muted = true
  videoPreview.playsInline = true
  videoPreview.preload = 'metadata'
  const videoLabel = document.createElement('div')
  videoLabel.className = 'slot-label'
  videoLabel.textContent = 'Video (5–10 sn)'
  const videoHint = document.createElement('div')
  videoHint.className = 'slot-hint'
  videoHint.textContent = 'İsteğe bağlı · başı sağdan sola yavaşça çevirin · MP4/MOV'
  const videoWarnings = document.createElement('div')
  videoWarnings.className = 'slot-warnings'
  const videoClear = document.createElement('button')
  videoClear.type = 'button'
  videoClear.className = 'slot-clear'
  videoClear.title = 'Videoyu kaldır'
  videoClear.textContent = '×'
  videoClear.addEventListener('click', e => { e.stopPropagation(); clearVideo() })
  const videoInput = document.createElement('input')
  videoInput.type = 'file'
  videoInput.accept = VIDEO_ACCEPT
  videoInput.style.display = 'none'
  videoCard.append(videoIcon, videoPreview, videoLabel, videoHint, videoWarnings, videoClear, videoInput)
  videoCard.addEventListener('click', () => videoInput.click())
  videoCard.addEventListener('dragover', e => { e.preventDefault(); videoCard.classList.add('drag-over') })
  videoCard.addEventListener('dragleave', () => videoCard.classList.remove('drag-over'))
  videoCard.addEventListener('drop', e => {
    e.preventDefault()
    videoCard.classList.remove('drag-over')
    const file = e.dataTransfer.files[0]
    if (file) handleVideo(file)
  })
  videoInput.addEventListener('change', () => {
    if (videoInput.files[0]) handleVideo(videoInput.files[0])
    videoInput.value = ''
  })
  videoRow.appendChild(videoCard)
  filesPanel.append(videoHeading, videoRow)

  function clearVideo() {
    videoSeq += 1
    videoFile = null
    videoCard.classList.remove('filled')
    if (videoPreview.src) URL.revokeObjectURL(videoPreview.src)
    videoPreview.removeAttribute('src')
    videoPreview.load()
    videoWarnings.innerHTML = ''
    updateBtn()
  }

  async function handleVideo(file) {
    clearVideo()
    const seq = videoSeq
    if (file.size > VIDEO_MAX_BYTES) {
      addWarn(videoWarnings, 'Video çok büyük (en fazla 300 MB). Daha kısa bir video seçin.')
      return
    }
    // Kapsayıcıyı imzasından tanı: MP4/MOV dosyalarında 4–8. baytlar "ftyp" olur.
    let sig = ''
    try {
      const head = new Uint8Array(await file.slice(4, 8).arrayBuffer())
      sig = String.fromCharCode(...head)
    } catch { /* okunamazsa aşağıda reddedilir */ }
    if (seq !== videoSeq) return
    if (sig !== 'ftyp') {
      addWarn(videoWarnings, 'Bu video biçimi okunamıyor. Lütfen MP4 veya MOV yükleyin.')
      return
    }
    videoFile = file
    videoCard.classList.add('filled')
    updateBtn()
    videoPreview.src = URL.createObjectURL(file)
    videoPreview.onloadedmetadata = () => {
      if (seq !== videoSeq) return
      const sec = videoPreview.duration
      if (!Number.isFinite(sec)) {
        addWarn(videoWarnings, 'Video eklendi', true)
      } else if (sec < VIDEO_SECONDS[0] || sec > VIDEO_SECONDS[1]) {
        addWarn(videoWarnings, `Video ${sec.toFixed(1)} sn. Önerilen süre 5–10 sn; yine de kullanılacak.`)
      } else {
        addWarn(videoWarnings, `Video eklendi (${sec.toFixed(1)} sn)`, true)
      }
      try { videoPreview.currentTime = Math.min(sec / 2, 1) } catch { /* önizleme karesi */ }
    }
    videoPreview.onerror = () => {
      if (seq !== videoSeq) return
      addWarn(videoWarnings, 'Önizleme gösterilemiyor; video yine de sunucuya gönderilecek.')
    }
  }

  // Face ID kamera tarama paneli
  const faceId = buildFaceIdCapture({
    onCapture: (slotId, file, checkData) => {
      const entry = cards[slotId]
      if (!entry) return
      fileMap[slotId] = file
      entry.card.classList.add('filled')
      entry.preview.src = URL.createObjectURL(file)
      entry.warnings.innerHTML = ''
      if (checkData && checkData.ok) {
        stateMap[slotId] = 'ok'
        reasonMap[slotId] = null
        if (typeof checkData.yaw === 'number') yawMap[slotId] = checkData.yaw
        const deg = typeof checkData.yaw === 'number' ? ` (${Math.abs(checkData.yaw).toFixed(0)}°)` : ''
        addWarn(entry.warnings, `Kameradan yakalandı${deg}`, true)
        updateBtn()
      } else {
        // Manuel yakalama veya çevrimdışı durum: normal kontrolü çalıştır
        stateMap[slotId] = 'pending'
        reasonMap[slotId] = null
        const seq = (checkSeq[slotId] ?? 0) + 1
        checkSeq[slotId] = seq
        updateBtn()
        checkSlot(entry.slot, file, entry.warnings, seq)
      }
    },
    onResetAll: () => {
      ALL_SLOTS.forEach(s => clearSlot(s.id))
      clearVideo()
    },
  })

  function setMode(next) {
    mode = next
    const isCam = mode === 'camera'
    const isVideo = mode === 'video'
    tabFiles.classList.toggle('active', mode === 'files')
    tabCam.classList.toggle('active', isCam)
    tabVideo.classList.toggle('active', isVideo)
    filesPanel.classList.toggle('hidden', isCam)
    // Yalnız video modunda fotoğraf alanları gizlenir; zorunlu açılar videodan seçilir.
    for (const el of [slotRow, optHeading, optRow, pitchHeading, pitchRow, headHeading, headRow]) el.style.display = isVideo ? 'none' : ''
    videoHeading.textContent = isVideo
      ? 'Yalnız video: düz bakarak başlayın, başı yavaşça önce bir yana sonra diğer yana tam profile kadar çevirin'
      : 'İsteğe bağlı kısa video'
    videoLabel.textContent = isVideo ? 'Video (5–15 sn)' : 'Video (5–10 sn)'
    videoHint.textContent = isVideo
      ? 'Zorunlu · ön, sağ ve sol çapraz kareler videodan seçilir · MP4/MOV'
      : 'İsteğe bağlı · başı sağdan sola yavaşça çevirin · MP4/MOV'
    videoCard.classList.toggle('optional', !isVideo)
    updateBtn()
    if (isCam) {
      const validIds = ALL_SLOTS.filter(s => fileMap[s.id] && stateMap[s.id] === 'ok').map(s => s.id)
      const previews = Object.fromEntries(
        validIds.map(id => [id, cards[id]?.preview?.src || ''])
      )
      faceId.syncFromExternal(validIds, previews)
      faceId.start()
    } else {
      faceId.stop()
    }
  }

  tabFiles.addEventListener('click', () => setMode('files'))
  tabCam.addEventListener('click', () => setMode('camera'))
  tabVideo.addEventListener('click', () => setMode('video'))

  const btn = document.createElement('button')
  btn.id = 'reconstruct-btn'
  btn.textContent = '3D Model Oluştur'

  const poseWarning = document.createElement('div')
  poseWarning.id = 'pose-warning'

  screen.append(title, modeTabs, filesPanel, faceId.panel, btn, poseWarning)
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
    setMode(mode === 'video' ? 'video' : 'files')
  })
  overlay.append(spinner, stepEl, timeEl, warnEl, closeBtn)
  document.body.appendChild(overlay)

  // --- Yardımcılar ---
  function handleFile(slot, file) {
    const entry = cards[slot.id]
    if (!entry) return
    fileMap[slot.id] = file
    stateMap[slot.id] = 'pending'
    reasonMap[slot.id] = null
    delete yawMap[slot.id]
    const seq = (checkSeq[slot.id] ?? 0) + 1
    checkSeq[slot.id] = seq
    entry.card.classList.add('filled')
    entry.preview.src = URL.createObjectURL(file)
    entry.warnings.innerHTML = ''
    updateBtn()
    checkSlot(slot, file, entry.warnings, seq)
  }

  function clearSlot(slotId) {
    const entry = cards[slotId]
    delete fileMap[slotId]
    delete stateMap[slotId]
    delete reasonMap[slotId]
    delete yawMap[slotId]
    checkSeq[slotId] = (checkSeq[slotId] ?? 0) + 1
    if (entry) {
      entry.card.classList.remove('filled')
      entry.preview.removeAttribute('src')
      entry.warnings.innerHTML = ''
    }
    updateBtn()
  }

  function updateBtn() {
    if (mode === 'video') {
      btn.classList.toggle('ready', Boolean(videoFile))
      poseWarning.textContent = videoFile ? '' : 'Model için bir video yükleyin.'
      return
    }
    const missing = MUST_UPLOAD_SLOTS.filter(s => !fileMap[s.id])
    if (missing.length) {
      btn.classList.remove('ready')
      // Hiç fotoğraf yokken uyarı gösterme; başlanınca eksikleri say.
      poseWarning.textContent = ALL_SLOTS.some(s => fileMap[s.id])
        ? 'Eksik fotoğraf: ' + missing.map(s => s.label).join(', ')
        : ''
      return
    }
    const filledSlots = ALL_SLOTS.filter(s => fileMap[s.id])
    if (filledSlots.some(s => stateMap[s.id] === 'pending')) {
      btn.classList.remove('ready')
      poseWarning.textContent = 'Fotoğraflar kontrol ediliyor…'
      return
    }
    // Yalnız zorunlu 3 yuva butonu kilitleyebilir; isteğe bağlı ek açılar asla kilitlemez.
    const noface = REQUIRED_SLOTS.filter(s => stateMap[s.id] === 'invalid' && reasonMap[s.id] !== 'wrong')
    if (noface.length) {
      btn.classList.remove('ready')
      poseWarning.textContent =
        'Yüz algılanmadı: ' + noface.map(s => s.label).join(', ') + ' — lütfen uygun fotoğraf seçin.'
      return
    }
    // Sağ/sol karıştırılmış olsa bile (sunucu assign_slots ile otomatik düzeltir),
    // 3 zorunlu fotoğraf seti 1 ön + 1 sağ + 1 sol içeriyorsa kabul et.
    const reqYaws = REQUIRED_SLOTS.map(s => yawMap[s.id]).filter(y => typeof y === 'number')
    const hasSetSwapped = reqYaws.length === 3 &&
      reqYaws.some(y => Math.abs(y) <= 35) &&
      reqYaws.some(y => y >= 8) &&
      reqYaws.some(y => y <= -8)
    const wrong = hasSetSwapped
      ? []
      : REQUIRED_SLOTS.filter(s => stateMap[s.id] === 'invalid' && reasonMap[s.id] === 'wrong')
    if (wrong.length) {
      btn.classList.remove('ready')
      poseWarning.textContent =
        'Ters/yanlış yön: ' + wrong.map(s => s.label).join(', ') + ' — lütfen uygun fotoğraf seçin.'
      return
    }
    btn.classList.add('ready')
    const skippedOpt = OPTIONAL_SLOTS.filter(s => fileMap[s.id] && stateMap[s.id] === 'invalid')
    if (skippedOpt.length) {
      poseWarning.textContent =
        'Atlanacak ek fotoğraf: ' + skippedOpt.map(s => s.label).join(', ') +
        ' — diğer fotoğraflarla devam edebilirsiniz.'
    } else if (hasSetSwapped && REQUIRED_SLOTS.some(s => stateMap[s.id] === 'invalid')) {
      poseWarning.textContent = 'Sağ/sol yuvaları sunucu otomatik eşleyecek — devam edebilirsiniz.'
    } else if (filledSlots.some(s => stateMap[s.id] === 'offline')) {
      poseWarning.textContent = 'Sunucu kontrolü yapılamadı, devam edebilirsiniz.'
    } else {
      poseWarning.textContent = ''
    }
  }

  async function checkSlot(slot, file, warningsEl, seq) {
    const slotId = slot.id
    try {
      const fd = new FormData()
      fd.append('image', file)
      fd.append('slot', slot.checkSlot)
      const res = await fetch('/api/check', { method: 'POST', body: fd })
      if (checkSeq[slotId] !== seq) return

      if (!res.ok) {
        if (res.status >= 500) {
          stateMap[slotId] = 'offline'
          reasonMap[slotId] = null
          warningsEl.innerHTML = ''
          addWarn(warningsEl, 'Sunucu bağlantısı yok', false)
          updateBtn()
          return
        }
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

      if (typeof data.yaw === 'number' && Number.isFinite(data.yaw)) {
        yawMap[slotId] = data.yaw
      } else {
        delete yawMap[slotId]
      }

      const accepted = isAngleAcceptable(slotId, data)
      stateMap[slotId] = accepted ? 'ok' : 'invalid'
      reasonMap[slotId] = accepted ? null : (data.ok ? 'wrong' : 'noface')

      warningsEl.innerHTML = ''
      const rawWarnings = Array.isArray(data.warnings) ? data.warnings : []
      const visibleWarnings = filterWarnings(slot, rawWarnings, accepted)

      if (data.ok && accepted) {
        const deg = (!slot.noFaceRequired && typeof data.yaw === 'number') ? ` (${Math.abs(data.yaw).toFixed(0)}°)` : ''
        addWarn(warningsEl, `Fotoğraf uygun${deg}`, true)
      }
      visibleWarnings.forEach(w => addWarn(warningsEl, w, false))

      if (!data.ok && slot.optional && !slot.noFaceRequired) {
        addWarn(warningsEl, 'Yüz algılanmadı; daha hafif açı deneyin ya da olmadan devam edin', false)
      } else if (data.ok && !accepted) {
        const deg = typeof data.yaw === 'number' ? `${data.yaw.toFixed(0)}°` : 'belirsiz'
        const extra = data.slot_detected && data.slot_detected !== slotId
          ? `Bu fotoğraf "${labelOf(data.slot_detected)}" yönünde (${deg})`
          : `Yön bu alanla ters (${deg})`
        if (!visibleWarnings.some(w => w.includes('gibi görünüyor'))) {
          addWarn(warningsEl, extra, false)
        }
      }
      updateBtn()
    } catch {
      if (checkSeq[slotId] !== seq) return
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
    faceId.stop()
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
      if (mode === 'video') {
        fd.append('video', videoFile)
      } else {
        REQUIRED_SLOTS.forEach(s => fd.append(s.id, fileMap[s.id]))
        OPTIONAL_SLOTS.forEach(s => {
          if (fileMap[s.id] && stateMap[s.id] !== 'invalid') {
            fd.append(s.id, fileMap[s.id])
          }
        })
        if (videoFile) fd.append('video', videoFile)
      }
      stepEl.textContent = mode === 'video'
        ? 'Videodan açılar seçiliyor, model oluşturuluyor…'
        : videoFile ? 'Model oluşturuluyor (video dahil)…' : 'Model oluşturuluyor…'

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
