import * as THREE from 'three'

const D = 0.28          // kameradan yüze mesafe (metre)
const SIN45 = Math.SQRT2 / 2

export const VIEW_DEFS = {
  front:   { label: 'Ön',      offset: [0,           0,  D],      up: [0, 1, 0] },
  right45: { label: 'Sağ 45°', offset: [D * SIN45,   0,  D * SIN45], up: [0, 1, 0] },
  left45:  { label: 'Sol 45°', offset: [-D * SIN45,  0,  D * SIN45], up: [0, 1, 0] },
  right90: { label: 'Sağ',     offset: [D,            0,  0],      up: [0, 1, 0] },
  left90:  { label: 'Sol',     offset: [-D,           0,  0],      up: [0, 1, 0] },
  bottom:  { label: 'Alt',     offset: [0,           -D * 0.7,  D * 0.3], up: [0, 0, -1] },
}

const LERP_SPEED = 0.10   // her frame'de hedefe bu kadar yaklaş (0-1)

/**
 * Kamera animasyon yöneticisi.
 * animate() döngüsünde her frame tick() çağrılmalı.
 */
export class CameraAnimator {
  constructor(camera, controls) {
    this.camera   = camera
    this.controls = controls
    this._targetPos = camera.position.clone()
    this._targetLook = controls.target.clone()
    this._animating = false
    // Kullanıcı kamerayı tutunca animasyonu durdur, kullanıcıyla çekişme
    this.controls.addEventListener('start', () => {
      this._animating = false
    })
  }

  /** view: VIEW_DEFS anahtarı; faceCenter: THREE.Vector3 (metre) */
  goTo(viewId, faceCenter) {
    const def = VIEW_DEFS[viewId]
    if (!def) return
    const [ox, oy, oz] = def.offset
    this._targetPos  = faceCenter.clone().add(new THREE.Vector3(ox, oy, oz))
    this._targetLook = faceCenter.clone()
    this._animating  = true
  }

  tick() {
    if (!this._animating) return
    this.camera.position.lerp(this._targetPos, LERP_SPEED)
    this.controls.target.lerp(this._targetLook, LERP_SPEED)
    this.controls.update()

    if (
      this.camera.position.distanceTo(this._targetPos) < 0.0005 &&
      this.controls.target.distanceTo(this._targetLook) < 0.0005
    ) {
      this.camera.position.copy(this._targetPos)
      this.controls.target.copy(this._targetLook)
      this.controls.update()
      this._animating = false
    }
  }
}

// --- Görünüm butonu çubuğu ---
const BAR_STYLE = `
#view-controls {
  display: flex; align-items: center; justify-content: center;
  gap: 8px; flex-wrap: wrap;
}
#view-bar, #cam-mode-bar {
  display: flex; gap: 2px;
  background: #f2f2f7; border-radius: 20px; padding: 3px;
  border: 1px solid #e5e5ea;
}
.view-btn, .mode-btn {
  padding: 5px 14px; background: transparent; color: #8e8e93;
  border: none; border-radius: 16px; font-size: .72rem;
  cursor: pointer; font-family: system-ui; transition: all .18s;
  letter-spacing: .02em;
}
.view-btn:hover, .mode-btn:hover { color: #3a3a3c; }
.view-btn.active { background: #fff; color: #1d1d1f; box-shadow: 0 1px 3px rgba(0,0,0,.08); }
.mode-btn { padding: 5px 11px; }
.mode-btn.active { background: #1d1d1f; color: #fff; box-shadow: 0 1px 3px rgba(0,0,0,.12); }
`

export function buildViewBar(onSelect, onModeChange) {
  const style = document.createElement('style')
  style.textContent = BAR_STYLE
  document.head.appendChild(style)

  const controls = document.createElement('div')
  controls.id = 'view-controls'

  const bar = document.createElement('div')
  bar.id = 'view-bar'

  const btns = {}
  Object.entries(VIEW_DEFS).forEach(([id, def]) => {
    const btn = document.createElement('button')
    btn.className = 'view-btn'
    btn.textContent = def.label
    btn.dataset.view = id
    btn.addEventListener('click', () => {
      setActive(id)
      onSelect(id)
    })
    bar.appendChild(btn)
    btns[id] = btn
  })

  // Otomatik / Manuel açı geçiş anahtarı
  let autoMode = true
  const modeBar = document.createElement('div')
  modeBar.id = 'cam-mode-bar'

  const btnAuto = document.createElement('button')
  btnAuto.className = 'mode-btn active'
  btnAuto.textContent = 'Otomatik'
  btnAuto.title = 'Araç seçince önerilen açıya otomatik geçer'

  const btnManual = document.createElement('button')
  btnManual.className = 'mode-btn'
  btnManual.textContent = 'Manuel'
  btnManual.title = 'Seçtiğin açıda sabit kalır, araç seçince dönmez'

  function setAutoMode(next, notify = false) {
    if (autoMode === next) return
    autoMode = next
    btnAuto.classList.toggle('active', autoMode)
    btnManual.classList.toggle('active', !autoMode)
    if (notify) onModeChange?.(autoMode)
  }

  btnAuto.addEventListener('click', () => setAutoMode(true, true))
  btnManual.addEventListener('click', () => setAutoMode(false, true))
  modeBar.append(btnAuto, btnManual)

  controls.append(bar, modeBar)

  const wrap = document.getElementById('view-bar-wrap')
  if (wrap) wrap.appendChild(controls)
  else document.body.appendChild(controls)

  function setActive(id) {
    Object.values(btns).forEach(b => b.classList.remove('active'))
    btns[id]?.classList.add('active')
    const label = document.getElementById('current-view-label')
    if (label) label.textContent = VIEW_DEFS[id]?.label ?? ''
  }

  setActive('front')

  return { bar: controls, setActive, isAutoMode: () => autoMode, setAutoMode }
}
