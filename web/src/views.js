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
#view-bar {
  position: fixed; bottom: 18px; left: 50%; transform: translateX(-50%);
  display: flex; gap: 8px; z-index: 50;
}
.view-btn {
  padding: 6px 13px; background: rgba(20,20,40,.8); color: #adf;
  border: 1px solid #335; border-radius: 6px; font-size: .8rem;
  cursor: pointer; font-family: system-ui; transition: background .15s;
  backdrop-filter: blur(4px);
}
.view-btn:hover  { background: rgba(40,80,160,.8); border-color: #5af; }
.view-btn.active { background: rgba(30,60,140,.9); border-color: #5af; color: #fff; }
`

export function buildViewBar(onSelect) {
  const style = document.createElement('style')
  style.textContent = BAR_STYLE
  document.head.appendChild(style)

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

  document.body.appendChild(bar)

  function setActive(id) {
    Object.values(btns).forEach(b => b.classList.remove('active'))
    btns[id]?.classList.add('active')
  }

  setActive('front')

  return { bar, setActive }
}
