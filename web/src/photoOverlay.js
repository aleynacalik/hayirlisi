// Fotoğraf–model üst üste görünümü: yüklenen fotoğraf arkada, model sunucunun o fotoğraf için
// oturttuğu kamerayla üstte çizilir. Jüri modeli gerçek yüzle aynı açıdan karşılaştırabilir.
//
// Sunucu kamerası ortografiktir (server/reconstruction.py photo_views):
//   u = s·(R·X)x + tx,  v = −s·(R·X)y + ty   (piksel, v aşağı doğru)
// Three.js'te: kamera dönüşü R, görüş kutusu piksel sınırlarından metreye çevrilir.

import * as THREE from 'three'

const STYLE = `
#photo-overlay {
  position: fixed; inset: 0; z-index: 300; display: none;
  background: rgba(10,10,12,.94); flex-direction: column; align-items: center;
  font-family: system-ui, -apple-system, sans-serif; color: #fff;
}
#photo-overlay.open { display: flex; }
.po-bar {
  width: 100%; display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
  padding: 12px 18px; box-sizing: border-box; border-bottom: 1px solid rgba(255,255,255,.08);
}
.po-title { font-size: .9rem; font-weight: 600; letter-spacing: .02em; margin-right: 6px; }
.po-views { display: flex; gap: 6px; flex-wrap: wrap; }
.po-view {
  padding: 6px 12px; border-radius: 8px; border: 1px solid rgba(255,255,255,.18);
  background: transparent; color: rgba(255,255,255,.75); font-size: .76rem; cursor: pointer;
}
.po-view.active { background: #fff; color: #1d1d1f; border-color: #fff; }
.po-slider { display: flex; align-items: center; gap: 8px; font-size: .74rem; color: rgba(255,255,255,.7); }
.po-slider input { width: 160px; }
.po-close {
  margin-left: auto; padding: 6px 16px; border-radius: 8px; border: 1px solid rgba(255,255,255,.3);
  background: transparent; color: #fff; font-size: .78rem; cursor: pointer;
}
.po-stage-wrap { flex: 1; width: 100%; display: flex; align-items: center; justify-content: center; min-height: 0; padding: 14px; box-sizing: border-box; }
.po-stage { position: relative; box-shadow: 0 8px 40px rgba(0,0,0,.5); }
.po-stage img, .po-stage canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.po-hint { font-size: .7rem; color: rgba(255,255,255,.45); padding: 0 0 12px; text-align: center; }
`

// Sunucu kamerasından Three.js ortografik kamerası. Yalnız test ve dışarıdan kullanım için dışa açık.
export function cameraFromView(view, near = 0.001, far = 10) {
  const { R, s, t, width: w, height: h } = view
  const cam = new THREE.OrthographicCamera(-t[0] / s, (w - t[0]) / s, t[1] / s, (t[1] - h) / s, near, far)
  // Kamera uzayı c = R·X; Three.js kamerası −z'ye bakar, sunucuda da kameraya bakan yüz +z'dir.
  // Dünya matrisi M = [Rᵀ | Rᵀ·(0,0,D)] → görüş matrisi [R | −(0,0,D)]: x, y aynen korunur.
  const D = 1
  const M = new THREE.Matrix4().set(
    R[0][0], R[1][0], R[2][0], R[2][0] * D,
    R[0][1], R[1][1], R[2][1], R[2][1] * D,
    R[0][2], R[1][2], R[2][2], R[2][2] * D,
    0, 0, 0, 1,
  )
  cam.matrixAutoUpdate = false
  cam.matrix.copy(M)
  cam.updateMatrixWorld(true)
  return cam
}

export class PhotoOverlay {
  constructor(scene) {
    this.scene = scene
    this.views = []
    this.current = 0
    this.opacity = 0.55
    this._renderer = null
    this._build()
  }

  _build() {
    const style = document.createElement('style')
    style.textContent = STYLE
    document.head.appendChild(style)

    this.root = document.createElement('div')
    this.root.id = 'photo-overlay'

    const bar = document.createElement('div')
    bar.className = 'po-bar'
    const title = document.createElement('div')
    title.className = 'po-title'
    title.textContent = 'Fotoğrafla Kıyasla'
    this.viewsEl = document.createElement('div')
    this.viewsEl.className = 'po-views'

    const slider = document.createElement('label')
    slider.className = 'po-slider'
    slider.append('Fotoğraf')
    this.range = document.createElement('input')
    this.range.type = 'range'
    this.range.min = '0'
    this.range.max = '100'
    this.range.value = String(Math.round(this.opacity * 100))
    this.range.setAttribute('aria-label', 'Model görünürlüğü')
    this.range.addEventListener('input', () => {
      this.opacity = Number(this.range.value) / 100
      this.canvas.style.opacity = String(this.opacity)
    })
    slider.append(this.range, 'Model')

    const close = document.createElement('button')
    close.type = 'button'
    close.className = 'po-close'
    close.textContent = 'Kapat'
    close.addEventListener('click', () => this.close())

    bar.append(title, this.viewsEl, slider, close)

    const wrap = document.createElement('div')
    wrap.className = 'po-stage-wrap'
    this.stageWrap = wrap
    this.stage = document.createElement('div')
    this.stage.className = 'po-stage'
    this.img = document.createElement('img')
    this.img.alt = 'Yüklenen fotoğraf'
    this.canvas = document.createElement('canvas')
    this.canvas.style.opacity = String(this.opacity)
    this.stage.append(this.img, this.canvas)
    wrap.appendChild(this.stage)

    const hint = document.createElement('div')
    hint.className = 'po-hint'
    hint.textContent = 'Model, sunucunun bu fotoğraf için bulduğu kamerayla çizilir. Burun araçlarındaki değişiklikler de görünür.'

    this.root.append(bar, wrap, hint)
    document.body.appendChild(this.root)

    window.addEventListener('keydown', e => { if (e.key === 'Escape' && this.isOpen) this.close() })
    new ResizeObserver(() => { if (this.isOpen) this._layout() }).observe(wrap)
  }

  get isOpen() { return this.root.classList.contains('open') }
  get available() { return this.views.length > 0 }

  setViews(views) {
    this.views = Array.isArray(views) ? views.filter(v => v?.image && v?.R && v?.s > 0) : []
    this.current = 0
    this.viewsEl.innerHTML = ''
    this.views.forEach((v, i) => {
      const b = document.createElement('button')
      b.type = 'button'
      b.className = 'po-view'
      b.textContent = v.label || v.view
      b.addEventListener('click', () => this.show(i))
      this.viewsEl.appendChild(b)
    })
  }

  open() {
    if (!this.available) return
    if (!this._renderer) {
      this._renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: true })
      this._renderer.outputColorSpace = THREE.SRGBColorSpace
      this._renderer.setClearColor(0x000000, 0)
    }
    this.root.classList.add('open')
    this.show(this.current)
  }

  close() { this.root.classList.remove('open') }

  show(i) {
    this.current = Math.max(0, Math.min(i, this.views.length - 1))
    ;[...this.viewsEl.children].forEach((b, k) => b.classList.toggle('active', k === this.current))
    const view = this.views[this.current]
    this.img.src = view.image
    this._layout()
  }

  // Sahneyi (model düzenlemeleri dahil) seçili fotoğrafın kamerasıyla yeniden çizer.
  render() {
    if (!this.isOpen || !this._renderer) return
    const view = this.views[this.current]
    const cam = cameraFromView(view)
    const bg = this.scene.background
    this.scene.background = null
    this._renderer.render(this.scene, cam)
    this.scene.background = bg
  }

  _layout() {
    const view = this.views[this.current]
    if (!view) return
    const W = this.stageWrap.clientWidth - 28
    const H = this.stageWrap.clientHeight - 28
    if (W <= 0 || H <= 0) return
    const k = Math.min(W / view.width, H / view.height)
    const w = Math.floor(view.width * k), h = Math.floor(view.height * k)
    this.stage.style.width = `${w}px`
    this.stage.style.height = `${h}px`
    this._renderer.setPixelRatio(window.devicePixelRatio)
    this._renderer.setSize(w, h, false)
    this.render()
  }
}
