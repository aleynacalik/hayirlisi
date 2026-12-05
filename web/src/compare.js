import * as THREE from 'three'

const COMPARE_STYLE = `
#compare-wrap {
  position: absolute; inset: 0;
  display: none; gap: 2px; background: #e5e5ea;
}
#compare-wrap.active { display: flex; }
#compare-panel {
  flex: 1; position: relative; overflow: hidden; min-width: 0;
}
#compare-panel canvas { display: block; width: 100% !important; height: 100% !important; }
.cmp-label {
  position: absolute; top: 12px; left: 50%; transform: translateX(-50%);
  font-size: .68rem; background: rgba(255,255,255,.9); color: #3a3a3c;
  padding: 4px 14px; border-radius: 20px; z-index: 10;
  font-family: system-ui; border: 1px solid #e5e5ea;
  letter-spacing: .06em; text-transform: uppercase;
  box-shadow: 0 1px 4px rgba(0,0,0,.08); pointer-events: none;
  white-space: nowrap;
}
#curtain-overlay {
  position: absolute; inset: 0; display: none; z-index: 20;
  pointer-events: none;
}
#curtain-overlay.active { display: block; }
#curtain-divider {
  position: absolute; top: 0; bottom: 0; width: 2px;
  background: rgba(255,255,255,.9); transform: translateX(-50%);
  pointer-events: auto; cursor: ew-resize; touch-action: none;
  box-shadow: 0 0 0 1px rgba(0,0,0,.08);
}
#curtain-handle {
  position: absolute; top: 50%; left: 50%;
  width: 34px; height: 34px; border-radius: 50%;
  background: rgba(255,255,255,.95); color: #1d1d1f;
  border: 1px solid #e5e5ea; transform: translate(-50%, -50%);
  display: flex; align-items: center; justify-content: center;
  font-size: .9rem; font-family: ui-monospace, Menlo, monospace;
  box-shadow: 0 2px 8px rgba(0,0,0,.15); user-select: none;
}
.curtain-tag {
  position: absolute; top: 12px;
  font-size: .64rem; background: rgba(255,255,255,.9); color: #3a3a3c;
  padding: 3px 10px; border-radius: 20px;
  font-family: system-ui; border: 1px solid #e5e5ea;
  letter-spacing: .06em; text-transform: uppercase;
  box-shadow: 0 1px 4px rgba(0,0,0,.08);
}
.curtain-tag.left  { left: 14px; }
.curtain-tag.right { right: 14px; }
`

export class CompareRenderer {
  constructor(renderer, scene, camera) {
    this.renderer  = renderer
    this.scene     = scene
    this.camera    = camera
    this.mode      = 'off'
    this._leftRenderer = null
    this._curtainPos  = 0.5

    this._buildDOM()
  }

  _buildDOM() {
    const style = document.createElement('style')
    style.textContent = COMPARE_STYLE
    document.head.appendChild(style)

    this._wrap = document.getElementById('canvas-wrap')

    // Compare container — iki panel yan yana
    this._cmpWrap = document.createElement('div')
    this._cmpWrap.id = 'compare-wrap'

    // Sol panel (orijinal) — yeni canvas + renderer
    this._leftPanel = document.createElement('div')
    this._leftPanel.id = 'compare-panel'
    const lblL = document.createElement('div')
    lblL.className = 'cmp-label'
    lblL.textContent = 'Orijinal'
    this._leftCanvas = document.createElement('canvas')
    this._leftPanel.append(lblL, this._leftCanvas)

    // Sağ panel (değiştirilmiş) — ana canvas'ı buraya taşı
    this._rightPanel = document.createElement('div')
    this._rightPanel.id = 'compare-panel'
    const lblR = document.createElement('div')
    lblR.className = 'cmp-label'
    lblR.textContent = 'Düzenlenmiş'
    this._rightPanel.append(lblR)

    this._cmpWrap.append(this._leftPanel, this._rightPanel)
    this._wrap.appendChild(this._cmpWrap)

    // Perde (curtain) overlay — ana canvas üzerinde sürüklenebilir dikey ayırıcı
    this._curtain = document.createElement('div')
    this._curtain.id = 'curtain-overlay'
    const divider = document.createElement('div')
    divider.id = 'curtain-divider'
    divider.style.left = `${this._curtainPos * 100}%`
    const handle = document.createElement('div')
    handle.id = 'curtain-handle'
    handle.textContent = '⇆'
    divider.appendChild(handle)
    const tagL = document.createElement('div')
    tagL.className = 'curtain-tag left'
    tagL.textContent = 'Orijinal'
    const tagR = document.createElement('div')
    tagR.className = 'curtain-tag right'
    tagR.textContent = 'Düzenlenmiş'
    this._curtain.append(tagL, tagR, divider)
    this._wrap.appendChild(this._curtain)
    this._curtainDivider = divider

    // Sürükleme
    let dragging = false
    const onMove = e => {
      if (!dragging) return
      const rect = this._wrap.getBoundingClientRect()
      const x = (e.clientX ?? e.touches?.[0]?.clientX) - rect.left
      this._curtainPos = Math.max(0.02, Math.min(0.98, x / rect.width))
      divider.style.left = `${this._curtainPos * 100}%`
    }
    divider.addEventListener('pointerdown', e => {
      dragging = true
      divider.setPointerCapture(e.pointerId)
      e.preventDefault()
    })
    const stopDrag = e => {
      dragging = false
      if (divider.hasPointerCapture?.(e.pointerId)) {
        divider.releasePointerCapture(e.pointerId)
      }
    }
    divider.addEventListener('pointermove', onMove)
    divider.addEventListener('pointerup', stopDrag)
    divider.addEventListener('pointercancel', stopDrag)
  }

  _ensureLeftRenderer() {
    if (this._leftRenderer) return
    this._leftRenderer = new THREE.WebGLRenderer({
      canvas: this._leftCanvas,
      antialias: true,
    })
    this._leftRenderer.setPixelRatio(window.devicePixelRatio)
    this._leftRenderer.outputColorSpace = THREE.SRGBColorSpace
    this._syncLeftSize()
  }

  _syncLeftSize() {
    if (!this._leftRenderer) return
    const w = this._leftPanel.clientWidth
    const h = this._leftPanel.clientHeight
    if (w > 0 && h > 0) this._leftRenderer.setSize(w, h, false)
  }

  setMode(mode) {
    const prev = this.mode
    this.mode = mode

    // split -> başka moda: canvası tam ekrana geri al
    if (prev === 'split' && mode !== 'split') {
      this._cmpWrap.classList.remove('active')
      this._wrap.insertBefore(this.renderer.domElement, this._cmpWrap)
      if (this._ro) { this._ro.disconnect(); this._ro = null }
      const w = this._wrap.clientWidth
      const h = this._wrap.clientHeight
      if (w > 0 && h > 0) {
        this.renderer.setSize(w, h, false)
        this.camera.aspect = w / h
        this.camera.updateProjectionMatrix()
      }
    }

    // Perde görünürlüğü
    this._curtain.classList.toggle('active', mode === 'curtain')

    if (mode === 'split') {
      const mainCanvas = this.renderer.domElement
      this._rightPanel.appendChild(mainCanvas)
      this._cmpWrap.classList.add('active')
      this._ensureLeftRenderer()
      requestAnimationFrame(() => this._syncLeftSize())

      const updateAspect = () => {
        const w = this._rightPanel.clientWidth
        const h = this._rightPanel.clientHeight
        if (w > 0 && h > 0) {
          this.renderer.setSize(w, h, false)
          this.camera.aspect = w / h
          this.camera.updateProjectionMatrix()
          this._syncLeftSize()
          this._leftRenderer.setSize(w, h, false)
          this._leftCamera = this.camera.clone()
          this._leftCamera.aspect = w / h
          this._leftCamera.updateProjectionMatrix()
        }
      }
      this._ro = new ResizeObserver(updateAspect)
      this._ro.observe(this._rightPanel)
      updateAspect()
    }
  }

  render(activeMesh) {
    if (this.mode === 'off' || !activeMesh) {
      this.renderer.setScissorTest(false)
      this.renderer.render(this.scene, this.camera)
      return
    }

    if (this.mode === 'curtain') {
      this._renderCurtain(activeMesh)
      return
    }

    if (!this._leftRenderer) {
      this.renderer.setScissorTest(false)
      this.renderer.render(this.scene, this.camera)
      return
    }

    const { geometry, basePositions, baseNormals } = activeMesh

    // Mevcut (değiştirilmiş) pozisyonları sakla
    const modified        = new Float32Array(geometry.attributes.position.array)
    const modifiedNormals = geometry.attributes.normal
      ? new Float32Array(geometry.attributes.normal.array)
      : null

    // Sol: orijinal — pozisyonları geçici olarak sıfırla
    geometry.attributes.position.array.set(basePositions)
    geometry.attributes.position.needsUpdate = true
    if (modifiedNormals && baseNormals) {
      geometry.attributes.normal.array.set(baseNormals)
      geometry.attributes.normal.needsUpdate = true
    }

    // Kamera matrisini sola kopyala
    if (!this._leftCamera) {
      this._leftCamera = this.camera.clone()
    }
    this._leftCamera.position.copy(this.camera.position)
    this._leftCamera.quaternion.copy(this.camera.quaternion)
    this._leftCamera.aspect = this._leftPanel.clientWidth / (this._leftPanel.clientHeight || 1)
    this._leftCamera.updateProjectionMatrix()

    this._leftRenderer.render(this.scene, this._leftCamera)

    // Sağ: değiştirilmiş — pozisyonları geri yükle
    geometry.attributes.position.array.set(modified)
    geometry.attributes.position.needsUpdate = true
    if (modifiedNormals && baseNormals) {
      geometry.attributes.normal.array.set(modifiedNormals)
      geometry.attributes.normal.needsUpdate = true
    }

    this.renderer.setScissorTest(false)
    this.renderer.render(this.scene, this.camera)
  }

  // Tek canvas, iki geçiş: önce düzenlenmişi tam canvasa, sonra sol şeride
  // scissor ile orijinali bastırırız. Sağ taraf düzenlenmiş kalır.
  // NOT: three.js setScissor CSS piksel bekler; içinde pixelRatio ile çarpar.
  _renderCurtain(activeMesh) {
    const { geometry, basePositions, baseNormals } = activeMesh
    const modified = new Float32Array(geometry.attributes.position.array)
    const modifiedNormals = geometry.attributes.normal
      ? new Float32Array(geometry.attributes.normal.array)
      : null

    const size = new THREE.Vector2()
    this.renderer.getSize(size)
    const W = size.x
    const H = size.y
    const splitX = this._curtainPos * W

    this.renderer.setScissorTest(false)

    // 1. Düzenlenmişi tam canvasa çiz (pozisyonlar zaten modified).
    this.renderer.render(this.scene, this.camera)

    // 2. Pozisyonları orijinale çevir, scissor ile sadece sol şeridi yeniden çiz.
    geometry.attributes.position.array.set(basePositions)
    geometry.attributes.position.needsUpdate = true
    if (modifiedNormals && baseNormals) {
      geometry.attributes.normal.array.set(baseNormals)
      geometry.attributes.normal.needsUpdate = true
    }

    this.renderer.setScissorTest(true)
    this.renderer.setScissor(0, 0, splitX, H)
    this.renderer.render(this.scene, this.camera)
    this.renderer.setScissorTest(false)

    // 3. Geometriyi düzenlenmiş haline geri döndür.
    geometry.attributes.position.array.set(modified)
    geometry.attributes.position.needsUpdate = true
    if (modifiedNormals && baseNormals) {
      geometry.attributes.normal.array.set(modifiedNormals)
      geometry.attributes.normal.needsUpdate = true
    }
  }
}
