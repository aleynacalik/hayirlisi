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
`

export class CompareRenderer {
  constructor(renderer, scene, camera) {
    this.renderer  = renderer
    this.scene     = scene
    this.camera    = camera
    this.mode      = 'off'
    this._leftRenderer = null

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
    this.mode = mode

    if (mode !== 'off') {
      // Ana canvas'ı sağ panele taşı
      const mainCanvas = this.renderer.domElement
      this._rightPanel.appendChild(mainCanvas)
      this._cmpWrap.classList.add('active')
      this._ensureLeftRenderer()

      // Sol renderer boyutunu ayarla
      requestAnimationFrame(() => this._syncLeftSize())

      // Kamera en-boy oranını güncelle (sağ panel yarı genişlikte)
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
    } else {
      // Ana canvas'ı geri taşı
      this._cmpWrap.classList.remove('active')
      this._wrap.insertBefore(this.renderer.domElement, this._cmpWrap)
      if (this._ro) { this._ro.disconnect(); this._ro = null }

      // Boyutu sıfırla
      const w = this._wrap.clientWidth
      const h = this._wrap.clientHeight
      if (w > 0 && h > 0) {
        this.renderer.setSize(w, h, false)
        this.camera.aspect = w / h
        this.camera.updateProjectionMatrix()
      }
    }
  }

  render(activeMesh) {
    if (this.mode === 'off' || !activeMesh) {
      this.renderer.setScissorTest(false)
      this.renderer.render(this.scene, this.camera)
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
}
