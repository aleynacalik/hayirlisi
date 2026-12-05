// F8: Yan yana / F9: Perde karşılaştırma
// Her render döngüsünde renderCompare() çağrılır.
// Geometriyi iki kez çizer: sol = orijinal, sağ = değiştirilmiş.

const DIVIDER_STYLE = `
#divider-line {
  position: fixed; top: 0; bottom: 0; width: 1px;
  background: rgba(255,255,255,.2); cursor: ew-resize;
  display: none; z-index: 60; transform: translateX(-50%);
}
#divider-line::after {
  content: '⟺'; position: absolute; top: 50%;
  left: 50%; transform: translate(-50%,-50%);
  color: rgba(255,255,255,.5); font-size: .85rem; white-space: nowrap;
  background: #111; padding: 6px 12px; border-radius: 20px;
  border: 1px solid rgba(255,255,255,.12);
}
#compare-label-l, #compare-label-r {
  position: fixed; top: 14px; font-size: .68rem;
  background: rgba(0,0,0,.7); color: rgba(255,255,255,.4);
  padding: 4px 14px; border-radius: 20px; display: none; z-index: 60;
  font-family: system-ui; border: 1px solid rgba(255,255,255,.1);
  letter-spacing: .06em; text-transform: uppercase;
}
#compare-label-l { left: 50%; transform: translateX(-100%) translateX(-16px); }
#compare-label-r { left: 50%; transform: translateX(16px); }
#split-line {
  position: fixed; top: 0; bottom: 0; left: 50%; width: 1px;
  background: rgba(255,255,255,.12); pointer-events: none;
  display: none; z-index: 55;
}
`

export class CompareRenderer {
  constructor(renderer, scene, camera) {
    this.renderer = renderer
    this.scene    = scene
    this.camera   = camera
    this.mode     = 'off'    // 'off' | 'split' | 'curtain'
    this.dividerX = 0.5      // 0-1 normalized, perde konumu

    this._buildDOM()
    this._savedPos = null    // karşılaştırma sırasında modified positions saklanır
  }

  _buildDOM() {
    const style = document.createElement('style')
    style.textContent = DIVIDER_STYLE
    document.head.appendChild(style)

    this._divider = document.createElement('div')
    this._divider.id = 'divider-line'
    document.body.appendChild(this._divider)

    this._splitLine = document.createElement('div')
    this._splitLine.id = 'split-line'
    document.body.appendChild(this._splitLine)

    this._labelL = document.createElement('div')
    this._labelL.id = 'compare-label-l'
    this._labelL.textContent = 'Orijinal'
    document.body.appendChild(this._labelL)

    this._labelR = document.createElement('div')
    this._labelR.id = 'compare-label-r'
    this._labelR.textContent = 'Düzenlenmiş'
    document.body.appendChild(this._labelR)

    // Perde sürükleme
    let dragging = false
    this._divider.addEventListener('pointerdown', e => {
      dragging = true
      this._divider.setPointerCapture(e.pointerId)
    })
    this._divider.addEventListener('pointermove', e => {
      if (!dragging) return
      this.dividerX = Math.max(0.1, Math.min(0.9, e.clientX / window.innerWidth))
      this._divider.style.left = `${this.dividerX * 100}%`
    })
    this._divider.addEventListener('pointerup', () => { dragging = false })
  }

  setMode(mode) {
    this.mode = mode
    const showDivider  = mode === 'curtain'
    const showSplitLine = mode === 'split'
    const showLabels   = mode !== 'off'
    this._divider.style.display   = showDivider   ? 'block' : 'none'
    this._splitLine.style.display = showSplitLine ? 'block' : 'none'
    this._labelL.style.display    = showLabels    ? 'block' : 'none'
    this._labelR.style.display    = showLabels    ? 'block' : 'none'
    if (showDivider) this._divider.style.left = `${this.dividerX * 100}%`
  }

  /**
   * Her animate() frame'inde çağrılır.
   * activeMesh: { geometry, basePositions, baseNormals }
   */
  render(activeMesh) {
    if (this.mode === 'off' || !activeMesh) {
      this.renderer.setScissorTest(false)
      this.renderer.render(this.scene, this.camera)
      return
    }

    const { geometry, basePositions, baseNormals } = activeMesh
    const w = window.innerWidth
    const h = window.innerHeight
    const splitX = this.mode === 'curtain'
      ? Math.round(this.dividerX * w)
      : Math.round(w / 2)

    // Mevcut (değiştirilmiş) pozisyonları sakla
    const modified = new Float32Array(geometry.attributes.position.array)
    const modifiedNormals = new Float32Array(geometry.attributes.normal.array)

    this.renderer.setScissorTest(true)

    // Sol: orijinal
    geometry.attributes.position.array.set(basePositions)
    geometry.attributes.position.needsUpdate = true
    geometry.attributes.normal.array.set(baseNormals)
    geometry.attributes.normal.needsUpdate = true
    this.renderer.setViewport(0, 0, w, h)
    this.renderer.setScissor(0, 0, splitX, h)
    this.renderer.render(this.scene, this.camera)

    // Sağ: değiştirilmiş
    geometry.attributes.position.array.set(modified)
    geometry.attributes.position.needsUpdate = true
    geometry.attributes.normal.array.set(modifiedNormals)
    geometry.attributes.normal.needsUpdate = true
    this.renderer.setScissor(splitX, 0, w - splitX, h)
    this.renderer.render(this.scene, this.camera)

    this.renderer.setScissorTest(false)
  }
}
