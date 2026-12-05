import * as THREE from 'three'

const COMPARE_STYLE = `
#split-overlay, #curtain-overlay {
  position: absolute; inset: 0; display: none; z-index: 20;
  pointer-events: none;
}
#split-overlay.active, #curtain-overlay.active { display: block; }
#split-divider {
  position: absolute; top: 0; bottom: 0; left: 50%; width: 1px;
  background: rgba(255,255,255,.35); transform: translateX(-50%);
}
.cmp-label {
  position: absolute; top: 12px; transform: translateX(-50%);
  font-size: .68rem; background: rgba(24,25,29,.82); color: rgba(255,255,255,.88);
  padding: 4px 14px; border-radius: 20px; z-index: 10;
  font-family: system-ui; border: 1px solid rgba(255,255,255,.14);
  letter-spacing: .06em; text-transform: uppercase;
  box-shadow: 0 2px 8px rgba(0,0,0,.25); pointer-events: none;
  white-space: nowrap;
}
.cmp-label.left  { left: 25%; }
.cmp-label.right { left: 75%; }
#curtain-divider {
  position: absolute; top: 0; bottom: 0; width: 2px;
  background: rgba(255,255,255,.88); transform: translateX(-50%);
  pointer-events: auto; cursor: ew-resize; touch-action: none;
  box-shadow: 0 0 0 1px rgba(0,0,0,.18);
}
#curtain-handle {
  position: absolute; top: 50%; left: 50%;
  width: 34px; height: 34px; border-radius: 50%;
  background: rgba(255,255,255,.94); color: #1d1d1f;
  border: 1px solid rgba(0,0,0,.12); transform: translate(-50%, -50%);
  display: flex; align-items: center; justify-content: center;
  font-size: .9rem; font-family: ui-monospace, Menlo, monospace;
  box-shadow: 0 2px 8px rgba(0,0,0,.25); user-select: none;
}
.curtain-tag {
  position: absolute; top: 12px;
  font-size: .64rem; background: rgba(24,25,29,.82); color: rgba(255,255,255,.88);
  padding: 3px 10px; border-radius: 20px;
  font-family: system-ui; border: 1px solid rgba(255,255,255,.14);
  letter-spacing: .06em; text-transform: uppercase;
  box-shadow: 0 2px 8px rgba(0,0,0,.25);
}
.curtain-tag.left  { left: 14px; }
.curtain-tag.right { right: 14px; }
`

// Tek WebGLRenderer üzerinde hem yan yana (F8) hem perde (F9) karşılaştırma.
// Aynı renderer kullanıldığı için öncesi ve sonrası birebir aynı RoomEnvironment,
// ACESFilmic ton eşleme, gölge ve arka planla çizilir.
export class CompareRenderer {
  constructor(renderer, scene, camera) {
    this.renderer    = renderer
    this.scene       = scene
    this.camera      = camera
    this.mode        = 'off'
    this._curtainPos = 0.5
    this._size       = new THREE.Vector2()
    this._posScratch = null
    this._nrmScratch = null

    this._buildDOM()
  }

  _buildDOM() {
    const style = document.createElement('style')
    style.textContent = COMPARE_STYLE
    document.head.appendChild(style)

    this._wrap = document.getElementById('canvas-wrap')

    // Yan yana (split) overlay — tek canvas iki viewport'a bölünür
    this._splitOverlay = document.createElement('div')
    this._splitOverlay.id = 'split-overlay'
    const splitDiv = document.createElement('div')
    splitDiv.id = 'split-divider'
    const lblL = document.createElement('div')
    lblL.className = 'cmp-label left'
    lblL.textContent = 'Orijinal'
    const lblR = document.createElement('div')
    lblR.className = 'cmp-label right'
    lblR.textContent = 'Düzenlenmiş'
    this._splitOverlay.append(splitDiv, lblL, lblR)
    this._wrap.appendChild(this._splitOverlay)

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

    let dragging = false
    const onMove = e => {
      if (!dragging) return
      const rect = this._wrap.getBoundingClientRect()
      const x = (e.clientX ?? e.touches?.[0]?.clientX) - rect.left
      this._curtainPos = Math.max(0.02, Math.min(0.98, x / rect.width))
      divider.style.left = `${this._curtainPos * 100}%`
    }
    const stopDrag = e => {
      dragging = false
      if (divider.hasPointerCapture?.(e.pointerId)) {
        divider.releasePointerCapture(e.pointerId)
      }
    }
    divider.addEventListener('pointerdown', e => {
      dragging = true
      divider.setPointerCapture(e.pointerId)
      e.preventDefault()
    })
    divider.addEventListener('pointermove', onMove)
    divider.addEventListener('pointerup', stopDrag)
    divider.addEventListener('pointercancel', stopDrag)
  }

  setMode(mode) {
    this.mode = mode
    this._splitOverlay.classList.toggle('active', mode === 'split')
    this._curtain.classList.toggle('active', mode === 'curtain')
  }

  _withOriginal(activeMesh, drawFn) {
    const { geometry, basePositions, baseNormals, mesh, _savedMaterial } = activeMesh
    const posArr = geometry.attributes.position.array
    if (!this._posScratch || this._posScratch.length !== posArr.length) {
      this._posScratch = new Float32Array(posArr.length)
    }
    this._posScratch.set(posArr)

    const nrmAttr = geometry.attributes.normal
    let hasNrm = false
    if (nrmAttr && baseNormals) {
      const nrmArr = nrmAttr.array
      if (!this._nrmScratch || this._nrmScratch.length !== nrmArr.length) {
        this._nrmScratch = new Float32Array(nrmArr.length)
      }
      this._nrmScratch.set(nrmArr)
      hasNrm = true
    }

    // Fark haritası açıksa orijinal tarafta ten dokusunu koru
    const prevMat = (mesh && _savedMaterial) ? mesh.material : null
    if (prevMat) mesh.material = _savedMaterial

    posArr.set(basePositions)
    geometry.attributes.position.needsUpdate = true
    if (hasNrm) {
      nrmAttr.array.set(baseNormals)
      nrmAttr.needsUpdate = true
    }

    try {
      drawFn()
    } finally {
      posArr.set(this._posScratch)
      geometry.attributes.position.needsUpdate = true
      if (hasNrm) {
        nrmAttr.array.set(this._nrmScratch)
        nrmAttr.needsUpdate = true
      }
      if (prevMat) mesh.material = prevMat
    }
  }

  render(activeMesh) {
    this.renderer.getSize(this._size)
    const W = this._size.x
    const H = this._size.y

    if (this.mode === 'off' || !activeMesh || W <= 0 || H <= 0) {
      this.renderer.setScissorTest(false)
      this.renderer.setViewport(0, 0, W, H)
      this.renderer.render(this.scene, this.camera)
      return
    }

    if (this.mode === 'curtain') {
      this._renderCurtain(activeMesh, W, H)
      return
    }

    this._renderSplit(activeMesh, W, H)
  }

  _renderSplit(activeMesh, W, H) {
    const halfW  = Math.floor(W / 2)
    const rightW = W - halfW
    const origAspect = this.camera.aspect

    this.renderer.setScissorTest(true)
    try {
      // Sol yarı: Orijinal
      this.camera.aspect = halfW / H
      this.camera.updateProjectionMatrix()
      this.renderer.setViewport(0, 0, halfW, H)
      this.renderer.setScissor(0, 0, halfW, H)
      this._withOriginal(activeMesh, () => {
        this.renderer.render(this.scene, this.camera)
      })

      // Sağ yarı: Düzenlenmiş
      this.camera.aspect = rightW / H
      this.camera.updateProjectionMatrix()
      this.renderer.setViewport(halfW, 0, rightW, H)
      this.renderer.setScissor(halfW, 0, rightW, H)
      this.renderer.render(this.scene, this.camera)
    } finally {
      this.renderer.setScissorTest(false)
      this.renderer.setViewport(0, 0, W, H)
      this.camera.aspect = origAspect
      this.camera.updateProjectionMatrix()
    }
  }

  // Tek canvas, iki geçiş: önce düzenlenmişi tam canvasa, sonra sol şeride
  // scissor ile orijinali çiz.
  _renderCurtain(activeMesh, W, H) {
    const splitX = this._curtainPos * W

    this.renderer.setViewport(0, 0, W, H)
    this.renderer.setScissorTest(false)
    this.renderer.render(this.scene, this.camera)

    this.renderer.setScissorTest(true)
    this.renderer.setScissor(0, 0, splitX, H)
    try {
      this._withOriginal(activeMesh, () => {
        this.renderer.render(this.scene, this.camera)
      })
    } finally {
      this.renderer.setScissorTest(false)
    }
  }
}
