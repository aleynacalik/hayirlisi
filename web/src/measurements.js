// F15: Ölçüm çizgileri — burun uzunluğu/genişliği/dorsum/projeksiyon mm olarak
// Anchors'tan 3D çizgiler çizer, her çizgiye mesafe etiketi ekler (HTML overlay).

import * as THREE from 'three'

const MEASURES = [
  { id: 'length',     a: 'nasion',    b: 'subnasale', label: 'Uzunluk',    color: 0x1d1d1f },
  { id: 'width',      a: 'alar_l',    b: 'alar_r',    label: 'Genişlik',   color: 0x8e8e93 },
  { id: 'dorsum',     a: 'nasion',    b: 'pronasale', label: 'Sırt',       color: 0x3a3a3c },
  { id: 'projection', a: 'subnasale', b: 'pronasale', label: 'Projeksiyon', color: 0x6e6e73 },
]

const LABEL_STYLE = `
#measure-overlay {
  position: absolute; inset: 0; pointer-events: none;
  display: none; z-index: 40;
}
#measure-overlay.active { display: block; }
.measure-label {
  position: absolute; transform: translate(-50%, -50%);
  background: rgba(255,255,255,.92); color: #1d1d1f;
  padding: 2px 8px; border-radius: 10px; font-size: .64rem;
  font-family: ui-monospace, Menlo, monospace;
  border: 1px solid #e5e5ea; white-space: nowrap;
  font-variant-numeric: tabular-nums; letter-spacing: .02em;
  box-shadow: 0 1px 3px rgba(0,0,0,.08);
}
`

export class MeasurementOverlay {
  constructor(scene, camera, renderer) {
    this.scene = scene
    this.camera = camera
    this.renderer = renderer
    this.active = false
    this.anchors = null
    this._activeMesh = null
    this._anchorVerts = {}
    this._group = new THREE.Group()
    this._group.visible = false
    scene.add(this._group)
    this._lines = {}
    this._labels = {}
    this._buildDOM()
  }

  _buildDOM() {
    const style = document.createElement('style')
    style.textContent = LABEL_STYLE
    document.head.appendChild(style)

    const wrap = document.getElementById('canvas-wrap') ?? document.body
    this._overlay = document.createElement('div')
    this._overlay.id = 'measure-overlay'
    wrap.appendChild(this._overlay)

    for (const m of MEASURES) {
      const el = document.createElement('div')
      el.className = 'measure-label'
      el.dataset.id = m.id
      el.textContent = `${m.label}: —`
      this._overlay.appendChild(el)
      this._labels[m.id] = el
    }
  }

  setAnchors(anchors) {
    this.anchors = anchors
    this._rebuildAnchorVerts()
    this._rebuildLines()
  }

  setMesh(activeMesh) {
    this._activeMesh = activeMesh
    this._rebuildAnchorVerts()
    this._rebuildLines()
  }

  // Her anchor'ı base mesh'teki en yakın köşeye eşle; deformasyonda köşe hareket
  // ettikçe anchor da hareket etsin (mm değerleri slider'a göre güncellensin).
  _rebuildAnchorVerts() {
    this._anchorVerts = {}
    if (!this._activeMesh || !this.anchors) return
    const base = this._activeMesh.basePositions
    for (const [name, point] of Object.entries(this.anchors)) {
      if (!point) continue
      if (point[0] === 0 && point[1] === 0 && point[2] === 0) continue
      let best = -1, bestD = Infinity
      for (let i = 0; i < base.length; i += 3) {
        const dx = base[i]     - point[0]
        const dy = base[i + 1] - point[1]
        const dz = base[i + 2] - point[2]
        const d  = dx * dx + dy * dy + dz * dz
        if (d < bestD) { bestD = d; best = i / 3 }
      }
      if (best >= 0) this._anchorVerts[name] = best
    }
  }

  // Deforme mesh'teki güncel anchor pozisyonu (yoksa base anchor).
  _liveAnchor(name) {
    const base = this.anchors?.[name]
    if (!base) return null
    const vi = this._anchorVerts[name]
    if (vi == null || !this._activeMesh) return base
    const pos = this._activeMesh.geometry.attributes.position.array
    const i = vi * 3
    return [pos[i], pos[i + 1], pos[i + 2]]
  }

  _rebuildLines() {
    // Mevcut çizgileri temizle
    while (this._group.children.length) {
      const c = this._group.children[0]
      this._group.remove(c)
      c.geometry?.dispose?.()
      c.material?.dispose?.()
    }
    this._lines = {}

    if (!this.anchors) return

    for (const m of MEASURES) {
      const a = this._liveAnchor(m.a)
      const b = this._liveAnchor(m.b)
      if (!a || !b) continue
      const geom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(...a),
        new THREE.Vector3(...b),
      ])
      const mat = new THREE.LineBasicMaterial({
        color: m.color, transparent: true, opacity: .55, depthTest: false,
      })
      const line = new THREE.Line(geom, mat)
      line.renderOrder = 999
      this._group.add(line)
      this._lines[m.id] = line
    }
  }

  setActive(active) {
    this.active = active
    this._group.visible = active
    this._overlay.classList.toggle('active', active)
  }

  // Her frame: 3D çizgi uçlarını ekrana yansıt, etiketi konumlandır ve mm yaz
  tick() {
    if (!this.active || !this.anchors) return
    const canvas = this.renderer.domElement
    const w = canvas.clientWidth
    const h = canvas.clientHeight
    const v = new THREE.Vector3()

    for (const m of MEASURES) {
      const a = this._liveAnchor(m.a)
      const b = this._liveAnchor(m.b)
      if (!a || !b) continue

      // Çizgi uçlarını güncelle — deformasyonda anchor hareket ederse mm değişsin
      const line = this._lines[m.id]
      if (line) {
        const arr = line.geometry.attributes.position.array
        arr[0] = a[0]; arr[1] = a[1]; arr[2] = a[2]
        arr[3] = b[0]; arr[4] = b[1]; arr[5] = b[2]
        line.geometry.attributes.position.needsUpdate = true
      }

      // 3D mesafe (metre → mm)
      const dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2]
      const distMm = Math.sqrt(dx * dx + dy * dy + dz * dz) * 1000

      // Çizgi ortasını ekrana yansıt
      v.set((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2)
      v.project(this.camera)
      const x = (v.x * 0.5 + 0.5) * w
      const y = (-v.y * 0.5 + 0.5) * h

      const el = this._labels[m.id]
      el.style.left = `${x}px`
      el.style.top  = `${y}px`
      el.textContent = `${m.label}: ${distMm.toFixed(1)} mm`

      // Kamera arkasındaysa gizle
      el.style.visibility = v.z < 1 ? 'visible' : 'hidden'
    }
  }
}
