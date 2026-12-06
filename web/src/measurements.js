// F15: Ölçüm çizgileri — burun uzunluğu/genişliği/dorsum/projeksiyon mm olarak
// Anchors'tan 3D çizgiler çizer, her çizgiye mesafe etiketi ekler (HTML overlay).

import * as THREE from 'three'

const MEASURES = [
  { id: 'length',     a: 'nasion',    b: 'subnasale', label: 'Uzunluk',    color: 0x1d1d1f },
  { id: 'width',      a: 'alar_l',    b: 'alar_r',    label: 'Genişlik',   color: 0x8e8e93 },
  { id: 'dorsum',     a: 'nasion',    b: 'pronasale', label: 'Sırt',       color: 0x3a3a3c },
  { id: 'projection', a: 'subnasale', b: 'pronasale', label: 'Projeksiyon', color: 0x6e6e73 },
]

// F15: Profil açıları (yan görünümde, yani sagital düzlemde ölçülür; derece).
// c = açının tepe noktası. glabella / labrale_sup sunucudan gelir (reconstruction.profile_anchors);
// burun–dudak açısında kolumella teğeti subnasale→pronasale çizgisiyle yaklaşıklanır (uç kalkıklığı aracıyla tutarlı);
// yoksa (sahte/önizleme modu) açı gösterilmez. ref: literatürde sık verilen aralık; bilgi amaçlı, hedef değildir.
const ANGLES = [
  { id: 'nfa', c: 'nasion',    a: 'glabella',  b: 'pronasale',   label: 'Alın–burun açısı',  ref: [115, 135], color: 0x0a84ff },
  { id: 'nla', c: 'subnasale', a: 'pronasale', b: 'labrale_sup', label: 'Burun–dudak açısı', ref: [90, 115],  color: 0xff9f0a },
]

// Sagital düzlemde (y-z) c tepe noktasındaki açı; derece.
export function profileAngleDeg(c, a, b) {
  const ux = a[1] - c[1], uz = a[2] - c[2]
  const wx = b[1] - c[1], wz = b[2] - c[2]
  const nu = Math.hypot(ux, uz), nw = Math.hypot(wx, wz)
  if (!nu || !nw) return NaN
  const cos = Math.min(1, Math.max(-1, (ux * wx + uz * wz) / (nu * nw)))
  return Math.acos(cos) * 180 / Math.PI
}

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
.measure-label.angle { border-left: 3px solid var(--angle-color, #0a84ff); }
.measure-label .ref { color: #8e8e93; margin-left: 4px; }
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
    for (const g of ANGLES) {
      const el = document.createElement('div')
      el.className = 'measure-label angle'
      el.dataset.id = g.id
      el.style.setProperty('--angle-color', `#${g.color.toString(16).padStart(6, '0')}`)
      el.title = `Literatürde sık verilen aralık ${g.ref[0]}–${g.ref[1]}°. Bilgi amaçlıdır, hedef değildir.`
      el.style.visibility = 'hidden'
      this._overlay.appendChild(el)
      this._labels[g.id] = el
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

    // Açılar: a–c–b kırık çizgisi
    for (const g of ANGLES) {
      const pts = [g.a, g.c, g.b].map(n => this._liveAnchor(n))
      if (pts.some(p => !p)) continue
      const geom = new THREE.BufferGeometry().setFromPoints(pts.map(p => new THREE.Vector3(...p)))
      const mat = new THREE.LineBasicMaterial({
        color: g.color, transparent: true, opacity: .8, depthTest: false,
      })
      const line = new THREE.Line(geom, mat)
      line.renderOrder = 999
      this._group.add(line)
      this._lines[g.id] = line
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

    for (const g of ANGLES) {
      const el = this._labels[g.id]
      const a = this._liveAnchor(g.a), c = this._liveAnchor(g.c), b = this._liveAnchor(g.b)
      if (!a || !b || !c) { el.style.visibility = 'hidden'; continue }
      const line = this._lines[g.id]
      if (line) {
        const arr = line.geometry.attributes.position.array
        ;[a, c, b].forEach((p, k) => { arr[k * 3] = p[0]; arr[k * 3 + 1] = p[1]; arr[k * 3 + 2] = p[2] })
        line.geometry.attributes.position.needsUpdate = true
      }
      const deg = profileAngleDeg(c, a, b)
      // Etiketi tepe noktasının biraz önüne koy (yüzün dışına, +z)
      v.set(c[0], c[1], c[2] + 0.012)
      v.project(this.camera)
      el.style.left = `${(v.x * 0.5 + 0.5) * w}px`
      el.style.top  = `${(-v.y * 0.5 + 0.5) * h}px`
      el.innerHTML = ''
      el.append(`${g.label}: ${Number.isFinite(deg) ? deg.toFixed(1) : '—'}°`)
      const ref = document.createElement('span')
      ref.className = 'ref'
      ref.textContent = `(lit. ${g.ref[0]}–${g.ref[1]}°)`
      el.appendChild(ref)
      el.style.visibility = v.z < 1 ? 'visible' : 'hidden'
    }
  }
}
