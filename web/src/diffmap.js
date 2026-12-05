// F16: mm fark haritası — orijinal ile değiştirilmiş pozisyonlar arası
// mesafeyi vertex renkleriyle gösterir. Mavi = 0mm, kırmızı = max.

import * as THREE from 'three'

const LEGEND_STYLE = `
#diff-legend {
  position: absolute; right: 14px; bottom: 56px;
  background: rgba(255,255,255,.95); border: 1px solid #e5e5ea;
  border-radius: 10px; padding: 8px 12px; display: none;
  font-family: system-ui; font-size: .65rem; color: #3a3a3c;
  box-shadow: 0 2px 8px rgba(0,0,0,.08); z-index: 40;
  letter-spacing: .02em;
}
#diff-legend.active { display: block; }
#diff-legend .bar {
  width: 140px; height: 8px; border-radius: 4px; margin: 6px 0 4px;
  background: linear-gradient(to right,
    rgb(30,100,220),
    rgb(80,200,120),
    rgb(240,220,70),
    rgb(230,80,60));
}
#diff-legend .ticks { display: flex; justify-content: space-between; color: #8e8e93; font-variant-numeric: tabular-nums; }
#diff-legend .title { font-weight: 600; font-size: .62rem; letter-spacing: .06em; text-transform: uppercase; color: #8e8e93; }
`

/**
 * d (0-1) → [r, g, b] (0-1)  mavi → yeşil → sarı → kırmızı
 */
function colormap(d) {
  const t = Math.max(0, Math.min(1, d))
  if (t < 0.33) {
    const u = t / 0.33
    return [0.12 + u * 0.19, 0.39 + u * 0.39, 0.86 - u * 0.39]
  }
  if (t < 0.66) {
    const u = (t - 0.33) / 0.33
    return [0.31 + u * 0.63, 0.78 + u * 0.08, 0.47 - u * 0.20]
  }
  const u = (t - 0.66) / 0.34
  return [0.94 - u * 0.04, 0.86 - u * 0.55, 0.27]
}

export class DiffMap {
  constructor() {
    this.active = false
    this.maxMm = 3   // kaydırıcı max; renk doygunluğu bu değerde
    this._buildDOM()
  }

  _buildDOM() {
    const style = document.createElement('style')
    style.textContent = LEGEND_STYLE
    document.head.appendChild(style)

    const wrap = document.getElementById('canvas-wrap') ?? document.body
    this._legend = document.createElement('div')
    this._legend.id = 'diff-legend'
    this._legend.innerHTML = `
      <div class="title">Fark (mm)</div>
      <div class="bar"></div>
      <div class="ticks"><span>0</span><span id="diff-mid">1.5</span><span id="diff-max">3</span></div>
    `
    wrap.appendChild(this._legend)
  }

  setMaxMm(mm) {
    this.maxMm = Math.max(0.5, mm)
    this._legend.querySelector('#diff-mid').textContent = (this.maxMm / 2).toFixed(1)
    this._legend.querySelector('#diff-max').textContent = this.maxMm.toFixed(1)
  }

  setActive(active, activeMesh) {
    this.active = active
    this._legend.classList.toggle('active', active)

    if (!activeMesh) return
    const { geometry } = activeMesh

    if (active) {
      // Vertex renkleri yoksa ekle
      if (!geometry.attributes.color) {
        const n = geometry.attributes.position.count
        geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3))
      }
      // Material'ı vertex colors ile değiştir
      if (activeMesh.mesh && !activeMesh._savedMaterial) {
        activeMesh._savedMaterial = activeMesh.mesh.material
        activeMesh.mesh.material = new THREE.MeshStandardMaterial({
          vertexColors: true, roughness: 0.6, metalness: 0,
        })
      }
      this.update(activeMesh)
    } else {
      if (activeMesh.mesh && activeMesh._savedMaterial) {
        activeMesh.mesh.material.dispose?.()
        activeMesh.mesh.material = activeMesh._savedMaterial
        activeMesh._savedMaterial = null
      }
    }
  }

  // Her frame: pozisyon farkına göre vertex renklerini güncelle
  update(activeMesh) {
    if (!this.active || !activeMesh) return
    const { geometry, basePositions } = activeMesh
    const pos = geometry.attributes.position.array
    const col = geometry.attributes.color?.array
    if (!col) return

    const invMaxM = 1 / (this.maxMm / 1000)

    for (let i = 0; i < pos.length; i += 3) {
      const dx = pos[i]     - basePositions[i]
      const dy = pos[i + 1] - basePositions[i + 1]
      const dz = pos[i + 2] - basePositions[i + 2]
      const d  = Math.sqrt(dx * dx + dy * dy + dz * dz) * invMaxM
      const [r, g, b] = colormap(d)
      col[i]     = r
      col[i + 1] = g
      col[i + 2] = b
    }
    geometry.attributes.color.needsUpdate = true
  }
}
