const MM = 0.001  // mm -> metre

// UV açılırken bir FLAME köşesi birden fazla GLB köşesine dönüşebilir.
// Sunucu mesh'i alt bölmüşse (Loop) yeni köşelerin numarası 5023'ün üstündedir ve GLB'de
// `_flame_pa` / `_flame_pb` (iki ebeveyn numarası) taşır. Yeni köşenin araç ağırlığı
// ebeveynlerinin ortalamasıdır: w[çocuk] = 0.5 * (w[pa] + w[pb]). Çocuk numarası her zaman
// ebeveyninden büyük olduğundan numaralar küçükten büyüğe çözülür. Öznitelik yoksa eski davranış.
export function bindFlameTools(tools, flameIndices, parentA = null, parentB = null) {
  const groups = new Map()
  for (let i = 0; i < flameIndices.length; i++) {
    const flameIndex = flameIndices[i]
    const vertices = groups.get(flameIndex)
    if (vertices) vertices.push(i)
    else groups.set(flameIndex, [i])
  }

  const derived = []  // [çocuk numarası, ebeveyn A, ebeveyn B], çocuk numarasına göre artan
  if (parentA && parentB && parentA.length === flameIndices.length) {
    for (const [flameIndex, vertices] of groups) {
      const a = parentA[vertices[0]]
      const b = parentB[vertices[0]]
      if (a !== flameIndex || b !== flameIndex) derived.push([flameIndex, a, b])
    }
    derived.sort((x, y) => x[0] - y[0])
  }

  const meshTools = Object.fromEntries(Object.entries(tools).map(([name, tool]) => {
    const idx = []
    const w = []
    for (const [i, flameIndex] of (tool.idx ?? []).entries()) {
      for (const vertex of groups.get(flameIndex) ?? []) {
        idx.push(vertex)
        w.push(tool.w[i])
      }
    }
    if (derived.length && idx.length) {
      const weight = new Map((tool.idx ?? []).map((flameIndex, i) => [flameIndex, tool.w[i]]))
      for (const [child, a, b] of derived) {
        const value = 0.5 * ((weight.get(a) ?? 0) + (weight.get(b) ?? 0))
        if (value <= 0) continue
        weight.set(child, value)
        for (const vertex of groups.get(child)) {
          idx.push(vertex)
          w.push(value)
        }
      }
    }
    return [name, { ...tool, idx, w }]
  }))
  const seams = [...groups.values()].filter(vertices => vertices.length > 1)
  return { meshTools, seams }
}

export function weldSeamNormals(normals, seams) {
  for (const vertices of seams) {
    let x = 0, y = 0, z = 0
    for (const vertex of vertices) {
      const i = 3 * vertex
      x += normals[i]
      y += normals[i + 1]
      z += normals[i + 2]
    }
    const length = Math.hypot(x, y, z)
    if (length === 0) continue
    for (const vertex of vertices) {
      const i = 3 * vertex
      normals[i] = x / length
      normals[i + 1] = y / length
      normals[i + 2] = z / length
    }
  }
}

/**
 * Tüm araç deformasyonlarını base pozisyonlarına uygular.
 * @param {Float32Array} base  - orijinal köşe pozisyonları (N*3, düzleştirilmiş, metre)
 * @param {Object} tools       - nose_regions.json tools nesnesi
 * @param {Object} values      - { toolName: number } (mm veya derece)
 * @param {Object} anchors     - { anchorName: [x,y,z] } (metre)
 * @returns {Float32Array}     - güncellenmiş pozisyonlar
 *
 * idx dizileri bindFlameTools ile GLB köşe sırasına eşlenmiş olmalı.
 */
export function applyDeformations(base, tools, values, anchors) {
  const out = new Float32Array(base)

  for (const [name, tool] of Object.entries(tools)) {
    const val = values[name] ?? 0
    if (val === 0 || !tool.idx || tool.idx.length === 0) continue

    if (tool.type === 'translate') {
      const [ax, ay, az] = tool.axis
      for (let j = 0; j < tool.idx.length; j++) {
        const vi = tool.idx[j] * 3
        const d = val * MM * tool.w[j]
        out[vi]     += ax * d
        out[vi + 1] += ay * d
        out[vi + 2] += az * d
      }

    } else if (tool.type === 'width') {
      for (let j = 0; j < tool.idx.length; j++) {
        const vi = tool.idx[j] * 3
        const sign = Math.abs(base[vi]) < 5e-4 ? 0 : (base[vi] > 0 ? 1 : -1)
        out[vi] += sign * (val / 2) * MM * tool.w[j]
      }

    } else if (tool.type === 'rotate') {
      const pivot = anchors[tool.pivot] ?? [0, 0, 0]
      // axis = [1,0,0] -> X ekseni etrafında döndür (Y-Z düzlemi)
      for (let j = 0; j < tool.idx.length; j++) {
        const vi = tool.idx[j] * 3
        const a = -(val * Math.PI / 180) * tool.w[j]   // + değer = uç KALKAR (X ekseninde sağ el kuralında + açı ucu indirir, işaret ters)
        const c = Math.cos(a)
        const s = Math.sin(a)
        const ry = out[vi + 1] - pivot[1]
        const rz = out[vi + 2] - pivot[2]
        out[vi + 1] = pivot[1] + ry * c - rz * s
        out[vi + 2] = pivot[2] + ry * s + rz * c
      }
    }
  }
  return out
}
