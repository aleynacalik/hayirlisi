const MM = 0.001  // mm -> metre

/**
 * Tüm araç deformasyonlarını base pozisyonlarına uygular.
 * @param {Float32Array} base  - orijinal köşe pozisyonları (N*3, düzleştirilmiş, metre)
 * @param {Object} tools       - nose_regions.json tools nesnesi
 * @param {Object} values      - { toolName: number } (mm veya derece)
 * @param {Object} anchors     - { anchorName: [x,y,z] } (metre)
 * @returns {Float32Array}     - güncellenmiş pozisyonlar
 *
 * NOT: idx dizileri geometry vertex indeksleri olarak yorumlanır.
 * GLB gelince _FLAME_IDX üzerinden FLAME->geometry eşlemesi main.js'de yapılacak.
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
        const sign = base[vi] >= 0 ? 1 : -1
        out[vi] += sign * (val / 2) * MM * tool.w[j]
      }

    } else if (tool.type === 'rotate') {
      const pivot = anchors[tool.pivot] ?? [0, 0, 0]
      // axis = [1,0,0] -> X ekseni etrafında döndür (Y-Z düzlemi)
      for (let j = 0; j < tool.idx.length; j++) {
        const vi = tool.idx[j] * 3
        const a = (val * Math.PI / 180) * tool.w[j]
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
