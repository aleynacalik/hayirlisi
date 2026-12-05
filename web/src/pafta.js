import * as THREE from 'three'
import { VIEW_DEFS } from './views.js'

const THUMB_W  = 480
const THUMB_H  = 360
const COLS     = 3
const ROWS     = 2
const PAD      = 12
const LABEL_H  = 28
const HEADER_H = 36

/**
 * 6 standart görünümü render edip tek PNG olarak indirir.
 * @param {THREE.WebGLRenderer} renderer
 * @param {THREE.Scene} scene
 * @param {THREE.PerspectiveCamera} camera
 * @param {THREE.Vector3} faceCenter
 */
export function exportPafta(renderer, scene, camera, faceCenter) {
  const totalW = COLS * THUMB_W + (COLS + 1) * PAD
  const totalH = HEADER_H + ROWS * (THUMB_H + LABEL_H) + (ROWS + 1) * PAD

  const canvas2d = document.createElement('canvas')
  canvas2d.width  = totalW
  canvas2d.height = totalH
  const ctx = canvas2d.getContext('2d')

  ctx.fillStyle = '#1a1a2e'
  ctx.fillRect(0, 0, totalW, totalH)

  // Mevcut renderer ve kamera durumunu sakla
  const origSize   = new THREE.Vector2()
  renderer.getSize(origSize)
  const origAspect = camera.aspect
  const origPos    = camera.position.clone()
  const origUp     = camera.up.clone()
  const origQuat   = camera.quaternion.clone()

  try {
    renderer.setScissorTest(false)
    renderer.setSize(THUMB_W, THUMB_H, false)
    camera.aspect = THUMB_W / THUMB_H
    camera.updateProjectionMatrix()

    Object.entries(VIEW_DEFS).forEach(([id, def], i) => {
      const col = i % COLS
      const row = Math.floor(i / COLS)

      const [ox, oy, oz] = def.offset
      camera.up.set(...def.up)
      camera.position.copy(faceCenter).add(new THREE.Vector3(ox, oy, oz))
      camera.lookAt(faceCenter)

      renderer.render(scene, camera)

      const x = PAD + col * (THUMB_W + PAD)
      const y = HEADER_H + PAD + row * (THUMB_H + LABEL_H + PAD)

      ctx.drawImage(renderer.domElement, x, y, THUMB_W, THUMB_H)

      // Etiket
      ctx.fillStyle = 'rgba(0,0,0,.55)'
      ctx.fillRect(x, y + THUMB_H, THUMB_W, LABEL_H)
      ctx.fillStyle = '#adf'
      ctx.font = '14px system-ui'
      ctx.textAlign = 'center'
      ctx.fillText(def.label, x + THUMB_W / 2, y + THUMB_H + 19)
    })
  } finally {
    // Renderer ve kamerayı tam olarak eski hâline döndür
    renderer.setSize(origSize.x, origSize.y, false)
    camera.aspect = origAspect
    camera.updateProjectionMatrix()
    camera.up.copy(origUp)
    camera.position.copy(origPos)
    camera.quaternion.copy(origQuat)
  }

  // Başlık
  ctx.fillStyle = 'rgba(0,0,0,.4)'
  ctx.fillRect(0, 0, totalW, HEADER_H)
  ctx.fillStyle = '#fff'
  ctx.font = 'bold 15px system-ui'
  ctx.textAlign = 'left'
  ctx.fillText('Burun Simülasyonu — 6 Görünüm Paftası', 16, 23)
  ctx.fillStyle = '#778'
  ctx.font = '12px monospace'
  ctx.textAlign = 'right'
  ctx.fillText(new Date().toLocaleString('tr-TR'), totalW - 12, 23)

  // İndir
  canvas2d.toBlob(blob => {
    if (!blob) return
    const url = URL.createObjectURL(blob)
    const a   = document.createElement('a')
    a.href     = url
    a.download = 'pafta.png'
    a.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }, 'image/png')
}
