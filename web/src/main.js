import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { applyDeformations, bindFlameTools, weldSeamNormals } from './deform.js'
import { buildToolPanel } from './panel.js'
import { buildUploadScreen } from './upload.js'
import { CameraAnimator, buildViewBar } from './views.js'
import { CompareRenderer } from './compare.js'
import { HistoryManager } from './history.js'
import { exportJSON, exportGLB } from './export.js'
import { exportPafta } from './pafta.js'
import { MeasurementOverlay } from './measurements.js'
import { DiffMap } from './diffmap.js'
import regions from '../../contract/nose_regions.json'

// --- Renderer (K3-1: ACESFilmic + sRGB + yumuşak gölge) ---
const canvas = document.getElementById('app')
const canvasWrap = document.getElementById('canvas-wrap')

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true })
renderer.setPixelRatio(window.devicePixelRatio)
renderer.outputColorSpace = THREE.SRGBColorSpace
renderer.toneMapping = THREE.ACESFilmicToneMapping
renderer.toneMappingExposure = 1.0
renderer.shadowMap.enabled = true
renderer.shadowMap.type = THREE.PCFSoftShadowMap

// --- Koyu gri gradyan arka plan dokusu ---
function createStudioBackground() {
  const c = document.createElement('canvas')
  c.width = 512
  c.height = 512
  const ctx = c.getContext('2d')
  const grad = ctx.createRadialGradient(256, 210, 40, 256, 256, 360)
  grad.addColorStop(0, '#363940')
  grad.addColorStop(0.6, '#26282e')
  grad.addColorStop(1, '#1a1b1f')
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, 512, 512)
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

// --- Sahne & RoomEnvironment (CDN yok, three paketinden) ---
const scene = new THREE.Scene()
scene.background = createStudioBackground()

const pmrem = new THREE.PMREMGenerator(renderer)
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture
scene.environmentIntensity = 0.65
pmrem.dispose()

// --- Kamera ---
const camera = new THREE.PerspectiveCamera(45, 1, 0.001, 10)
camera.position.set(0, 0, 0.35)

// --- Işıklar (dokuda gölge zaten var: zayıf tek yönlü ışık + yumuşak gölge) ---
const key = new THREE.DirectionalLight(0xffffff, 0.55)
key.position.set(0.35, 0.85, 1.0)
key.castShadow = true
key.shadow.mapSize.set(1024, 1024)
key.shadow.camera.near = 0.1
key.shadow.camera.far = 3.0
key.shadow.camera.left = -0.25
key.shadow.camera.right = 0.25
key.shadow.camera.top = 0.25
key.shadow.camera.bottom = -0.25
key.shadow.bias = -0.0005
key.shadow.normalBias = 0.002
scene.add(key)

// --- OrbitControls ---
const controls = new OrbitControls(camera, renderer.domElement)
controls.enableDamping = true
controls.dampingFactor = 0.08
controls.minDistance = 0.05
controls.maxDistance = 1.5
controls.target.set(0, 0.02, 0)
controls.update()

// --- Canvas boyutu ---
function resizeToWrap() {
  const w = canvasWrap.clientWidth
  const h = canvasWrap.clientHeight
  if (w === 0 || h === 0) return
  renderer.setSize(w, h, false)
  camera.aspect = w / h
  camera.updateProjectionMatrix()
}

const ro = new ResizeObserver(resizeToWrap)
ro.observe(canvasWrap)
resizeToWrap()

// --- Yardımcı modüller ---
const camAnim  = new CameraAnimator(camera, controls)
const compare  = new CompareRenderer(renderer, scene, camera)
const history  = new HistoryManager()
const measure  = new MeasurementOverlay(scene, camera, renderer)
const diffmap  = new DiffMap()
const faceCenter = new THREE.Vector3(0, 0.02, 0)

// --- Deformasyon durumu ---
let activeMesh = null
let toolValues = Object.fromEntries(Object.keys(regions.tools).map(k => [k, 0]))
const anchors  = Object.fromEntries(
  Object.entries(regions.anchors).map(([k]) => [k, [0, 0, 0]])
)
let currentModelUrl = null

function applyToMesh() {
  if (!activeMesh) return
  const { geometry, basePositions, baseNormals, meshTools, seams } = activeMesh
  const newPos = applyDeformations(basePositions, meshTools, toolValues, anchors)
  geometry.attributes.position.array.set(newPos)
  geometry.attributes.position.needsUpdate = true
  const normal = geometry.attributes.normal
  if (Object.values(toolValues).some(value => value !== 0)) {
    geometry.computeVertexNormals()
    weldSeamNormals(normal.array, seams)
  } else {
    normal.array.set(baseNormals)
  }
  normal.needsUpdate = true
  diffmap.update(activeMesh)
}

function registerMesh(geometry, mesh = null) {
  const basePositions = new Float32Array(geometry.attributes.position.array)
  const baseNormals = new Float32Array(geometry.attributes.normal.array)
  const flameIndices = geometry.getAttribute('_flame_idx')?.array ?? []
  const { meshTools, seams } = bindFlameTools(regions.tools, flameIndices)
  activeMesh = { geometry, basePositions, baseNormals, meshTools, seams, mesh }
  measure.setMesh(activeMesh)
}

// --- GLB yükleme ---
const loader = new GLTFLoader()

function applySkinMaterial(obj) {
  obj.castShadow = true
  obj.receiveShadow = true
  const mats = Array.isArray(obj.material) ? obj.material : [obj.material]
  for (const mat of mats) {
    if (!mat) continue
    if (mat.map) mat.map.colorSpace = THREE.SRGBColorSpace
    if ('roughness' in mat) mat.roughness = 0.62
    if ('metalness' in mat) mat.metalness = 0.0
    if ('envMapIntensity' in mat) mat.envMapIntensity = 0.65
    mat.needsUpdate = true
  }
}

function loadGLB(url) {
  loader.load(
    url,
    (gltf) => {
      scene.add(gltf.scene)
      gltf.scene.traverse(obj => {
        if (obj.isMesh) {
          applySkinMaterial(obj)
          if (!activeMesh) registerMesh(obj.geometry, obj)
        }
      })
    },
    undefined,
    (err) => console.error('GLB yüklenemedi:', err)
  )
}

function addFallbackSphere() {
  const geo = new THREE.SphereGeometry(0.08, 48, 48)
  const mat = new THREE.MeshStandardMaterial({ color: 0xe8c8a0, roughness: 0.62, metalness: 0 })
  const mesh = new THREE.Mesh(geo, mat)
  applySkinMaterial(mesh)
  scene.add(mesh)
  registerMesh(geo, mesh)
}

// --- Header butonları ---
const btnCompare = document.getElementById('btn-compare')
const btnUndo    = document.getElementById('btn-undo')
const btnNew     = document.getElementById('btn-new')
const btnMeasure = document.getElementById('btn-measure')
const btnDiff    = document.getElementById('btn-diff')

const COMPARE_MODES  = ['off', 'split', 'curtain']
const COMPARE_LABELS = { off: 'Karşılaştır', split: 'Yan Yana', curtain: 'Perde' }
let compareIdx = 0

btnCompare?.addEventListener('click', () => {
  compareIdx = (compareIdx + 1) % COMPARE_MODES.length
  const mode = COMPARE_MODES[compareIdx]
  compare.setMode(mode)
  btnCompare.textContent = COMPARE_LABELS[mode]
  btnCompare.classList.toggle('active', mode !== 'off')
})

btnMeasure?.addEventListener('click', () => {
  const next = !measure.active
  measure.setActive(next)
  btnMeasure.classList.toggle('active', next)
  btnMeasure.textContent = next ? 'Ölçüm açık' : 'Ölçüm'
})

btnDiff?.addEventListener('click', () => {
  const next = !diffmap.active
  diffmap.setActive(next, activeMesh)
  btnDiff.classList.toggle('active', next)
  btnDiff.textContent = next ? 'Fark açık' : 'Fark'
})

btnNew?.addEventListener('click', () => location.reload())

function updateUndoBtn() {
  if (btnUndo) btnUndo.disabled = !history.canUndo()
}

// --- Görünüm çubuğu ---
const { bar: viewBar, setActive: setViewActive } = buildViewBar((viewId) => {
  camAnim.goTo(viewId, faceCenter)
})
viewBar.style.display = 'none'

// --- Araç paneli ---
const { panel: toolPanel, getValues, resetAll: panelResetAll, setToolValue } = buildToolPanel(
  regions,
  (name, val) => {
    const old = toolValues[name]
    history.push(name, old, val)
    toolValues[name] = val
    applyToMesh()
    updateUndoBtn()
  },
  () => {
    toolValues = Object.fromEntries(Object.keys(regions.tools).map(k => [k, 0]))
    history.clear()
    applyToMesh()
    updateUndoBtn()
  },
  (name, viewId) => {
    if (viewId) { setViewActive(viewId); camAnim.goTo(viewId, faceCenter) }
  }
)
toolPanel.style.display = 'none'

btnUndo?.addEventListener('click', () => {
  const entry = history.undo()
  if (!entry) return
  toolValues[entry.name] = entry.val
  setToolValue(entry.name, entry.val)
  applyToMesh()
  updateUndoBtn()
})

// --- Export butonları (footer) ---
document.getElementById('btn-json')?.addEventListener('click', () => {
  exportJSON(currentModelUrl, regions.tools, toolValues)
})
document.getElementById('btn-glb')?.addEventListener('click', () => {
  exportGLB(currentModelUrl)
})
document.getElementById('btn-pafta')?.addEventListener('click', () => {
  exportPafta(renderer, scene, camera, faceCenter)
})

// --- Toast bildirimi ---
const TOAST_STYLE = `
#toast {
  position: fixed; bottom: 70px; left: 50%; transform: translateX(-50%);
  background: rgba(29,29,31,0.92); color: rgba(255,255,255,.85); padding: 8px 20px;
  border-radius: 20px; font-size: .75rem; font-family: system-ui;
  pointer-events: none; opacity: 0; transition: opacity .3s; z-index: 80;
  letter-spacing: .02em; white-space: nowrap;
}
#toast.show { opacity: 1; }
`
const toastStyle = document.createElement('style')
toastStyle.textContent = TOAST_STYLE
document.head.appendChild(toastStyle)

const toastEl = document.createElement('div')
toastEl.id = 'toast'
document.body.appendChild(toastEl)
let _toastTimer = null
function showToast(msg, durationMs = 3000) {
  toastEl.textContent = msg
  toastEl.classList.add('show')
  clearTimeout(_toastTimer)
  _toastTimer = setTimeout(() => toastEl.classList.remove('show'), durationMs)
}

// --- Timing info (footer) ---
function showTiming(seconds) {
  if (!seconds) return
  const timingInfo = document.getElementById('timing-info')
  if (!timingInfo) return
  const labels = { check: 'kontrol', fit: 'oturtma', nose: 'burun', texture: 'doku', glb: 'GLB', total: 'toplam' }
  timingInfo.innerHTML = Object.entries(seconds)
    .map(([k, v]) => `${labels[k] ?? k}: <strong>${v.toFixed(1)} sn</strong>`)
    .join(' · ')
}

// --- Ctrl+Z kısayolu ---
window.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'z') {
    e.preventDefault()
    if (!history.canUndo()) return
    const entry = history.undo()
    if (!entry) return
    toolValues[entry.name] = entry.val
    setToolValue(entry.name, entry.val)
    applyToMesh()
    updateUndoBtn()
    showToast('Geri alındı')
  }
})

// --- Yükleme ekranı ---
buildUploadScreen((data) => {
  currentModelUrl = data?.model_url ?? null

  if (data?.anchors?.pronasale) {
    const [x, y, z] = data.anchors.pronasale
    faceCenter.set(x, y, z)
    Object.entries(data.anchors).forEach(([k, v]) => { anchors[k] = v })
  }
  measure.setAnchors(anchors)

  if (currentModelUrl) {
    loadGLB(currentModelUrl)
  } else {
    loader.load(
      '/sample/template.glb',
      (gltf) => {
        scene.add(gltf.scene)
        gltf.scene.traverse(o => {
          if (o.isMesh) {
            applySkinMaterial(o)
            if (!activeMesh) registerMesh(o.geometry, o)
          }
        })
      },
      undefined,
      () => addFallbackSphere()
    )
  }

  // Empty state gizle
  const emptyState = document.getElementById('empty-state')
  if (emptyState) emptyState.style.display = 'none'

  // Panelleri göster
  toolPanel.style.display = ''
  viewBar.style.display = ''

  showTiming(data?.seconds)
  if (data?.seconds?.total) {
    showToast(`Model hazır — ${data.seconds.total.toFixed(1)} sn`, 5000)
  } else {
    showToast('Model yüklendi')
  }
  if (data?.warnings?.length) {
    setTimeout(() => showToast(`Uyarı: ${data.warnings.join(' · ')}`), 5000)
  }

  camAnim.goTo('front', faceCenter)
  setViewActive('front')
})

// --- Canlı saat ---
const clockEl = document.getElementById('clock')
function updateClock() {
  if (clockEl) clockEl.textContent = new Date().toLocaleTimeString('tr-TR')
}
updateClock()
setInterval(updateClock, 1000)

// --- Animate loop ---
function animate() {
  requestAnimationFrame(animate)
  camAnim.tick()
  controls.update()
  compare.render(activeMesh)
  measure.tick()
}
animate()
