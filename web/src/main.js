import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { applyDeformations, bindFlameTools, weldSeamNormals } from './deform.js'
import { buildToolPanel } from './panel.js'
import { buildUploadScreen } from './upload.js'
import { CameraAnimator, buildViewBar } from './views.js'
import { CompareRenderer } from './compare.js'
import { HistoryManager } from './history.js'
import { exportJSON, exportGLB } from './export.js'
import { exportPafta } from './pafta.js'
import regions from '../../contract/nose_regions.json'

// --- Renderer ---
const canvas = document.getElementById('app')
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true })
renderer.setPixelRatio(window.devicePixelRatio)
renderer.setSize(window.innerWidth, window.innerHeight)
renderer.outputColorSpace = THREE.SRGBColorSpace

// --- Sahne ---
const scene = new THREE.Scene()
scene.background = new THREE.Color(0x1a1a2e)

// --- Kamera ---
const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.001, 10)
camera.position.set(0, 0, 0.35)

// --- Işıklar ---
const ambient = new THREE.AmbientLight(0xffffff, 0.6)
scene.add(ambient)
const key = new THREE.DirectionalLight(0xffffff, 1.2)
key.position.set(0.5, 1, 1)
scene.add(key)
const fill = new THREE.DirectionalLight(0xffffff, 0.4)
fill.position.set(-1, 0, 0.5)
scene.add(fill)

// --- OrbitControls ---
const controls = new OrbitControls(camera, renderer.domElement)
controls.enableDamping = true
controls.dampingFactor = 0.08
controls.minDistance = 0.05
controls.maxDistance = 1.5
controls.target.set(0, 0.02, 0)
controls.update()

// --- Yardımcı modüller ---
const camAnim  = new CameraAnimator(camera, controls)
const compare  = new CompareRenderer(renderer, scene, camera)
const history  = new HistoryManager()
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
}

function registerMesh(geometry) {
  const basePositions = new Float32Array(geometry.attributes.position.array)
  const baseNormals = new Float32Array(geometry.attributes.normal.array)
  const flameIndices = geometry.getAttribute('_flame_idx')?.array ?? []
  const { meshTools, seams } = bindFlameTools(regions.tools, flameIndices)
  activeMesh = { geometry, basePositions, baseNormals, meshTools, seams }
}

// --- GLB yükleme ---
const loader = new GLTFLoader()

function loadGLB(url) {
  loader.load(
    url,
    (gltf) => {
      scene.add(gltf.scene)
      gltf.scene.traverse(obj => {
        if (obj.isMesh && !activeMesh) registerMesh(obj.geometry)
      })
    },
    undefined,
    (err) => console.error('GLB yüklenemedi:', err)
  )
}

function addFallbackSphere() {
  const geo = new THREE.SphereGeometry(0.08, 48, 48)
  const mat = new THREE.MeshStandardMaterial({ color: 0xe8c8a0, roughness: 0.6 })
  scene.add(new THREE.Mesh(geo, mat))
  registerMesh(geo)
}

// --- Görünüm çubuğu (başta gizli) ---
const { bar: viewBar, setActive: setViewActive } = buildViewBar((viewId) => {
  camAnim.goTo(viewId, faceCenter)
})
viewBar.style.display = 'none'

// --- Araç paneli (başta gizli) ---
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

// --- Aksiyon çubuğu (sağ alt) ---
const ACTION_STYLE = `
#action-bar {
  position: fixed; bottom: 60px; right: 16px;
  display: none; flex-direction: column; gap: 8px; z-index: 60;
}
.act-btn {
  padding: 7px 14px; background: rgba(20,20,45,.85); color: #cdf;
  border: 1px solid #445; border-radius: 7px; font-size: .8rem;
  cursor: pointer; font-family: system-ui; white-space: nowrap;
  backdrop-filter: blur(4px); transition: background .15s;
}
.act-btn:hover  { background: rgba(40,60,120,.9); border-color: #5af; }
.act-btn.active { background: rgba(30,80,160,.9); border-color: #5af; color: #fff; }
.act-btn:disabled { opacity: .35; pointer-events: none; }
#toast {
  position: fixed; bottom: 90px; left: 50%; transform: translateX(-50%);
  background: rgba(10,30,60,.92); color: #adf; padding: 8px 20px;
  border-radius: 20px; font-size: .82rem; font-family: system-ui;
  pointer-events: none; opacity: 0; transition: opacity .3s; z-index: 80;
}
#toast.show { opacity: 1; }

/* F18: Süre bilgi çubuğu */
#timing-bar {
  position: fixed; top: 0; left: 220px; right: 0;
  background: rgba(10,10,25,.75); color: #667; font-size: .72rem;
  font-family: monospace; padding: 4px 14px; display: none;
  gap: 18px; flex-wrap: wrap; z-index: 50; backdrop-filter: blur(4px);
}
#timing-bar span { color: #8af; }

/* F19: Mobil */
@media (max-width: 700px) {
  #tool-panel {
    width: 100vw; height: auto; max-height: 42vh;
    top: auto; bottom: 0; left: 0;
    flex-direction: row; flex-wrap: wrap; gap: 8px;
    padding: 10px 10px 8px;
    border-top: 1px solid #334;
  }
  .tool-row { width: calc(50% - 8px); }
  #panel-reset { width: 100%; margin-top: 4px; }
  #action-bar { bottom: auto; top: 44px; right: 8px; }
  #view-bar {
    bottom: calc(42vh + 8px);
    gap: 4px;
  }
  .view-btn { padding: 5px 8px; font-size: .72rem; }
  #timing-bar { left: 0; font-size: .65rem; }
  #clock { top: 6px; right: 8px; font-size: .9rem; }
}
`
const actStyle = document.createElement('style')
actStyle.textContent = ACTION_STYLE
document.head.appendChild(actStyle)

const actionBar = document.createElement('div')
actionBar.id = 'action-bar'

const COMPARE_MODES = ['off', 'split', 'curtain']
const COMPARE_LABELS = { off: 'Karşılaştır', split: 'Yan Yana ✓', curtain: 'Perde ✓' }
let compareIdx = 0
const compareBtn = _actBtn(COMPARE_LABELS.off)
compareBtn.addEventListener('click', () => {
  compareIdx = (compareIdx + 1) % COMPARE_MODES.length
  const mode = COMPARE_MODES[compareIdx]
  compare.setMode(mode)
  compareBtn.textContent = COMPARE_LABELS[mode]
  compareBtn.classList.toggle('active', mode !== 'off')
})

const undoBtn = _actBtn('Geri Al')
undoBtn.disabled = true
undoBtn.addEventListener('click', () => {
  const entry = history.undo()
  if (!entry) return
  toolValues[entry.name] = entry.val
  setToolValue(entry.name, entry.val)
  applyToMesh()
  updateUndoBtn()
})

const exportJsonBtn = _actBtn('JSON İndir')
exportJsonBtn.addEventListener('click', () => {
  exportJSON(currentModelUrl, regions.tools, toolValues)
})

const exportGlbBtn = _actBtn('GLB İndir')
exportGlbBtn.addEventListener('click', () => exportGLB(currentModelUrl))

const paftaBtn = _actBtn('Pafta İndir')
paftaBtn.addEventListener('click', () => exportPafta(renderer, scene, camera, faceCenter))

const newModelBtn = _actBtn('Yeni Model')
newModelBtn.addEventListener('click', () => location.reload())

actionBar.append(compareBtn, undoBtn, exportJsonBtn, exportGlbBtn, paftaBtn, newModelBtn)
document.body.appendChild(actionBar)

// --- Toast bildirimi ---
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

function _actBtn(label) {
  const b = document.createElement('button')
  b.className = 'act-btn'
  b.textContent = label
  return b
}

function updateUndoBtn() {
  undoBtn.disabled = !history.canUndo()
}

// --- F18: Timing bar ---
const timingBar = document.createElement('div')
timingBar.id = 'timing-bar'
document.body.appendChild(timingBar)

function showTiming(seconds) {
  if (!seconds) return
  const labels = { check: 'kontrol', fit: 'oturtma', nose: 'burun', texture: 'doku', glb: 'GLB', total: 'toplam' }
  timingBar.innerHTML = Object.entries(seconds)
    .map(([k, v]) => `${labels[k] ?? k}: <span>${v.toFixed(1)} sn</span>`)
    .join(' · ')
  timingBar.style.display = 'flex'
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

  if (currentModelUrl) {
    loadGLB(currentModelUrl)
  } else {
    loader.load(
      '/sample/template.glb',
      (gltf) => {
        scene.add(gltf.scene)
        gltf.scene.traverse(o => { if (o.isMesh && !activeMesh) registerMesh(o.geometry) })
      },
      undefined,
      () => addFallbackSphere()
    )
  }

  // Sunucudan gelen süre ve uyarıları göster
  showTiming(data?.seconds)
  if (data?.seconds?.total) {
    showToast(`Model hazır — ${data.seconds.total.toFixed(1)} sn`, 5000)
  } else {
    showToast('Model yüklendi')
  }
  if (data?.warnings?.length) {
    setTimeout(() => showToast(`⚠ ${data.warnings.join(' · ')}`), 5000)
  }

  toolPanel.style.display = ''
  viewBar.style.display = ''
  actionBar.style.display = 'flex'
  camAnim.goTo('front', faceCenter)
  setViewActive('front')
})

// --- Canlı saat ---
const clockEl = document.getElementById('clock')
function updateClock() { clockEl.textContent = new Date().toLocaleTimeString('tr-TR') }
updateClock()
setInterval(updateClock, 1000)

// --- Boyut güncelleme ---
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight
  camera.updateProjectionMatrix()
  renderer.setSize(window.innerWidth, window.innerHeight)
})

// --- Animate loop ---
function animate() {
  requestAnimationFrame(animate)
  camAnim.tick()
  controls.update()
  compare.render(activeMesh)
}
animate()
