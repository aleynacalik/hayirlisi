import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { applyDeformations } from './deform.js'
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
  const { geometry, basePositions } = activeMesh
  const newPos = applyDeformations(basePositions, regions.tools, toolValues, anchors)
  geometry.attributes.position.array.set(newPos)
  geometry.attributes.position.needsUpdate = true
  geometry.computeVertexNormals()
}

function registerMesh(geometry) {
  const basePositions = new Float32Array(geometry.attributes.position.array)
  activeMesh = { geometry, basePositions }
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
  position: fixed; bottom: 24px; left: 20px;
  display: none; flex-direction: column; gap: 4px; z-index: 60;
}
.act-btn {
  padding: 7px 16px; background: transparent;
  color: rgba(255,255,255,.35);
  border: 1px solid rgba(255,255,255,.1); border-radius: 8px; font-size: .72rem;
  cursor: pointer; font-family: system-ui; white-space: nowrap;
  transition: all .2s; letter-spacing: .03em;
}
.act-btn:hover  { color: rgba(255,255,255,.8); border-color: rgba(255,255,255,.25); }
.act-btn.active { color: #fff; border-color: rgba(255,255,255,.3); background: rgba(255,255,255,.08); }
.act-btn:disabled { opacity: .2; pointer-events: none; }
#toast {
  position: fixed; bottom: 70px; left: 50%; transform: translateX(-50%);
  background: rgba(30,30,30,0.95); color: rgba(255,255,255,.7); padding: 8px 20px;
  border-radius: 20px; font-size: .75rem; font-family: system-ui;
  border: 1px solid rgba(255,255,255,.1);
  pointer-events: none; opacity: 0; transition: opacity .3s; z-index: 80;
  letter-spacing: .03em;
}
#toast.show { opacity: 1; }

/* F18: Süre bilgi çubuğu */
#timing-bar {
  position: fixed; top: 0; left: 0; right: 240px;
  background: rgba(0,0,0,.8); color: rgba(255,255,255,.2); font-size: .66rem;
  font-family: system-ui; padding: 5px 20px; display: none;
  gap: 20px; flex-wrap: wrap; z-index: 50;
  border-bottom: 1px solid rgba(255,255,255,.05);
  letter-spacing: .03em;
}
#timing-bar span { color: rgba(255,255,255,.45); }

/* F19: Mobil */
@media (max-width: 700px) {
  #tool-panel {
    width: 100vw; height: auto; max-height: 40vh;
    top: auto; bottom: 0; right: 0; left: 0;
    flex-direction: row; flex-wrap: wrap; gap: 0;
    padding: 10px 12px 8px;
    border-top: 1px solid rgba(255,255,255,.08); border-left: none;
  }
  .tool-row { width: 50%; padding: 8px 8px 8px 0; }
  #panel-reset { width: 100%; margin-top: 4px; }
  #action-bar { bottom: auto; top: 50px; left: 10px; }
  #view-bar { bottom: calc(40vh + 10px); }
  #timing-bar { right: 0; }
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
