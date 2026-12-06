import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { applyDeformations, bindFlameTools, weldSeamNormals } from './deform.js'
import { buildToolPanel } from './panel.js'
import { buildUploadScreen } from './upload.js'
import './landing.js'
import { CameraAnimator, buildViewBar } from './views.js'
import { CompareRenderer } from './compare.js'
import { HistoryManager } from './history.js'
import { exportJSON, exportGLB } from './export.js'
import { exportPafta } from './pafta.js'
import { MeasurementOverlay } from './measurements.js'
import { DiffMap } from './diffmap.js'
import { modelIdFromUrl, mountSavedList, saveModel } from './saved.js'
import regions from '../../contract/nose_regions.json'

// --- Renderer ---
const canvas = document.getElementById('app')
const canvasWrap = document.getElementById('canvas-wrap')

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true })
renderer.setPixelRatio(window.devicePixelRatio)
renderer.outputColorSpace = THREE.SRGBColorSpace

// --- Sahne ---
const scene = new THREE.Scene()
scene.background = new THREE.Color(0xf5f5f5)

// --- Kamera ---
const camera = new THREE.PerspectiveCamera(45, 1, 0.001, 10)
camera.position.set(0, 0, 0.35)

// --- Işıklar (aydınlık doğal stüdyo) ---
// Three r155+ ışık şiddetleri fiziksel birimdedir; eski 0.8/1.2/0.4 değerleri ten dokusunu ekranda ~%24
// karartıyordu (ölçüm: ön yanak ekran/doku oranı 0.76). Bu değerlerle ön ve 45° görünümde oran ~0.97–0.98,
// hafif gölge korunur (en koyu %10: 0.88), patlayan piksel yok. Doku zaten fotoğraftan alınan renktir.
const ambient = new THREE.AmbientLight(0xffffff, 1.8)
scene.add(ambient)
const key = new THREE.DirectionalLight(0xffffff, 1.4)
key.position.set(0.5, 1, 1)
scene.add(key)
const fill = new THREE.DirectionalLight(0xffffff, 0.5)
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
  const parentA = geometry.getAttribute('_flame_pa')?.array ?? null  // alt bölünmüş mesh: ebeveyn numaraları
  const parentB = geometry.getAttribute('_flame_pb')?.array ?? null
  // Örnek/şablon model doğrudan yüklendiyse (sunucu çapa döndürmediyse) çapaları mesh köşelerinden doldur
  if (flameIndices.length && anchors.pronasale[0] === 0 && anchors.pronasale[1] === 0 && anchors.pronasale[2] === 0) {
    for (const [name, targetIdx] of Object.entries(regions.anchors)) {
      for (let i = 0; i < flameIndices.length; i++) {
        if (flameIndices[i] === targetIdx) {
          const vi = i * 3
          anchors[name] = [basePositions[vi], basePositions[vi + 1], basePositions[vi + 2]]
          break
        }
      }
    }
    if (anchors.pronasale[2] !== 0) {
      faceCenter.set(...anchors.pronasale)
      measure.setAnchors(anchors)
    }
  }
  const { meshTools, seams } = bindFlameTools(regions.tools, flameIndices, parentA, parentB)
  activeMesh = { geometry, basePositions, baseNormals, meshTools, seams, mesh }
  measure.setMesh(activeMesh)
}

// --- GLB yükleme ---
const loader = new GLTFLoader()

// Kayıtlı model açılınca mesh yüklendikten sonra uygulanacak araç değerleri
let pendingValues = null

function applyPendingValues() {
  if (!pendingValues || !activeMesh) return
  for (const [name, val] of Object.entries(pendingValues)) {
    if (!(name in toolValues) || !Number.isFinite(val)) continue
    toolValues[name] = val
    setToolValue(name, val)
  }
  pendingValues = null
  history.clear()
  applyToMesh()
  updateUndoBtn()
}

function loadGLB(url) {
  loader.load(
    url,
    (gltf) => {
      scene.add(gltf.scene)
      gltf.scene.traverse(obj => {
        if (obj.isMesh && !activeMesh) registerMesh(obj.geometry, obj)
      })
      applyPendingValues()
    },
    undefined,
    (err) => console.error('GLB yüklenemedi:', err)
  )
}

function addFallbackSphere() {
  const geo = new THREE.SphereGeometry(0.08, 48, 48)
  const mat = new THREE.MeshStandardMaterial({ color: 0xe8c8a0, roughness: 0.6 })
  const mesh = new THREE.Mesh(geo, mat)
  scene.add(mesh)
  registerMesh(geo, mesh)
}

// --- Header butonları ---
const btnCompare = document.getElementById('btn-compare')
const btnUndo    = document.getElementById('btn-undo')
const btnRedo    = document.getElementById('btn-redo')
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
  if (btnRedo) btnRedo.disabled = !history.canRedo()
}

// --- Görünüm çubuğu ---
const { bar: viewBar, setActive: setViewActive, isAutoMode } = buildViewBar(
  (viewId) => {
    camAnim.goTo(viewId, faceCenter)
  },
  (auto) => {
    showToast(auto ? 'Otomatik açı: araç seçince önerilen açıya geçer' : 'Manuel açı: seçtiğin açıda sabit kalır', 2500)
  }
)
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
    if (viewId && isAutoMode()) { setViewActive(viewId); camAnim.goTo(viewId, faceCenter) }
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

btnRedo?.addEventListener('click', () => {
  const entry = history.redo()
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
let currentLabel = ''
document.getElementById('btn-save')?.addEventListener('click', async () => {
  const id = modelIdFromUrl(currentModelUrl)
  if (!id) { showToast('Kaydedilecek model yok.'); return }
  const label = prompt('Kayıt etiketi (tam ad yerine kısa etiket önerilir, ör. "Hasta 3"):', currentLabel)
  if (label === null) return
  if (!label.trim()) { showToast('Etiket boş olamaz.'); return }
  try {
    const saved = await saveModel(id, label.trim().slice(0, 60), toolValues)
    currentLabel = saved.label
    showToast(`Kaydedildi: ${saved.label}`)
  } catch (err) {
    showToast(`Kaydedilemedi: ${err.message}`, 4000)
  }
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

// --- Ctrl/Cmd+Z (geri) ve Ctrl/Cmd+Shift+Z / Ctrl+Y (ileri) kısayolları ---
window.addEventListener('keydown', e => {
  if (!(e.ctrlKey || e.metaKey)) return
  const key = e.key.toLowerCase()
  if ((key === 'z' && e.shiftKey) || key === 'y') {
    e.preventDefault()
    const entry = history.redo()
    if (!entry) return
    toolValues[entry.name] = entry.val
    setToolValue(entry.name, entry.val)
    applyToMesh()
    updateUndoBtn()
    showToast('İleri alındı')
  } else if (key === 'z') {
    e.preventDefault()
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
function openModel(data) {
  currentModelUrl = data?.model_url ?? null
  currentLabel = data?.label ?? ''
  pendingValues = data?.values ?? null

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
          if (o.isMesh && !activeMesh) registerMesh(o.geometry, o)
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
    showToast(data?.label ? `Kayıt açıldı: ${data.label}` : 'Model yüklendi')
  }
  if (data?.warnings?.length) {
    setTimeout(() => showToast(`Uyarı: ${data.warnings.join(' · ')}`), 5000)
  }

  camAnim.goTo('front', faceCenter)
  setViewActive('front')
}

const uploadScreen = buildUploadScreen(openModel)
mountSavedList(uploadScreen, (data) => {
  uploadScreen.remove()
  openModel(data)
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
