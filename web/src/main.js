import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { applyDeformations } from './deform.js'
import { buildToolPanel } from './panel.js'
import { buildUploadScreen } from './upload.js'
import { CameraAnimator, buildViewBar } from './views.js'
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

// --- Kamera animasyon yöneticisi ---
const camAnim = new CameraAnimator(camera, controls)
const faceCenter = new THREE.Vector3(0, 0.02, 0)   // pronasale; sunucudan güncellenir

// --- Deformasyon durumu ---
let activeMesh = null
let toolValues = Object.fromEntries(Object.keys(regions.tools).map(k => [k, 0]))
const anchors = Object.fromEntries(
  Object.entries(regions.anchors).map(([k]) => [k, [0, 0, 0]])
)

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
const { panel: toolPanel, getValues, resetAll } = buildToolPanel(
  regions,
  (name, val) => { toolValues[name] = val; applyToMesh() },
  () => {
    toolValues = Object.fromEntries(Object.keys(regions.tools).map(k => [k, 0]))
    applyToMesh()
  },
  (name, viewId) => {
    // F7: araç seçilince referans görünüme yumuşak geçiş
    if (viewId) {
      setViewActive(viewId)
      camAnim.goTo(viewId, faceCenter)
    }
  }
)
toolPanel.style.display = 'none'

// --- Yükleme ekranı ---
buildUploadScreen((data) => {
  if (data?.anchors?.pronasale) {
    const [x, y, z] = data.anchors.pronasale
    faceCenter.set(x, y, z)
    Object.entries(data.anchors).forEach(([k, v]) => { anchors[k] = v })
  }

  if (data?.model_url) {
    loadGLB(data.model_url)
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

  toolPanel.style.display = ''
  viewBar.style.display = ''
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
  renderer.render(scene, camera)
}
animate()
