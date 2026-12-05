import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { applyDeformations } from './deform.js'
import { buildToolPanel } from './panel.js'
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

// --- Deformasyon durumu ---
// activeMesh: { geometry, basePositions }
let activeMesh = null
let toolValues = Object.fromEntries(Object.keys(regions.tools).map(k => [k, 0]))

// anchors: metre cinsinden (nose_regions.json'daki indekslerden K1 doldurunca güncellenir)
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

// --- Mesh yükleme ---
function registerMesh(geometry) {
  // non-indexed geometry'yi indexed'e çevirmeye gerek yok; pozisyonları sakla
  const posAttr = geometry.attributes.position
  const basePositions = new Float32Array(posAttr.array)
  activeMesh = { geometry, basePositions }
}

function addFallbackSphere() {
  const geo = new THREE.SphereGeometry(0.08, 48, 48)
  const mat = new THREE.MeshStandardMaterial({ color: 0xe8c8a0, roughness: 0.6 })
  const mesh = new THREE.Mesh(geo, mat)
  scene.add(mesh)
  registerMesh(geo)
}

const loader = new GLTFLoader()
loader.load(
  '/sample/template.glb',
  (gltf) => {
    scene.add(gltf.scene)
    // GLB içindeki ilk Mesh'i al
    gltf.scene.traverse(obj => {
      if (obj.isMesh && !activeMesh) registerMesh(obj.geometry)
    })
  },
  undefined,
  () => {
    console.info('template.glb bulunamadı, geçici küre kullanılıyor.')
    addFallbackSphere()
  }
)

// --- Araç paneli ---
buildToolPanel(
  regions,
  (name, val) => {
    toolValues[name] = val
    applyToMesh()
  },
  () => {
    toolValues = Object.fromEntries(Object.keys(regions.tools).map(k => [k, 0]))
    applyToMesh()
  }
)

// --- Canlı saat ---
const clockEl = document.getElementById('clock')
function updateClock() {
  clockEl.textContent = new Date().toLocaleTimeString('tr-TR')
}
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
  controls.update()
  renderer.render(scene, camera)
}
animate()
