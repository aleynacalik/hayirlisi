import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'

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
camera.position.set(0, 0, 0.35)   // FLAME metre birimi; yüz ~0.2 m yüksek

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
controls.target.set(0, 0.02, 0)   // burun hizasına odaklan
controls.update()

// --- GLB veya küre ---
const GLB_PATH = '/sample/template.glb'

function addFallbackSphere() {
  const geo = new THREE.SphereGeometry(0.08, 48, 48)
  const mat = new THREE.MeshStandardMaterial({ color: 0xe8c8a0, roughness: 0.6, metalness: 0.0 })
  scene.add(new THREE.Mesh(geo, mat))
}

const loader = new GLTFLoader()
loader.load(
  GLB_PATH,
  (gltf) => { scene.add(gltf.scene) },
  undefined,
  () => {
    console.info('template.glb bulunamadı, geçici küre kullanılıyor.')
    addFallbackSphere()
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
