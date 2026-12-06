// Tanıtım sayfası ("profil."): upload.js'in kurduğu #upload-screen'i değiştirmeden
// bir açılış sayfasına sarar. Yükleme mantığı (slotlar, kontrol, video, kamera, gönderme)
// tamamen upload.js'te kalır; burada yalnız mevcut öğeler yeni yerleşime taşınır.
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import './landing.css'

// Giriş kartındaki döndürülebilir kafa: FLAME 2023 Open ortalama şekli (CC BY 4.0, kişiye ait değil).
const HERO_MODEL = '/hero/flame_mean.glb'

const ARROW = '<svg class="lp-arrow" viewBox="0 0 16 16" aria-hidden="true"><path d="M5 11 11 5M6 5h5v5" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'
const CHECK = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="m3.5 8.5 3 3 6-7" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>'
const INFO = '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8" fill="none" stroke="currentColor" stroke-width="1.3"/><path d="M10 9v5M10 6.2v.1" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>'

// Gerçek yüz yerine çizim: yan profil silüeti + yüz noktası ağı + düzenlenmiş burun çizgisi.
const HERO_ART = `
<svg class="lp-hero-art" viewBox="0 0 400 400" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
  <defs>
    <linearGradient id="lpBg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#a9bcaa"/><stop offset="1" stop-color="#6f8a78"/>
    </linearGradient>
    <linearGradient id="lpHead" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#f3e6da"/><stop offset="1" stop-color="#d9c2b1"/>
    </linearGradient>
    <pattern id="lpDots" width="14" height="14" patternUnits="userSpaceOnUse">
      <circle cx="7" cy="7" r="1.15" fill="#fff" opacity=".75"/>
    </pattern>
    <clipPath id="lpFace">
      <path id="lpFacePath" d="M262 40C204 38 166 72 156 122L151 150C149 163 140 176 128 191C118 203 114 212 118 219C121 224 130 226 140 226C145 227 147 232 145 239C143 246 146 251 145 257C144 263 140 268 142 275C145 284 152 290 152 300C154 318 176 330 206 328L214 400H372V300C384 262 382 196 360 140C340 88 312 42 262 40Z"/>
    </clipPath>
  </defs>
  <rect width="400" height="400" fill="url(#lpBg)"/>
  <circle cx="300" cy="120" r="150" fill="#fff" opacity=".08"/>
  <g class="lp-hero-sketch">
  <use href="#lpFacePath" fill="url(#lpHead)"/>
  <path d="M176 86C190 40 262 24 318 52C362 76 384 140 380 214C377 276 364 330 356 400H312C326 330 334 270 322 214C306 156 262 122 206 116C186 112 172 102 176 86Z" fill="#4e3a2e" opacity=".92"/>
  <g clip-path="url(#lpFace)">
    <rect x="110" y="120" width="150" height="160" fill="url(#lpDots)" opacity=".55"/>
  </g>
  <path d="M151 150C149 163 140 176 128 191C118 203 114 212 118 219C121 224 130 226 140 226" fill="none" stroke="#fff" stroke-width="1.6" opacity=".9"/>
  <path d="M152 150C152 164 146 178 137 192C129 204 127 212 131 218C134 222 140 224 146 225" fill="none" stroke="#d6f0a0" stroke-width="2" stroke-dasharray="4 4"/>
  <g fill="#fff"><circle cx="151" cy="150" r="3"/><circle cx="118" cy="219" r="3"/><circle cx="140" cy="226" r="3"/></g>
  </g>
</svg>`

function el(tag, cls, html) {
  const node = document.createElement(tag)
  if (cls) node.className = cls
  if (html != null) node.innerHTML = html
  return node
}

function buildPage(screen) {
  const title = screen.querySelector(':scope > h1')
  const modeTabs = screen.querySelector(':scope > .mode-tabs')
  const filesPanel = screen.querySelector('#files-panel')
  const faceIdPanel = screen.querySelector('#faceid-panel')
  const btn = screen.querySelector('#reconstruct-btn')
  const poseWarning = screen.querySelector('#pose-warning')
  if (!modeTabs || !filesPanel || !btn) return false   // beklenmeyen yapı: dokunma

  screen.classList.add('lp')
  document.body.classList.add('lp-on')
  title?.remove()

  const page = el('div', 'lp-page', `
    <header class="lp-nav">
      <a class="lp-logo" href="#lp-top">profil.</a>
      <nav class="lp-links">
        <a href="#lp-how">Nasıl çalışır?</a>
        <a href="#lp-guide">Fotoğraf rehberi</a>
        <a href="#lp-faq">Sık sorulanlar</a>
      </nav>
      <a class="lp-btn lp-btn-primary lp-start" href="#lp-upload">Simülasyona başla ${ARROW}</a>
    </header>

    <section class="lp-hero" id="lp-top">
      <div class="lp-hero-text">
        <span class="lp-pill">◇ Fotoğraftan 3D burun simülasyonu</span>
        <h1>Yeni profilini,<br>önce keşfet.</h1>
        <p>Olası değişimi hayal etmekle kalma. Fotoğraflarından 3D modelini oluştur, yeni bir bakış açısı kazan.</p>
        <div class="lp-actions">
          <a class="lp-btn lp-btn-primary lp-start" href="#lp-upload">Simülasyona başla ${ARROW}</a>
          <a class="lp-btn lp-btn-ghost" href="#lp-how">Nasıl çalışır? ${ARROW}</a>
        </div>
        <p class="lp-note">${INFO}<span>Yalnızca görselleştirme amaçlıdır. Tıbbi sonuç garantisi vermez.</span></p>
      </div>
      <div class="lp-hero-media">
        ${HERO_ART}
        <canvas class="lp-hero-3d" aria-label="Döndürülebilir 3D kafa modeli"></canvas>
        <span class="lp-chip lp-chip-top"><i></i>3D profil önizlemesi</span>
        <div class="lp-hero-caption">
          <div><strong>Yeni bir bakış açısı</strong><small>Temsili model · çevirmek için sürükle</small></div>
          <span class="lp-chip">↻ 3D</span>
        </div>
      </div>
    </section>

    <section class="lp-band">
      <div><b>01</b><span><strong>Sana ait fotoğraflar</strong><small>Ön, çapraz ve yan profiller</small></span></div>
      <div><b>02</b><span><strong>Kişisel 3D model</strong><small>Farklı açılardan inceleme</small></span></div>
      <div><b>03</b><span><strong>Daha bilinçli bir başlangıç</strong><small>Uzman görüşmesine hazırlık</small></span></div>
    </section>

    <section class="lp-how" id="lp-how">
      <div class="lp-head">
        <div><span class="lp-eyebrow">Nasıl çalışır?</span><h2>Yeni bir bakış açısına<br>üç adımda ulaş.</h2></div>
        <p>Kendi fotoğraflarınla başla.<br>Her adımın kontrolü sende olsun.</p>
      </div>
      <div class="lp-cards">
        <a class="lp-card" href="#lp-upload"><div class="lp-card-top"><b>01</b>${ARROW}</div>
          <div class="lp-card-chips"><span>Ön (0°)</span><span>Çaprazlar</span><span>Yan profiller</span></div>
          <h3>Fotoğraflarını ekle</h3><p>Önden, iki çaprazdan ve iki yandan çekilmiş 5 fotoğrafını yükle.</p></a>
        <a class="lp-card lp-card-accent" href="#lp-upload"><div class="lp-card-top"><b>02</b>${ARROW}</div>
          <div class="lp-card-chips"><span>Fotoğrafları kontrol et</span><span>3D model oluştur</span></div>
          <h3>3D modelini oluştur</h3><p>Fotoğrafların kontrol edilir, ardından modelin genellikle bir dakikadan kısa sürede hazır olur.</p></a>
        <a class="lp-card" href="#lp-upload"><div class="lp-card-top"><b>03</b>${ARROW}</div>
          <div class="lp-card-chips"><span>3D görünüm</span><span>Farklı açılardan incele</span></div>
          <h3>Olası görünümü keşfet</h3><p>Burnun kemerini, ucunu ve genişliğini milimetre milimetre değiştir; öncesiyle yan yana karşılaştır.</p></a>
      </div>
    </section>

    <section class="lp-upload-wrap" id="lp-upload">
      <div class="lp-upload-card">
        <div class="lp-upload-head"><h3>Fotoğraflarını ekle</h3><span>Adım 01 / 03</span></div>
        <div class="lp-upload-body"></div>
      </div>
      <div class="lp-guide" id="lp-guide">
        <span class="lp-eyebrow">İyi bir başlangıç için</span>
        <h2>Doğru açı.<br>Daha net bir model.</h2>
        <p>İlk adım, seni doğru yansıtan fotoğraflar. Çekime başlamadan önce küçük bir kontrol:</p>
        <ul>
          <li>${CHECK}Yüzünü eşit aydınlatan bir ortam seç.</li>
          <li>${CHECK}Kamerayı göz hizasında tut, yüzün kadrajın büyük kısmını kaplasın.</li>
          <li>${CHECK}Gözlüğü çıkar, alnını açık bırak.</li>
          <li>${CHECK}Nötr bir ifadeyle beş açıdan çek: ön, iki çapraz ve iki yan profil.</li>
        </ul>
        <p class="lp-guide-ready">5 fotoğraf gerekli; yukarı/aşağı, kafa ve kulak açıları ile video isteğe bağlı.</p>
      </div>
    </section>

    <section class="lp-disclaimer">
      ${INFO}
      <div><strong>Bir önizleme, tıbbi bir karar değil.</strong>
      <p>Simülasyon yalnızca görselleştirme amaçlıdır; tanı, tedavi veya sonuç garantisi sunmaz. Estetik bir işlemle ilgili kararlarını mutlaka uzman bir hekimle birlikte değerlendir.</p></div>
    </section>

    <section class="lp-faq" id="lp-faq">
      <div><span class="lp-eyebrow">Aklında soru kalmasın</span><h2>Başlamadan önce<br>merak ettiklerin.</h2><p>İlk adımı daha rahat atman için.</p></div>
      <div class="lp-faq-list">
        <details open><summary>Simülasyon gerçek sonucu gösterir mi?</summary>
          <p>Hayır. 3D simülasyon olası görünümü keşfetmek içindir. Cerrahi sonuçlar kişiden kişiye değişir; değerlendirme için uzman hekime danışmalısın.</p></details>
        <details><summary>Başlamak için hangi fotoğraflar gerekli?</summary>
          <p>Beş fotoğraf gerekli: önden (0°), sağ ve sol çaprazdan (yaklaşık 45°), sağ ve sol yandan (60°–90° profil). İyi ve eşit ışıkta, nötr ifadeyle, gözlüksüz ve alın açık çekilmiş olmalı. Kamerayla Tara sekmesi bu açıları sırayla yakalar.</p></details>
        <details><summary>Ek açı veya video ekleyebilir miyim?</summary>
          <p>Evet. Yukarıdan ve aşağıdan fotoğraflar, kafa ve kulak için sağ dik, sol dik ve kafa arkası fotoğrafları ya da başını yavaşça sağdan sola çevirdiğin 5–10 saniyelik bir video ekleyebilirsin.</p></details>
        <details><summary>Fotoğraflarım nereye gidiyor?</summary>
          <p>Fotoğrafların yalnızca bu uygulamanın çalıştığı bilgisayarda işlenir; herhangi bir dış servise gönderilmez.</p></details>
      </div>
    </section>

    <section class="lp-cta">
      <div><span class="lp-eyebrow">Yeni bir bakış açısıyla başla</span><h2>Değişimi önce keşfet.</h2><p>Fotoğraflarını hazırla, ilk adımı kendin için at.</p></div>
      <a class="lp-btn lp-btn-lime lp-start" href="#lp-upload">Simülasyona başla ${ARROW}</a>
    </section>

    <footer class="lp-footer">
      <div><span class="lp-logo">profil.</span><small>Kendine yeni bir açıdan bak.</small></div>
      <nav class="lp-links"><a href="#lp-how">Nasıl çalışır?</a><a href="#lp-guide">Fotoğraf rehberi</a><a href="#lp-faq">Sık sorulanlar</a></nav>
      <small>3D burun simülasyonu</small>
    </footer>
  `)

  // Gerçek yükleme öğelerini karta taşı (olay dinleyicileri öğelerle birlikte gelir).
  const body = page.querySelector('.lp-upload-body')
  const extras = el('details', 'lp-extras')
  extras.appendChild(el('summary', null, '<span>+</span> <em>İsteğe bağlı: yukarı/aşağı, kafa/kulak açıları ve 5–10 saniyelik video</em>'))
  const extrasLabel = extras.querySelector('summary em')
  // filesPanel: [temel satır, zorunlu ek açı başlığı + satırı, ...isteğe bağlı başlık/satırlar]
  // Zorunlu ek açılar (#optional-slot-row) dışarıda kalır; yalnız gerçekten isteğe bağlılar katlanır.
  const mustRow = filesPanel.querySelector('#optional-slot-row')
  const keep = new Set([filesPanel.querySelector('#slot-row'), mustRow, mustRow?.previousElementSibling])
  extras.append(...[...filesPanel.children].filter(child => !keep.has(child)))
  filesPanel.appendChild(extras)
  body.append(modeTabs, filesPanel)
  if (faceIdPanel) body.appendChild(faceIdPanel)
  body.append(btn)
  if (poseWarning) body.appendChild(poseWarning)

  // "Yalnız video" modunda video alanı zorunlu: kapalı kalmasın.
  modeTabs.addEventListener('click', () => {
    queueMicrotask(() => {
      const videoMode = modeTabs.children[2]?.classList.contains('active')
      if (videoMode) extras.open = true
      extrasLabel.textContent = videoMode
        ? 'Video: zorunlu açılar videodan seçilir'
        : 'İsteğe bağlı: yukarı/aşağı, kafa/kulak açıları ve 5–10 saniyelik video'
    })
  })

  // Sayfa içi bağlantılar #upload-screen içinde kayar (ekran sabit katman).
  page.addEventListener('click', (event) => {
    const link = event.target.closest('a[href^="#"]')
    if (!link) return
    const target = page.querySelector(link.getAttribute('href'))
    if (!target) return
    event.preventDefault()
    target.scrollIntoView({ behavior: 'smooth', block: link.classList.contains('lp-start') ? 'center' : 'start' })
  })

  screen.prepend(page)
  mountHero3D(page.querySelector('.lp-hero-media'), screen)
  return true
}

// Kart içinde Three.js ile dönen, fareyle/parmakla çevrilebilen kafa. Yüklenemezse çizim kalır.
function mountHero3D(media, screen) {
  const canvas = media?.querySelector('.lp-hero-3d')
  if (!canvas) return
  let renderer
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true })
  } catch {
    canvas.remove()
    return
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
  renderer.outputColorSpace = THREE.SRGBColorSpace

  const scene = new THREE.Scene()
  const camera = new THREE.PerspectiveCamera(26, 1, 0.01, 10)
  scene.add(new THREE.HemisphereLight(0xffffff, 0x4d6b5b, 2.2))
  const key = new THREE.DirectionalLight(0xffffff, 2.4)
  key.position.set(0.6, 0.8, 1)
  scene.add(key)
  const rim = new THREE.DirectionalLight(0xe8f6d8, 1.6)
  rim.position.set(-1, 0.4, -0.8)
  scene.add(rim)

  const controls = new OrbitControls(camera, canvas)
  controls.enableZoom = false
  controls.enablePan = false
  controls.enableDamping = true
  controls.autoRotate = true
  controls.autoRotateSpeed = 1.6
  controls.minPolarAngle = Math.PI * 0.3
  controls.maxPolarAngle = Math.PI * 0.62

  new GLTFLoader().load(HERO_MODEL, (gltf) => {
    const head = gltf.scene
    const skin = new THREE.MeshStandardMaterial({ color: 0xead8c8, roughness: 0.62, metalness: 0 })
    let geometry = null
    head.traverse((node) => {
      if (!node.isMesh) return
      node.material = skin
      if (!node.geometry.attributes.normal) node.geometry.computeVertexNormals()
      geometry ??= node.geometry
    })
    const box = new THREE.Box3().setFromObject(head)
    const center = box.getCenter(new THREE.Vector3())
    const size = box.getSize(new THREE.Vector3())
    head.position.sub(center)
    scene.add(head)

    // Yüz noktası ağı izlenimi: seyrek köşelerde küçük beyaz noktalar (yalnız yüzün ön yarısı).
    if (geometry) {
      const pos = geometry.attributes.position
      const pts = []
      for (let i = 0; i < pos.count; i += 7) {
        if (pos.getZ(i) - center.z > size.z * 0.12) pts.push(pos.getX(i) - center.x, pos.getY(i) - center.y, pos.getZ(i) - center.z)
      }
      const dots = new THREE.BufferGeometry()
      dots.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3))
      const cloud = new THREE.Points(dots, new THREE.PointsMaterial({ color: 0xffffff, size: 2.2, sizeAttenuation: false, transparent: true, opacity: 0.55 }))
      cloud.scale.setScalar(1.004)
      scene.add(cloud)
    }

    const dist = size.y * 2.55
    camera.position.set(dist * 0.82, size.y * 0.02, dist * 0.57)   // sola bakan çapraz profil
    controls.target.set(0, -size.y * 0.1, 0)
    controls.update()
    media.classList.add('lp-has-3d')
  }, undefined, () => canvas.remove())

  function resize() {
    const { width, height } = media.getBoundingClientRect()
    if (!width || !height) return
    renderer.setSize(width, height, false)
    camera.aspect = width / height
    camera.updateProjectionMatrix()
  }
  new ResizeObserver(resize).observe(media)
  resize()

  function frame() {
    if (!screen.isConnected) {   // tanıtım sayfası kapandı: kaynakları bırak
      controls.dispose()
      renderer.dispose()
      return
    }
    requestAnimationFrame(frame)
    controls.update()
    renderer.render(scene, camera)
  }
  frame()
}

function brandEditor() {
  const title = document.querySelector('#app-header h1')
  if (title) title.textContent = 'profil.'
  const logo = document.querySelector('#app-header .app-logo')
  if (logo) logo.remove()

  // Model ekranından tanıtım sayfasına dönüş. Sayfa yeniden yüklenir; model ve düzenlemeler kapanır.
  const left = document.getElementById('header-left')
  if (left && !left.querySelector('.lp-home')) {
    const home = el('button', 'hdr-btn lp-home', '<span aria-hidden="true">←</span> Ana sayfa')
    home.type = 'button'
    home.title = 'Ana sayfaya dön'
    home.addEventListener('click', () => {
      const modelOpen = document.getElementById('empty-state')?.style.display === 'none'
      if (modelOpen && !confirm('Ana sayfaya dönülsün mü? Açık model ve düzenlemeler kapanır; '
        + 'saklamak istiyorsan önce GLB/JSON indir.')) return
      location.reload()
    })
    left.prepend(home)
  }
}

function attach() {
  const screen = document.getElementById('upload-screen')
  if (!screen || screen.classList.contains('lp')) return !!screen
  return buildPage(screen) || true
}

brandEditor()
if (!attach()) {
  const observer = new MutationObserver(() => { if (attach()) observer.disconnect() })
  observer.observe(document.body, { childList: true })
}
