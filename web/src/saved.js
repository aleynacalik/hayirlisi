// Kayıtlı modeller: kaydet, listele, aç, sil (sunucu: /api/models, dosyalar HACK_DATA_DIR içinde)

const STYLE = `
#saved-models { width: min(560px, 100%); display: flex; flex-direction: column; gap: 6px; }
#saved-models .optional-heading { margin-bottom: 2px; }
.saved-row {
  display: flex; align-items: center; gap: 10px; padding: 8px 12px;
  background: #111; border: 1px solid rgba(255,255,255,.1); border-radius: 10px;
}
.saved-row .saved-label { flex: 1; color: rgba(255,255,255,.8); font-size: .8rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.saved-row .saved-date { color: rgba(255,255,255,.35); font-size: .68rem; }
.saved-row button {
  padding: 4px 10px; border-radius: 7px; font-size: .7rem; cursor: pointer;
  border: 1px solid rgba(255,255,255,.18); background: transparent; color: rgba(255,255,255,.75);
}
.saved-row button:hover { background: rgba(255,255,255,.12); color: #fff; }
.saved-row button.danger:hover { background: rgba(255,80,80,.18); border-color: rgba(255,80,80,.5); }
/* "profil." tanıtım sayfası (landing.css) açık teması */
#upload-screen.lp #saved-models { width: 100%; margin-top: 8px; scroll-margin-top: 96px; }
.lp-links a.lp-saved-link { font-weight: 600; color: var(--lp-green); opacity: 1; }
#upload-screen.lp .saved-row { background: #fff; border-color: var(--lp-line); }
#upload-screen.lp .saved-row .saved-label { color: var(--lp-ink); }
#upload-screen.lp .saved-row .saved-date { color: var(--lp-muted); }
#upload-screen.lp .saved-row button { border-color: var(--lp-line); color: var(--lp-ink); }
#upload-screen.lp .saved-row button:hover { background: var(--lp-green); border-color: var(--lp-green); color: #fff; }
#upload-screen.lp .saved-row button.danger:hover { background: #c0392b; border-color: #c0392b; color: #fff; }
`

/** "/models/<id>/model.glb" -> "<id>" (yoksa null). */
export function modelIdFromUrl(url) {
  const match = /\/models\/([0-9a-f]{12})\//.exec(url || '')
  return match ? match[1] : null
}

async function _errorText(res) {
  try {
    const body = await res.json()
    return typeof body.detail === 'string' ? body.detail : `HTTP ${res.status}`
  } catch {
    return `HTTP ${res.status}`
  }
}

/** Etiketi ve araç değerlerini sunucuya kaydeder. */
export async function saveModel(id, label, values) {
  const res = await fetch(`/api/models/${id}/save`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ label, values }),
  })
  if (!res.ok) throw new Error(await _errorText(res))
  return res.json()
}

function _formatDate(iso) {
  const date = new Date(iso)
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleString('tr-TR', { dateStyle: 'short', timeStyle: 'short' })
}

/**
 * Giriş ekranına "Kayıtlı modeller" listesini ekler. Kayıt yoksa hiçbir şey göstermez.
 * @param {HTMLElement} container
 * @param {(data: object) => void} onOpen  - /api/models/{id} yanıtıyla çağrılır
 */
export async function mountSavedList(container, onOpen) {
  if (!document.getElementById('saved-models-style')) {
    const style = document.createElement('style')
    style.id = 'saved-models-style'
    style.textContent = STYLE
    document.head.appendChild(style)
  }
  let items = []
  try {
    const res = await fetch('/api/models')
    if (res.ok) items = await res.json()
  } catch {
    return
  }
  if (!items.length) return

  const section = document.createElement('div')
  section.id = 'saved-models'
  const heading = document.createElement('div')
  heading.className = 'optional-heading'
  heading.textContent = 'Kayıtlı modeller'
  section.appendChild(heading)

  for (const item of items) {
    const row = document.createElement('div')
    row.className = 'saved-row'
    const label = document.createElement('span')
    label.className = 'saved-label'
    label.textContent = item.label
    const date = document.createElement('span')
    date.className = 'saved-date'
    date.textContent = _formatDate(item.saved_at)
    const open = document.createElement('button')
    open.textContent = 'Aç'
    const remove = document.createElement('button')
    remove.className = 'danger'
    remove.textContent = 'Sil'

    open.addEventListener('click', async () => {
      open.disabled = true
      try {
        const res = await fetch(`/api/models/${item.id}`)
        if (!res.ok) throw new Error(await _errorText(res))
        onOpen(await res.json())
      } catch (err) {
        alert(`Model açılamadı: ${err.message}`)
        open.disabled = false
      }
    })
    remove.addEventListener('click', async () => {
      if (!confirm(`"${item.label}" kaydı ve 3D modeli kalıcı olarak silinsin mi? Bu geri alınamaz.`)) return
      const res = await fetch(`/api/models/${item.id}`, { method: 'DELETE' })
      if (!res.ok) { alert(`Silinemedi: ${await _errorText(res)}`); return }
      row.remove()
      updateNavLink()
      if (!section.querySelector('.saved-row')) section.remove()
    })

    row.append(label, date, open, remove)
    section.appendChild(row)
  }
  // Tanıtım sayfası "Oluştur" düğmesini kendi bölümüne taşır; liste düğmenin hemen altında dursun.
  const anchor = container.querySelector('#reconstruct-btn')?.parentElement ?? container
  anchor.appendChild(section)

  // Tanıtım sayfasının üst menüsüne listeye kaydıran "Kayıtlarım (n)" bağlantısı.
  const navLinks = container.querySelector('.lp-nav .lp-links')
  let navLink = null
  if (navLinks) {
    navLink = document.createElement('a')
    navLink.className = 'lp-saved-link'
    navLink.href = '#saved-models'
    navLinks.prepend(navLink)
  }
  function updateNavLink() {
    if (!navLink) return
    const count = section.querySelectorAll('.saved-row').length
    if (count) navLink.textContent = `Kayıtlarım (${count})`
    else navLink.remove()
  }
  updateNavLink()
}
