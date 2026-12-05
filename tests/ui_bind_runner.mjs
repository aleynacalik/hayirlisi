// web/src/deform.js bindFlameTools'u (alt bölme ebeveynleriyle) tarayıcısız çalıştırır; araç başına GLB köşe ağırlıklarını döker.
// Kullanım: node tests/ui_bind_runner.mjs <girdi.json> <cikti.json>
//   girdi : { regions: "<nose_regions.json yolu>", flame_idx: [...], flame_pa: [...]|null, flame_pb: [...]|null }
//   çıktı : { tools: { ad: { idx: [GLB köşesi...], w: [...] } } }
import { readFileSync, writeFileSync } from 'node:fs'
import { pathToFileURL, fileURLToPath } from 'node:url'
import { resolve, dirname } from 'node:path'

const here = dirname(fileURLToPath(import.meta.url))
const deformPath = process.env.DEFORM_JS ? resolve(process.env.DEFORM_JS) : resolve(here, '..', 'web', 'src', 'deform.js')
const { bindFlameTools } = await import(pathToFileURL(deformPath).href)

const [inPath, outPath] = process.argv.slice(2)
const job = JSON.parse(readFileSync(inPath, 'utf-8'))
const regions = JSON.parse(readFileSync(job.regions, 'utf-8'))
// Tarayıcıda öznitelikler Float32Array gelir; aynı tür burada da kullanılır.
const f32 = a => (a ? Float32Array.from(a) : null)
const { meshTools } = bindFlameTools(regions.tools, f32(job.flame_idx), f32(job.flame_pa), f32(job.flame_pb))

const tools = Object.fromEntries(Object.entries(meshTools).map(([n, t]) => [n, { idx: t.idx, w: t.w }]))
writeFileSync(outPath, JSON.stringify({ tools }))
console.log(`${job.flame_idx.length} köşe, ${Object.keys(tools).length} araç`)
