// K3'ün GERÇEK deformasyon kodunu (web/src/deform.js) tarayıcı olmadan çalıştırır. Yalnız test köprüsü (K4).
// Kullanım: node tests/ui_deform_runner.mjs <girdi.json> <cikti.json>
//   girdi : { regions: "<nose_regions.json yolu>", base: [x,y,z,...] (GLB köşe sırası, metre),
//             flame_idx: [GLB köşesi -> FLAME köşesi], anchors: {ad: [x,y,z]}, cases: [ {araç: değer}, ... ] }
//   çıktı : { out: [ [x,y,z,...] her durum için deforme edilmiş konumlar ]  }
// Arayüzdeki akış (web/src/main.js) taklit edilir: bindFlameTools -> applyDeformations -> weldSeamNormals gerekmez (normal ölçülmez).
import { readFileSync, writeFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
// DEFORM_JS ortam değişkeni: önerilen bir düzeltmeyi (geçici kopya) K3'ün dosyasına dokunmadan ölçmek için.
const deformPath = process.env.DEFORM_JS ? resolve(process.env.DEFORM_JS) : resolve(here, '..', 'web', 'src', 'deform.js')
const { bindFlameTools, applyDeformations } = await import(pathToFileURL(deformPath).href)

const [inPath, outPath] = process.argv.slice(2)
const job = JSON.parse(readFileSync(inPath, 'utf-8'))
const regions = JSON.parse(readFileSync(job.regions, 'utf-8'))
const base = Float32Array.from(job.base)
const { meshTools } = bindFlameTools(regions.tools, job.flame_idx)

const out = job.cases.map(values => Array.from(applyDeformations(base, meshTools, values, job.anchors)))
writeFileSync(outPath, JSON.stringify({ out }))
console.log(`${job.cases.length} durum, ${base.length / 3} köşe, ${Object.keys(meshTools).length} araç`)
