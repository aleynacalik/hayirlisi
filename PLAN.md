# PLAN: Fotoğraftan 3D Burun Simülasyonu

Kod dondurma: **6 Aralık 12.30**. Test üretimi 12.30-13.00, sunum 13.30-16.00 (takım başı 5 dk).
Puan kuralı: test setindeki Kişi 1'in modeli 10 dakikada çıkmazsa takım puan alamaz.

## 0. Ekip ve makineler

| Kişi | Görev | Bilgisayar | Claude |
|---|---|---|---|
| K1 | Geometri: fotoğraf kontrolü, FLAME oturtma, burun ince ayarı | Monster (RTX 3050 Ti), **demo makinesi** | Pro 1 |
| K2 | Doku, GLB, sunucu, hız | Excalibur (GTX 1650), **yedek demo** | Pro 2 |
| K3 | Arayüz, burun araçları, karşılaştırma, dışa aktarma | MacBook Air M2 | Pro 3 |
| K4 | Test, mm doğrulama, README, lisanslar, sunum, kayıt | HP Victus (RX 6500M, CPU testi) | Yok* |

\* K4 metin işleri için boşta kalan bir hesabı kısa süreli kullanabilir.

Model: varsayılan Sonnet. Opus yalnızca mimari kararlar ve 30 dakikadan uzun süren hatalar için.

---

## 1. Yöntem

### 1.1 Girdi ve fotoğraf kontrolü (K1, F1-F2)
1. Yükle: `ImageOps.exif_transpose` (iPhone döndürme), HEIC için `pillow-heif`, uzun kenarı 1600 px'e indir.
2. MediaPipe Face Landmarker (`output_facial_transformation_matrixes=True`, `output_face_blendshapes=True`): 478 nokta, baş pozu, ifade.
3. Kontroller ve sade dildeki uyarılar:
   - Yüz yok: "Yüz bulunamadı"
   - Yaw: ön |yaw| < 12°, çaprazlar 25°-65°, yanlış yuvadaysa "Bu fotoğraf sol çapraz gibi görünüyor"
   - Bulanıklık (Laplacian varyansı), yüzün kadrajdaki payı, aşırı karanlık/parlak
   - Gülümseme veya ağız açık (blendshape): "Nötr ifadeyle çekin"
4. Sağ/sol yuvası karışırsa yaw işaretine göre **otomatik düzelt** ve uyar. Kullanıcının seçimine güvenme.

### 1.2 FLAME oturtma (K1, F3)
- **FLAME'i doğrusal kullan:** `V = T + S·β + E·ψ`. Fotoğraflar nötr olduğu için çene/boyun pozu yok, LBS gerekmez. Baş dönüşü kameraya yüklenir, bu yüzden model kendiliğinden kanonik pozda çıkar.
- **Nokta eşlemesi (bir kez, şablon üzerinde):** MediaPipe kanonik yüz modelini (Apache 2.0) FLAME şablonuna ölçek + rijit + ICP ile hizala. Her MediaPipe noktası için en yakın FLAME üçgeni ve barisentrik koordinat -> `contract/mp2flame.npz`. Kayan yüz çevresi noktalarını kullanma; göz, kaş, dudak ve **burun** noktalarını kullan.
- **Kamera:** her görünüm için zayıf perspektif (R, t, s). Başlangıç değeri MediaPipe dönüşüm matrisinden.
- **Ölçek:** FLAME metrik ama zayıf perspektifte boyut belirsiz kalır. İris çapı ≈ 11,7 mm ile `s` ölçeğini sabitle. Böylece kaydırıcıdaki mm gerçek mm'e yaklaşır. Sınırını sunumda söyle.
- **Optimizasyon (PyTorch, Adam):**
  - Aşama A (150 adım): yalnız kameralar
  - Aşama B (300 adım): β (ilk 100) + ψ (ilk 20) + kameralar
  - Kayıp: Σ görünüm ||proj(V) − nokta||², burun noktaları ×3, + λβ||β||² + λψ||ψ||²
  - Beklenen süre: birkaç saniye. 4 GB ekran kartı sorun değil.

### 1.3 Burun ince ayarı (K1, F3; benzerlikte kilit)
- Burun bölgesi maskesi (yaklaşık 300-500 köşe) üzerinde serbest köşe ofsetleri D.
- Kayıp: 3 görünümde burun noktalarının izdüşüm hatası + λL·||L(V+D) − L(V)||² (Laplacian, pürüzsüzlük) + λD·||D||². Maske kenarında ağırlık sıfıra iner, dikiş oluşmaz.
- Profil fotoğrafı verilmişse (ek iş): arka plan maskesinden profil silüeti, burun sırtı ve ucu için silüet kaybı. A3 puanını doğrudan artırır.
- Doğrulama: model, ön fotoğrafın kamerasıyla üst üste çizilir ve burun hatları gözle karşılaştırılır. **Bu kontrolü kişi kendi ekranında yapar, Claude'a görüntü verilmez.**

### 1.4 Doku (K2, F4)
- **UV:** FLAME UV dosyası lisansı uygunsa onu kullan. Değilse veya yoksa `xatlas` (MIT) ile şablonda bir kez UV aç. Hangisi olursa sabittir.
- **Bir kez önceden hesapla:** 2048² dokudaki her teksel için (üçgen no, barisentrik) -> `texel_map.npz`.
- **Her kişi için:**
  1. Teksel 3D konumu ve normali (vektörel)
  2. Her görünüme izdüşüm; görünürlük için teksel noktalarından nokta-splat z-buffer (`np.minimum.at`). Çapraz fotoğrafta burnun yanağı kapatması böyle çözülür.
  3. Ağırlık = görünürlük × max(0, n·v)⁴ × yüz maskesi. Yüzün ortası ön fotoğraftan, yanaklar ve kulaklar çaprazlardan gelir.
  4. Renk denkleştirme: çaprazların Lab ortalama ve sapmasını örtüşen bölgede ön fotoğrafa eşitle.
  5. Yumuşak harmanlama (ağırlıkları bulanıklaştır), boşlukları `cv2.inpaint` ile doldur, UV adalarını 4-8 px genişlet.
- Görülmeyen başın arkası: ten/saç ortalama rengi. Kabul edilebilir, sunumda söyle.

### 1.5 GLB ve sunucu (K2, F12)
- `pygltflib` ile tek mesh: konum (m), normal, UV, gömülü JPEG doku (2048, kalite 90), `_FLAME_IDX` (float).
- FastAPI süreç başında MediaPipe'ı, FLAME'i, `texel_map`'i ve modeli **bir kez** belleğe yükler (hız için kritik).
- Her aşamanın süresi ölçülür ve yanıtta döner.

### 1.6 Arayüz ve araçlar (K3, F5-F11)
- Deformasyon tarayıcıda yapılır: `pos = base + Σ araç(değer, ağırlık)`. Saf fonksiyon olduğu için sıfırla/geri al kolaydır. Her değişimden sonra normaller yeniden hesaplanır.
- Araç tipleri:
  - `translate`: eksen yönünde değer × ağırlık
  - `rotate`: pivot etrafında X ekseninde açı × ağırlık
  - `width`: X'e göre simetrik; her taraf değer/2 kadar kayar, toplam genişlik değişimi = değer
- Ağırlıklar şablonda bir kez hesaplanır (anatomik noktalardan uzaklık + smoothstep düşüş). Maksimum ağırlık = 1, böylece kaydırıcı değeri gerçek yer değiştirmeye eşittir.
- Karşılaştırma: aynı kamera; yan yana iki görünüm; perde için `setScissor` ile iki çizim.
- Görünümler: ön 0°, ±45°, ±90°, alt; hedef = `anchors.pronasale`. Araç seçilince referans görünüme yumuşak geçiş.
- Başlıkta **canlı saat** göster: ekran kaydında saatin görünmesi şartını garanti eder.

---

## 2. Burun araçları

| Ad | Araç | Tip | Birim, aralık | Görünüm |
|---|---|---|---|---|
| dorsum | Burun sırtı kemeri | translate +Z | mm, −4/+2 | Profil |
| tip_projection | Burun ucu çıkıklığı | translate +Z | mm, ±4 | Profil, alt |
| tip_rotation | Burun ucu kalkıklığı | rotate X, pivot subnasale | **derece**, ±15 | Profil |
| tip_width | Burun ucu genişliği | width | mm, −3/+1 | Ön, alt |
| alar_base | Kanat tabanı genişliği | width | mm, −4/+2 | Ön, alt |
| dorsum_width | Burun sırtı genişliği | width | mm, ±2 | Ön |

Ek araçlar (F14): kök, uzunluk, kolumella, kanat açıklığı, eğrilik, uç üstü çukurluğu.
Aralıklar rapordan alındı (sunumdaki demo farklıydı). Fırsat olursa görevliye sorun.

---

## 3. Veri formatları

**POST /api/check** (her fotoğraf yüklenir yüklenmez, F2)
`multipart: image, slot` -> `{ "ok": true, "slot_detected": "left45", "yaw": -41.2, "warnings": ["..."] }`

**POST /api/reconstruct**
`multipart: front, right45, left45 [, right90, left90, video]`
```json
{ "model_url": "/models/<id>/model.glb",
  "anchors": { "nasion":[x,y,z], "rhinion":[...], "pronasale":[...], "subnasale":[...], "alar_l":[...], "alar_r":[...] },
  "seconds": { "check":0.4, "fit":3.1, "nose":1.2, "texture":6.0, "glb":0.8, "total":11.5 },
  "warnings": [] }
```

**Python içi, K1 -> K2:** `FitResult`
```python
verts: float32 (5023, 3)   # metre, kanonik poz
cams:  list[dict]          # {view, R(3x3), t(3), s, img_wh}
images: dict[view, ndarray]  # yalnız bellekte; diske debug için yazılırsa repo dışına
```

**contract/nose_regions.json** (K3 üretir, K1 ve K2 okur)
```json
{ "version": 1,
  "anchors": { "pronasale": 3526, "subnasale": 0, "...": 0 },
  "tools": {
    "dorsum": { "label":"Burun sırtı kemeri", "type":"translate", "axis":[0,0,1],
                "unit":"mm", "min":-4, "max":2, "view":"right90",
                "idx":[...], "w":[...] },
    "tip_rotation": { "type":"rotate", "axis":[1,0,0], "pivot":"subnasale",
                      "unit":"deg", "min":-15, "max":15, "view":"right90", "idx":[], "w":[] } } }
```
Örnekteki indeks numaraları yer tutucudur.

**Değişiklik JSON'u** (dışa aktarma, F12)
```json
{ "model": "model.glb", "created": "2026-12-06T12:41:00+03:00",
  "units": { "length":"mm", "angle":"deg" },
  "tools": [ { "name":"dorsum", "label":"Burun sırtı kemeri", "value":-1.5, "unit":"mm" } ] }
```
Düzenlenmemiş `model.glb` + bu JSON zorunludur. Düzenlenmiş GLB ek olarak verilebilir.

**Örnek varlıklar (yüzsüz, repoda):** `web/public/sample/template.glb` (şablon + desen dokusu + `_FLAME_IDX`). K3 sunucuyu beklemeden bununla çalışır.

---

## 4. Saat saat görevler

### Kilometre taşları
- **M0 16.30:** kurulumlar tamam, FLAME npz, şablon GLB tarayıcıda dönüyor
- **M1 21.00:** fotoğraf -> dokulu GLB -> tarayıcıda dönüyor (kaba da olsa uçtan uca)
- **M2 03.00:** F1-F12 tamam
- **M3 07.00:** benzerlik ve hız iyileştirildi, süre < 1 dk
- **M4 10.00:** özellik dondurma
- **M5 12.30:** v1.0 etiketi

### K1, geometri
| Saat | Görev | Bitti ölçütü |
|---|---|---|
| 15.00-16.30 | FLAME indir, pkl -> `flame.npz`, doğrusal FLAME katmanı, MediaPipe kurulumu | Şablon ve β=rastgele mesh OBJ olarak açılıyor |
| 16.30-18.00 | `mp2flame.npz` eşlemesi, fotoğraf kontrolü (F2) | 3 fotoğrafta yaw/uyarı doğru, eşleme şablonda görsel kontrol edildi |
| 18.00-20.00 | Çok görünümlü oturtma | Ortalama izdüşüm hatası < 4 px, süre < 10 sn |
| 20.00-21.00 | K2 ile entegrasyon | **M1** |
| 21.00-00.00 | Burun ince ayarı | Profil/ön üst üste çizimde burun hattı oturuyor |
| 00.00-03.00 | İris ölçeği, yuva otomatik düzeltme, hata yolları | Kötü fotoğrafta çökmeden uyarı |
| 03.00-07.00 | Benzerlik iyileştirme, profil fotoğrafı silüeti (ek) | 3 ekip üyesinde A1 "iyi" |
| 07.00-10.00 | Video (F13, yalnız zaman kalırsa) | — |

### K2, doku ve sunucu
| Saat | Görev | Bitti ölçütü |
|---|---|---|
| 15.00-16.30 | Kurulum, FastAPI iskeleti, UV kararı, şablon GLB yazıcı | `template.glb` repoda, `_FLAME_IDX` var |
| 16.30-19.00 | `texel_map.npz`, izdüşüm + z-buffer, tek görünüm doku | Ön fotoğraftan doku, burun-yanak sızması yok |
| 19.00-21.00 | 3 görünüm harmanlama, `/api/reconstruct` | **M1** |
| 21.00-00.00 | Renk denkleştirme, dikiş, inpaint, ada genişletme | Döndürünce dikiş izi görünmüyor |
| 00.00-03.00 | Süre ölçümü, sıcak yükleme, hata yanıtları, Excalibur'da çalıştırma | `seconds` dönüyor; Monster'da toplam < 60 sn |
| 03.00-07.00 | Hız optimizasyonu, doku kalitesi | **M3** |
| 07.00-10.00 | Fark haritası verisi (F16), pafta (F17) için sunucu tarafı | — |

### K3 (Samet), arayüz
| Saat | Görev | Bitti ölçütü |
|---|---|---|
| 15.00-16.30 | Vite + Three.js iskeleti, şablon GLB görüntüleme (F5) | Döndürme ve yakınlaştırma çalışıyor |
| 16.30-19.00 | `nose_regions.json` (anatomik noktalar, ağırlıklar, ısı haritasıyla kontrol), 6 araç (F6) | Her araç yumuşak, simetrik; mm testi geçiyor |
| 19.00-21.00 | Yükleme ekranı (F1-F2), ilerleme, süre | **M1** |
| 21.00-00.00 | 6 görünüm (F10), araca göre kamera (F7) | Tek tıkla geçiş |
| 00.00-03.00 | Yan yana (F8), perde (F9), sıfırla/geri al (F11), dışa aktarma (F12), canlı saat | **M2** |
| 03.00-07.00 | Cila: boş/hata durumları, etiketler, büyük kontroller | Hekim gibi kullanıcı yardımsız kullanabiliyor |
| 07.00-10.00 | F18 süre, F14 ek araçlar, F16 fark haritası, F17 pafta, F15 ölçüm, F19 mobil | Sırayla, her biri ayrı commit |

### K4, test ve teslim
| Saat | Görev | Bitti ölçütü |
|---|---|---|
| 15.00-16.30 | Repo, `.gitignore`, ekip fotoğraf seti (repo dışında), Victus'ta CPU kurulumu | 4 kişinin ön/45°/90° seti hazır |
| 16.30-21.00 | Lisans tablosu, README iskeleti, mm doğrulama betiği | Betik: model + JSON -> ölçülen yer değiştirme |
| 21.00-03.00 | Her entegrasyonda uçtan uca test, hata listesi | Her hata kişiye atanmış |
| 03.00-07.00 | Kötü fotoğraf testleri (bulanık, gözlük, ters yuva, HEIC, döndürülmüş) | Hiçbiri çökertmiyor |
| 07.00-10.00 | 5-7 slayt, jüri sorularına cevaplar, demo senaryosu | Slayt taslağı hazır |
| 10.00-12.30 | Prova, 2-3 dk demo kaydı, README son hâli | **M5** |

### Herkes: 10.00-12.30
- 10.00 özellik dondurma, yalnız hata düzeltme
- 10.30 Monster'da **temiz klonla** tam prova, süre ölçümü
- 11.30 ikinci prova, Excalibur'da da
- 12.00 README, lisanslar, test modelleri klasörü, yükleme kodu hazır
- 12.30 `git tag v1.0`, push

### 12.30-13.00 test üretimi
- Monster prizde, yüksek performans modu, gereksiz uygulamalar kapalı
- Ekran kaydı başladı, saat görünüyor
- Önce Kişi 1, sonra Kişi 2 ve 3
- Her model için GLB + JSON dışa aktarılıyor
- 13.00'te kayıt ve dosyalar hackathon.prosicht.com'a yükleniyor

### Uyku
En az 3 saat, ikili vardiya. Öneri: K2 + K4 02.30-05.30, K1 + K3 05.30-08.30. M2'den önce kimse uyumasın.

---

## 5. En büyük 5 risk

| # | Risk | Erken işaret | B planı |
|---|---|---|---|
| 1 | FLAME dosyası gecikir veya yüklenmez (kayıt onayı, chumpy/pkl hatası, UV lisansı) | 16.00'da `flame.npz` yok | İkinci kişi de kayıt olsun; pkl'yi stub sınıflarla aç veya `smplx` ile oku, npz'ye çevir; UV için xatlas |
| 2 | Burun ortalama kalır, kişi tanınmaz | 00.00'da üst üste çizimde burun oturmuyor | Burun nokta ağırlığını artır, ince ayar adımlarını uzat, profil silüeti; benzerlik ağırlıkla dokudan gelir, dokuyu önceliklendir |
| 3 | Dokuda hayalet/dikiş (poz hatası, renk farkı) | Döndürünce çift kaş, renk sınırı | Yüz ortasında yalnız ön fotoğraf; çaprazları yalnız yanaklar/kulaklar için; güçlü kenar yumuşatma |
| 4 | Girdi sürprizleri (HEIC, EXIF döndürme, yanlış yuva, 45°'de MediaPipe kaçırır) | Ekip setinde hata | pillow-heif + exif_transpose; yaw ile yuva düzeltme; çapraz başarısızsa ön fotoğrafla devam ve uyarı |
| 5 | Entegrasyon gecikir veya test anında makine sorun çıkarır | 21.00'da M1 yok | M1'i sahte modülle bile 21.00'da kapat; Excalibur'da aynı etiket hazır; varlıklar yerelde; iki tam prova |

---

## 6. Kontrol listesi

### Kurulum (M0, 16.30)
- [ ] FLAME 2023 Open indirildi, lisans metni okundu
- [ ] `assets/flame/flame.npz` üretildi (repoya girmez)
- [ ] UV kaynağı belirlendi (FLAME UV / xatlas), lisansı yazıldı
- [ ] `face_landmarker.task` indirildi
- [ ] Repo açıldı; `CLAUDE.md`, `PLAN.md`, `.gitignore`, `.claude/settings.json` eklendi
- [ ] Fotoğraf klasörü repo dışında, herkes aynı yapıyı kullanıyor
- [ ] Monster ve Excalibur: `torch.cuda.is_available()` True
- [ ] Victus: CPU kurulumu çalışıyor
- [ ] MacBook: Vite projesi açılıyor
- [ ] `web/public/sample/template.glb` tarayıcıda dönüyor
- [ ] Herkes `/model` ile Sonnet'te başladı

### Zorunlular (M2, 03.00)
- [ ] F1 Üç fotoğraf yükleme, etiketli alanlar ve örnek poz çizimi
- [ ] F2 Eksik/uygunsuz fotoğrafta sade dilde uyarı
- [ ] F3 Kişiye özgü 3D kafa, burun ortalama değil
- [ ] F4 Fotoğraftan ten dokusu (kaş, göz, dudak tanınıyor)
- [ ] F5 Fare/dokunmayla döndürme ve yakınlaştırma
- [ ] F6 6 temel araç, değer mm/derece olarak görünüyor
- [ ] F7 Araç seçilince kamera referans görünüme geçiyor
- [ ] F8 Öncesi/sonrası yan yana
- [ ] F9 Perde karşılaştırma
- [ ] F10 6 standart görünüm tek tıkla
- [ ] F11 Sıfırla ve geri al
- [ ] F12 GLB (dokulu) + değişiklik JSON'u dışa aktarma
- [ ] İlerleme göstergesi ve geçen süre
- [ ] Başlıkta canlı saat

### Kalite (M3, 07.00)
- [ ] mm doğrulama betiği 6 aracı geçiyor (hata < 0,2 mm)
- [ ] Araçlar simetrik, kenarda basamak/yırtılma yok, uç değerlerde anatomik
- [ ] 3 ekip üyesinde benzerlik gözle "iyi"
- [ ] Döndürünce dikiş/hayalet yok
- [ ] Monster'da yüklemeden düzenlenebilir modele < 60 sn
- [ ] Kötü fotoğraf testlerinin hiçbiri çökertmiyor

### Ek özellikler (sırayla, her biri ayrı commit)
- [ ] F18 Süre ekranda
- [ ] F14 6 ek araç
- [ ] F16 mm fark haritası
- [ ] F17 6 görünüm pafta (PNG/PDF)
- [ ] F15 Ölçüm çizgileri
- [ ] F13 Video kullanımı
- [ ] F19 Mobil uyumlu arayüz

### Teslim (M5, 12.30)
- [ ] README: kurulum, donanım, mimari, modeller ve lisanslar (ticari kısıtlılar işaretli)
- [ ] Repo herkese açık veya jüriye erişim verildi
- [ ] Temiz klonla prova (Monster ve Excalibur)
- [ ] 5-7 slayt PDF, 5 dakikalık anlatım prova edildi
- [ ] Jüri soruları için cevaplar hazır (raporun son sayfasındaki 8 soru)
- [ ] Sunumda gizlilik önlemleri satırı
- [ ] 2-3 dk demo kaydı
- [ ] `git tag v1.0` ve push
- [ ] 6 karakterlik yükleme kodu elde

### Test üretimi (12.30-13.00)
- [ ] Monster prizde, performans modu, bildirimler kapalı
- [ ] Ekran kaydı başladı, saat görünüyor
- [ ] Kişi 1 modeli (< 10 dk) + GLB + JSON
- [ ] Kişi 2 modeli + GLB + JSON
- [ ] Kişi 3 modeli + GLB + JSON
- [ ] Kayıt, sunum, rapor ve modeller yüklendi (dosya başı ≤ 2 GB, toplam ≤ 6 GB)

### Etkinlik sonrası
- [ ] Gönüllü fotoğrafları ve onlardan üretilen modeller tüm makinelerden silindi
