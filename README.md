# Fotoğraftan 3D Burun Simülasyonu

Marmara Bölgesi Yapay Zekâ Hackathonu (5-6 Aralık 2026).
Kurulum, donanım ve mimari teslimden önce eklenecek.

## Modeller ve lisanslar

Durum: **doğrulandı** = resmi sayfadan/paket meta verisinden okundu (5 Aralık 2026); **bilinen** = henüz kaynağından okunmadı.
⚠ = ticari kullanımda kısıt veya ek yükümlülük var.

| Bileşen | Ne için | Sürüm | Lisans | Ticari kullanım | Durum / Not |
|---|---|---|---|---|---|
| MediaPipe (kütüphane) | Yüz noktaları, baş pozu, ifade | 1.3.0 | Apache 2.0 | Serbest | Doğrulandı (GitHub LICENSE, PyPI) |
| MediaPipe Face Landmarker (`face_landmarker.task`) | Model dosyası (BlazeFace + FaceMesh V2 478 nokta + blendshape) | float16, 3,76 MB | Apache 2.0 (model kartı beyanı) | Kartta kısıt yok | [Model kartı](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) `license: apache-2.0` diyor ve dosyanın Google'ın resmi dosyasıyla birebir aynı olduğunu belirtiyor. Kartta LICENSE/NOTICE dosyası yok, üç model kartı PDF'inin içeriği okunamadı (kart "her PDF Apache 2.0 der" diyor). Kullanım dışı: tanıma/gözetim, 80°'den fazla dönmüş yüzler. Yüz tanıma yapmıyoruz |
| MediaPipe kanonik yüz modeli | Kullanılmıyor (`mp2flame` FLAME embedding'inden üretilir) | | Belirsiz | ? | Belge sayfalarında lisans yok. Dosya MediaPipe deposunda duruyor (depo lisansı Apache 2.0) ama dosyaya özel bir lisans notu var mı kontrol edilmedi. Kullanılmadığı için teslimi etkilemez |
| ⚠ FLAME 2023 **Open** | 3D kafa modeli (şekil/ifade uzayı) | 2023 Open | CC BY 4.0 | İzinli | Doğrulandı ([modellicense](https://flame.is.tue.mpg.de/modellicense.html)). Atıf, lisans bağlantısı ve değişiklik belirtme zorunlu. Pornografik, sahte, karalayıcı veya yanıltıcı içerikte kullanılamaz. Kayıt/giriş gerekir. Model dosyaları **repoya konmaz** (`assets/flame/`); herkes kendi hesabıyla indirir, repoda yalnız dönüştürme kodu (`geometry/convert_flame.py`) bulunur. Yapılan değişiklik: pkl, içerik değiştirilmeden düz numpy formatına (`flame.npz`) çevrildi. FLAME şablonundan türeyen çıktılar (ör. `template.glb`) atıfla repoda bulunabilir. FLAME 2017/2019/2020 ve standart 2023 yalnız ticari olmayan araştırma içindir, **kullanılmaz** |
| FLAME texture space (UV/doku dosyaları) | **Kullanılmıyor** | | CC BY-NC-SA 4.0 | Yasak (kullanmıyoruz) | Lisans doğrulandı ([texturelicense](https://flame.is.tue.mpg.de/texturelicense.html)): ticari kullanım yok, türevler aynı lisansla. **Projede hiçbir yerde kullanılmaz**: UV her şablonda `xatlas` ile açılır. K2'nin bildirdiğine göre FLAME 2023 Open paketinde UV dosyası da yok (paketi ben açıp doğrulamadım) |
| ⚠ FLAME masks (`FLAME_masks.pkl`) | Burun/yüz bölgesi köşe maskeleri | | **Belirtilmemiş** | ? | Model lisansı yalnız FLAME modellerini kapsıyor; maskeler listede yok (modellicense, datalicense okundu, 5 Aralık 2026). **Kullanılmaz, repoya girmez.** Burun köşeleri kendi çalışmamızla seçilir |
| ⚠ FLAME MediaPipe landmark embedding | MediaPipe→FLAME nokta eşlemesi | | **Belirtilmemiş** | ? | Aynı durum: lisans metinlerinde adı geçmiyor. Dosya **repoya girmez**; herkes FLAME sitesinden kendi hesabıyla indirir. Türev dosya `contract/mp2flame.npz` de repoda tutulmaz (`.gitignore`), herkes kendi makinesinde `geometry/make_mp2flame.py` ile üretir (komut aşağıda). Yalnız ticari olmayan hackathon kullanımı |
| Three.js | 3D görüntüleme (web) | | MIT | Serbest | Bilinen |
| FastAPI | Sunucu | | MIT | Serbest | Bilinen |
| PyTorch | FLAME oturtma (optimizasyon) | 2.15.0 (CPU) | BSD-3-Clause ve ek bileşen lisansları (Apache-2.0, MIT, vb.) | Serbest | Doğrulandı (paket meta verisi) |
| xatlas (Python bağlayıcı) | FLAME şablonunda UV açma (`texture/make_flame_template.py`, bir kez) | 0.0.11 (`server/requirements.txt`) | MIT | Serbest | Doğrulandı (xatlas ve mworchel/xatlas-python MIT). Üretilen UV `template.glb` içine gömülür. MIT gereği telif/lisans notu korunur (aşağıda Atıflar) |
| ⚠ pillow-heif | HEIC okuma | 1.9.0 | Kaynak: BSD-3-Clause. **Binary wheel: GPLv2** | Dikkat | Doğrulandı ([LICENSES_bundled](https://github.com/bigcat88/pillow_heif/blob/master/LICENSES_bundled.txt)). Wheel içinde libheif (LGPLv3), libde265 (LGPLv3), x265 (GPLv2). Depomuz kütüphaneyi yeniden dağıtmıyor, `pip install` ile kurulur; ama jüriye hazır paket verilirse GPL yükümlülüğü doğar. README'de belirtilecek |
| pygltflib | GLB yazma | 1.16.5 | MIT | Serbest | Doğrulandı (paket meta verisi) |
| numpy | Dizi işlemleri | 2.4.6 | BSD-3-Clause ve ek bileşen lisansları | Serbest | Doğrulandı (paket meta verisi) |
| trimesh | Test aracı (K4) | 5.2.2 | MIT | Serbest | Doğrulandı (paket meta verisi) |
| opencv-python | Görüntü işleme (doku, bulanıklık, yeniden boyutlandırma) | 5.1.0.95 | Apache 2.0 | Serbest | Doğrulandı (paket meta verisi). `mediapipe` aynı sürümde `opencv-contrib-python`'u da getirir (aynı lisans). Wheel içinde üçüncü taraf kütüphaneler paketlidir (ör. FFmpeg); ayrıntı paketin `LICENSE-3RD-PARTY.txt` dosyasında, okunmadı |
| Pillow | Görüntü okuma ve yazma (`exif_transpose`, JPEG) | 13.0.0 | MIT-CMU (HPND benzeri, MIT'e yakın) | Serbest | Doğrulandı (paket meta verisi) |
| SciPy | Sayısal işlemler (K1) | 1.18.1 | BSD-3-Clause | Serbest | Doğrulandı (paket meta verisi: "BSD License", Enthought/SciPy Developers metni). Wheel içinde OpenBLAS gibi üçüncü taraf kütüphaneler paketlidir, okunmadı |
| Uvicorn | FastAPI'yi çalıştıran sunucu | 0.55.0 | BSD-3-Clause | Serbest | Doğrulandı (paket meta verisi) |
| python-multipart | Fotoğraf yükleme (multipart ayrıştırma) | 0.0.34 | Apache 2.0 | Serbest | Doğrulandı (paket meta verisi) |
| Vite | Ön yüz derleme ve geliştirme sunucusu (yalnız geliştirme) | ^5.4.0 (`package.json`) | MIT | Serbest | Npm kaydından okundu: `license = 'MIT'` (latest 8.4.1). 5.x sürümü için ayrıca okunmadı; `node_modules` kurulu olmadığından yüklü sürüm doğrulanamadı |

Ücretli veya kapalı 3D üretim/rekonstrüksiyon API'si kullanılmaz (CLAUDE.md).

## FLAME dosyalarının kurulumu (repoda yok)

Her kişi FLAME'i [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de) adresinden kendi hesabıyla indirir ve `assets/flame/` altına açar (Open modeli, masks gerekmez, MediaPipe embedding zip'i gerekir). Sonra:

```
python geometry/convert_flame.py <flame2023_Open.pkl> assets/flame/flame.npz
python geometry/make_mp2flame.py <mediapipe_landmark_embedding.npz> assets/flame/flame.npz contract/mp2flame.npz
```

### Hızlı yol (aynı kurulum, tek komutla)

FLAME sitesinden iki zip'i indirip `Downloads` klasörüne bırakın (hesap ve lisans onayı gerekir, otomatik indirilmez), sonra:

```
.venv\Scripts\python tests\setup_flame.py      # zip'leri bulur, dönüştürür, doğrular, assets\flame ve contract'a koyar
```

## Canlı çalıştırma (sunucu + arayüz)

```
powershell -ExecutionPolicy Bypass -File tests\start_live.ps1          # başlatır, tarayıcıyı açar
powershell -ExecutionPolicy Bypass -File tests\start_live.ps1 -Stop    # durdurur
```

`flame.npz`, `contract/mp2flame.npz` ve `assets/face_landmarker.task` üçü de varsa **gerçek analiz**, biri eksikse sunucu
**sahte modda** (küre) çalışır ve hangisinin eksik olduğu yazılır. Modeller `C:\hack_data\live` altına yazılır (repo dışı).

## Atıflar

- **FLAME 2023 Open**, Max Planck Institute for Intelligent Systems, [CC BY 4.0](https://flame.is.tue.mpg.de/modellicense.html). Değişiklikler: pkl dosyası içerik değiştirilmeden `flame.npz` formatına dönüştürüldü; şablon üzerinde `xatlas` ile UV açıldı, doku eklendi ve GLB'ye çevrildi (`texture/make_flame_template.py`). Üretilen şablon GLB bu modelin türevidir, aynı atıf geçerlidir.
  T. Li, T. Bolkart, M. J. Black, H. Li, J. Romero. *Learning a model of facial shape and expression from 4D scans.* ACM Transactions on Graphics (Proc. SIGGRAPH Asia), 36(6), 194:1-194:17, 2017. https://doi.org/10.1145/3130800.3130813
- **MediaPipe** ve **MediaPipe Face Landmarker** modeli, Google, [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). `assets/face_landmarker.task` değiştirilmeden kullanılır.
- **xatlas** (UV açma), [jpcy/xatlas](https://github.com/jpcy/xatlas), MIT. Python bağlayıcı: [mworchel/xatlas-python](https://github.com/mworchel/xatlas-python), Copyright 2021 Markus Worchel, MIT. Tam lisans metni paketlerin kendi dosyalarındadır.
- Modeller; sahte, yanıltıcı veya karalayıcı içerik üretmek için kullanılmaz. Gönüllü fotoğrafları ve üretilen modeller etkinlik sonrası silinir.
