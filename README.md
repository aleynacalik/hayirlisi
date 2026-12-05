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
| MediaPipe kanonik yüz modeli | `mp2flame` eşlemesi | | Belirsiz | ? | Belge sayfalarında lisans yok. Dosya MediaPipe deposunda duruyor (depo lisansı Apache 2.0) ama dosyaya özel bir lisans notu var mı kontrol edilmedi |
| ⚠ FLAME 2023 **Open** | 3D kafa modeli (şekil/ifade uzayı) | 2023 Open | CC BY 4.0 | İzinli | Doğrulandı ([modellicense](https://flame.is.tue.mpg.de/modellicense.html)). Atıf, lisans bağlantısı ve değişiklik belirtme zorunlu. Pornografik, sahte, karalayıcı veya yanıltıcı içerikte kullanılamaz. Kayıt/giriş gerekir. **Repoya konmaz** (`assets/flame/`). FLAME 2017/2019/2020 ve standart 2023 yalnız ticari olmayan araştırma içindir, **kullanılmaz** |
| ⚠ FLAME texture space (UV/doku dosyaları) | UV açma | | **CC BY-NC-SA 4.0** | **Yasak** | Doğrulandı ([texturelicense](https://flame.is.tue.mpg.de/texturelicense.html)). Ticari kullanım yok, türevler aynı lisansla. **Bu yüzden UV için `xatlas` kullanılması önerilir.** Open paketinin UV dosyası içerip içermediği ve lisansı ayrıca doğrulanmalı |
| Three.js | 3D görüntüleme (web) | | MIT | Serbest | Bilinen |
| FastAPI | Sunucu | | MIT | Serbest | Bilinen |
| PyTorch | FLAME oturtma (optimizasyon) | 2.15.0 (CPU) | BSD-3-Clause ve ek bileşen lisansları (Apache-2.0, MIT, vb.) | Serbest | Doğrulandı (paket meta verisi) |
| xatlas (Python bağlayıcı) | UV açma | | MIT | Serbest | Doğrulandı (xatlas ve mworchel/xatlas-python MIT) |
| ⚠ pillow-heif | HEIC okuma | 1.9.0 | Kaynak: BSD-3-Clause. **Binary wheel: GPLv2** | Dikkat | Doğrulandı ([LICENSES_bundled](https://github.com/bigcat88/pillow_heif/blob/master/LICENSES_bundled.txt)). Wheel içinde libheif (LGPLv3), libde265 (LGPLv3), x265 (GPLv2). Depomuz kütüphaneyi yeniden dağıtmıyor, `pip install` ile kurulur; ama jüriye hazır paket verilirse GPL yükümlülüğü doğar. README'de belirtilecek |
| pygltflib | GLB yazma | 1.16.5 | MIT | Serbest | Doğrulandı (paket meta verisi) |
| numpy | Dizi işlemleri | 2.4.6 | BSD-3-Clause ve ek bileşen lisansları | Serbest | Doğrulandı (paket meta verisi) |
| trimesh | Test aracı (K4) | 5.2.2 | MIT | Serbest | Doğrulandı (paket meta verisi) |

Tabloya eklenecekler: opencv-python, Pillow, Vite.

Ücretli veya kapalı 3D üretim/rekonstrüksiyon API'si kullanılmaz (CLAUDE.md).
