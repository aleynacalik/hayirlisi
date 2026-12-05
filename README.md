# Fotoğraftan 3D Burun Simülasyonu

Marmara Bölgesi Yapay Zekâ Hackathonu (5-6 Aralık 2026).
Kurulum, donanım ve mimari teslimden önce eklenecek.

## Modeller ve lisanslar (taslak)

> **Taslak.** Lisanslar ekibin bilgisiyle yazıldı; teslimden önce her satır kaynağından doğrulanacak
> ve "Sürüm" sütunu kullanılan sürümle doldurulacak. ⚠ = ticari kullanımda kısıt veya ek yükümlülük var.

| Bileşen | Ne için | Sürüm | Lisans | Ticari kullanım | Not |
|---|---|---|---|---|---|
| MediaPipe (kütüphane) | Yüz noktaları, baş pozu, ifade | | Apache 2.0 | Serbest | |
| MediaPipe Face Landmarker (`face_landmarker.task`) | Model dosyası | | Apache 2.0 (model kartından doğrulanacak) | Serbest | Model kartı ayrıca kontrol edilecek |
| MediaPipe kanonik yüz modeli | `mp2flame` eşlemesi | | Apache 2.0 | Serbest | |
| ⚠ FLAME 2023 Open | 3D kafa modeli (şekil/ifade uzayı) | 2023 Open | CC BY 4.0 | İzinli, atıf zorunlu | Kayıtla indirilir, **repoya konmaz** (`assets/flame/`). FLAME 2020 ve öncesi ticari değildir, kullanılmaz. UV/doku dosyaları ayrı lisanslı olabilir, kontrol edilecek |
| Three.js | 3D görüntüleme (web) | | MIT | Serbest | |
| FastAPI | Sunucu | | MIT | Serbest | |
| PyTorch | FLAME oturtma (optimizasyon) | 2.15.0 (CPU) | BSD-3-Clause | Serbest | |
| xatlas | UV açma (FLAME UV kullanılamazsa) | | MIT | Serbest | |
| ⚠ pillow-heif | HEIC okuma | | BSD-3-Clause (bağlayıcı) | Dikkat | Hazır paketler libheif ve libde265 (LGPL-3.0) içerir; x265 (GPL-2.0) içerip içermediği kontrol edilecek |
| pygltflib | GLB yazma | 1.16.5 | MIT | Serbest | |

Tabloya eklenecekler: numpy, opencv-python, Pillow, trimesh, Vite.

Ücretli veya kapalı 3D üretim/rekonstrüksiyon API'si kullanılmaz (CLAUDE.md).
