# Fotoğraftan 3D Burun Simülasyonu

3 fotoğraf (ön, sağ 45°, sol 45°) -> dokulu 3D kafa -> 6 burun aracı -> öncesi/sonrası -> GLB + JSON.
Kod dondurma: 6 Aralık 2026, 12.30. Öncelik: çalışan akış > benzerlik > hız > ek özellik.
Ayrıntılı plan: PLAN.md

## Gizlilik (kesin kural)
- Yüz fotoğrafları ve üretilen modeller repo DIŞINDA durur (ör. C:\hack_data). Yol programa parametre olarak verilir.
- Bu dosyaları açma, okuma, ekrana basma, base64/piksel/landmark dökümü yazdırma.
- Hata ayıklarken yalnızca sayısal özet yazdır: boyut, hata değeri, süre, uyarı listesi.
- Örnek ve test verisi gerekiyorsa gerçek yüz değil, FLAME şablonu ve yapay desen kullan.

## Yasak
- Ücretli/kapalı 3D üretim veya rekonstrüksiyon API'si.
- Lisansı belirsiz model. Kullanılan her model ve kütüphane README'deki lisans tablosuna yazılır.

## Teknik
- Python 3.11, PyTorch, MediaPipe Face Landmarker (.task), FastAPI, numpy, opencv, pillow-heif, pygltflib.
- Ön yüz: Vite + Three.js, npm ile paketlenir. CDN yok, demo internetsiz çalışır.
- CPU'da da çalışmalı, CUDA varsa kullan. Derleme isteyen kütüphane yok (pytorch3d, nvdiffrast yok).
- FLAME, assets/flame/flame.npz olarak düz numpy dizilerinden okunur (pkl/chumpy kullanılmaz).

## Klasörler ve sahipleri
- geometry/ Kişi 1 | texture/, server/ Kişi 2 | web/ Kişi 3 | tests/, docs/ Kişi 4
- contract/ ortak: değiştirmeden önce ekibe sor.
- Başkasının klasörünü düzenleme.

## Sözleşme (özet, ayrıntısı PLAN.md bölüm 3)
- Topoloji: FLAME, 5023 köşe, sıra değişmez. GLB'de UV dikişi için çoğaltılan her köşe `_FLAME_IDX` özniteliği taşır.
- Uzay: metre; +X kişinin solu, +Y yukarı, +Z öne. Model baş dik ve düz karşıya bakar (kanonik poz).
- Yuva/yaw tanımı: sağ 45° (`right45`) = fotoğrafta kişinin kendi sağ yanağı kameraya dönük (`yaw +`); sol 45° (`left45`) = sol yanağı kameraya dönük (`yaw -`).
- Arayüzde uzunluk mm, açı derece. Kaydırıcı değeri = gerçek yer değiştirme.
- POST /api/reconstruct -> { model_url, anchors, seconds, warnings }
- contract/nose_regions.json: araç tanımları ve köşe ağırlıkları.

## Çalışma
- Küçük adımlar; çalıştır, ölç, sonra commit. main'e yalnızca çalışan kod.
- 2-3 dosyadan büyük işte önce plan çıkar.
