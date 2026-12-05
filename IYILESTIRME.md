# Gerçekçilik iyileştirmeleri

Kural: önce F1-F12 (M2). Bu maddeler ondan sonra.
İstisna: K3-1 ucuzdur, hemen yapılabilir.
Her madde ayrı commit. Her maddeden sonra toplam süreyi ölç (hedef < 60 sn).
Fotoğrafları ve üretilen modelleri açma; görsel kontrolü ekip yapar.

## K2: Doku
### K2-1 Yüksek çözünürlüklü doku
- MediaPipe için küçültülmüş görüntü, dokuyu orijinal tam çözünürlüklü fotoğraftan örnekle.
- Doku 4096; süre 60 saniyeyi aşarsa 2048.
- Yüzün ortası (alın, burun, dudak, çene) yalnız ön fotoğraftan; çaprazlar yalnız yanak, kulak, yan.
- Lab renk denkleştirme, yumuşak harmanlama, dikişte çok bantlı (Laplacian piramit) birleştirme.
- Bitti: döndürünce dikiş ve çift kaş yok; aşama süreleri yazdırılıyor.

### K2-2 Tüm kafa dokusu
- Profil (±90°) fotoğrafı varsa kulak ve yan kafa ondan.
- Görülmeyen kafa üstü ve arkası: alın çizgisinin üstünden örneklenen saç rengi/dokusu, yumuşak geçiş.
- Boyun altı düz kesilmesin, yumuşak sönümle bitsin.
- Saç geometrisi YOK.
- Bitti: model her yönden döndürüldüğünde boş/gri alan yok.

## K3: Görüntüleme
### K3-1 Gerçekçi görünüm (hemen)
- Doku colorSpace = SRGBColorSpace; ACESFilmic ton eşleme, sRGB çıktı.
- RoomEnvironment ile ortam ışığı (three paketinden, CDN yok).
- Zayıf tek yönlü ışık (dokuda gölge zaten var), roughness ~0.6, metalness 0.
- Koyu gri gradyan arka plan, hafif yumuşak gölge.
- Öncesi ve sonrası aynı ışıkla çizilir.
- Bitti: yüz plastik ya da aşırı parlak görünmüyor.

## K1: Geometri
### K1-1 Yoğun mesh
- Oturtmadan sonra Loop alt bölme, 1-2 kez (yaklaşık 20-80 bin köşe).
- Yeni köşelerin _FLAME_IDX karşılığı ve araç ağırlıkları alt bölme eşlemesinden türetilir.
- Süre bütçesi en fazla 3 sn.
- Bitti: deforme edilen burun köşeli görünmüyor; tests/check_mm.py geçiyor.

### K1-2 Burun benzerliği
- Burun noktalarının ağırlığını artır.
- Profil fotoğrafı varsa arka plan maskesinden silüet; burun sırtı, uç ve dudak arası açıya silüet kaybı.
- Ön fotoğraf kamerasıyla üst üste çizim üret (kontrolü ekip gözle yapar).
- Bitti: 3 ekip üyesinde profilde burun hattı oturuyor.
