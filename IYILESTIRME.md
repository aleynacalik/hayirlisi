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
- `server/reconstruction.py` içindeki `texture_mask` dar ten rengi (`L±18, a/b±5`) ve yüze bitişiklik kısıtından çıkarılır: kafa izdüşümü (`outline`) içinde arka plan dışındaki tüm pikseller (yüz, saç, kulak, boyun) kabul edilir (arka plan kenar renk tahmini veya MediaPipe Selfie Segmenter).
- Yan görünümlerde (`view != "front"`) `texture/project.py` içindeki `facing ** 4` yerine `facing ** 2` kullanılarak 45°–75° açılarda kulak ve yan kafa dokusu korunur.
- Yan (65°–75°) fotoğrafı varsa kulak ve yan kafa ondan (not: MediaPipe 75°–80° üstü tam 90° profilleri algılamaz; arayüzde `right90`/`left90` isteğe bağlı 65°–75° olarak açık).
- Görülmeyen kafa üstü ve arkası: `blend_textures` sonrası `texture/fill_head.py` bağlanır (hazır; alın çizgisinin üstünden örneklenen saç rengi/dokusu, yumuşak geçiş, boyun altında yumuşak sönümleme).
- Saç geometrisi YOK.
- Bitti: model her yönden döndürüldüğünde boş/gri alan yok; kulak ve saç kesilmiyor.

## K3: Görüntüleme
### K3-1 Gerçekçi görünüm (tamamlandı)
- Doku colorSpace = SRGBColorSpace; ACESFilmic ton eşleme, sRGB çıktı.
- RoomEnvironment ile ortam ışığı (three paketinden, CDN yok).
- Zayıf tek yönlü ışık (dokuda gölge zaten var), roughness ~0.6, metalness 0.
- Koyu gri gradyan arka plan, hafif yumuşak gölge.
- Öncesi ve sonrası aynı ışıkla çizilir.
- Bitti: yüz plastik ya da aşırı parlak görünmüyor.

## K1: Geometri
### K1-1 Yoğun mesh (modül hazır: `geometry/subdivide.py`)
- Oturtmadan sonra Loop alt bölme, 1-2 kez (yaklaşık 20-80 bin köşe).
- Yeni köşelerin _FLAME_IDX karşılığı ve araç ağırlıkları alt bölme eşlemesinden türetilir (`loop_subdivide` + `subdivide_weights`).
- Süre bütçesi en fazla 3 sn.
- Bitti: deforme edilen burun köşeli görünmüyor; tests/check_mm.py geçiyor.

### K1-2 Burun ve tüm kafa profili benzerliği
- Burun noktalarının ağırlığını artır.
- Ön ve yan (65°–75°) fotoğraflarda arka plan maskesinden (`distance_transform_edt`) silüet kaybı: yalnız burun sırtı/ucu/dudak arası değil, tüm kafa dış konturu (alın, tepe, çene, kulak/ense hattı) da silüete çekilerek kafa derinliği ve kulak hizası kişiye oturtulur.
- `geometry/landmarks.py` içinde yüz bulunamazsa yan açılar için düşük eşikli (`min_face_detection_confidence=0.2`) ikinci deneme eklenir.
- Ön fotoğraf kamerasıyla üst üste çizim üret (kontrolü ekip gözle yapar).
- Bitti: 3 ekip üyesinde profilde burun hattı ve kafa/kulak konturu oturuyor.

### K1-3 Perspektif (pinhole) kamera (K1 + K2 ortak — kulak hizası için)
- Zayıf perspektif (ortografik) yerine sabit odak uzaklıklı (`f = 1.2 * max(w, h)`) gerçek perspektif kamera ve görünüm başına mesafe `tz` (başlangıç `f / s_init`):
  `d = tz - c[2]`, `u = f * (c[0] / d) + tx`, `v = -f * (c[1] / d) + ty`.
- `FitResult.cams` sözlüğüne isteğe bağlı `f` ve `tz` eklenir; `geometry/fit.py`, `geometry/nose.py` ve `texture/project.py` (`_visible_samples`) aynı formülü kullanır (`f`/`tz` yoksa eski zayıf perspektife geri düşer).
- Bitti: yakın çekimde burun-kulak derinlik ölçek farkı düzelir, fotoğraftaki kulak FLAME'in kulak geometrisine tam oturur.
