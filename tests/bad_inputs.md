# Kötü girdi testleri (K4)

Amaç: hiçbir kötü fotoğraf sistemi çökertmez; kullanıcı sade dilde, ne yapacağını söyleyen bir uyarı görür
(PLAN 1.1, F2). Zaman: 03.00-07.00. Bitti ölçütü: "Hiçbiri çökertmiyor".

## Kurallar
- Test fotoğrafları ekibin kendi fotoğraflarından üretilir ve **repo dışında** durur: `C:\hack_data\bad\`.
  Repoya fotoğraf girmez (`.gitignore` jpg/heic'i zaten dışlar).
- Fotoğraflar Claude'a verilmez, açtırılmaz. Sonuç tablosuna yalnız uyarı metni, yaw, süre ve çökme/çökmeme yazılır.
- Her durum önce `POST /api/check` (tek fotoğraf), sonra kötü fotoğraf bir yuvadayken `POST /api/reconstruct` ile denenir.
- **Her durumda beklenen:** HTTP 200 veya kontrollü 4xx, yanıt JSON, `warnings` dolu, sunucu ayakta, arayüz donmuyor.
  500, traceback veya sonsuz bekleme = KALDI.

## Durumlar

| # | Durum | Nasıl hazırlanır | Yuva | Beklenen `/api/check` | Beklenen uyarı (kullanıcıya) | Reconstruct davranışı |
|---|---|---|---|---|---|---|
| 1 | Bulanık | Ön fotoğrafa 15-25 px Gauss bulanıklığı, ya da hareket ederken çekim | front | `ok: false` (Laplacian varyansı eşiğin altında) | "Fotoğraf bulanık. Telefonu sabit tutup yeniden çekin." * | Uyarıyla devam eder ya da yeniden çekim ister; çökmez |
| 2 | Gözlüklü | Aynı kişi, aynı pozlar, gözlük takılı | 3 yuva | `ok: true`, nokta bulunur | "Gözlük burun ve göz çevresini kapatabilir. Mümkünse çıkarın." * | Model çıkar; burun/göz hizası gözle kontrol edilir |
| 3 | Ters yuva | Sol 45° fotoğraf sağ 45° yuvasına (ve tersi) | right45 ↔ left45 | `slot_detected` gerçek yön, `yaw` işareti doğru | "Bu fotoğraf sol çapraz gibi görünüyor" (PLAN 1.1) | **Otomatik düzeltilir**, model doğru çıkar, uyarı listede görünür |
| 4 | HEIC | iPhone'dan doğrudan `.heic` (dönüştürmeden) | 3 yuva | `ok: true`, JPEG ile aynı yaw (±2°) | Uyarı yok | `pillow-heif` ile okunur, JPEG ile aynı sonuç |
| 5 | Döndürülmüş (EXIF) | iPhone'da dikey çekim; EXIF `Orientation` = 6 veya 8 olan dosya | front | `ok: true`, yaw dik fotoğrafla aynı (±2°) | Uyarı yok (`exif_transpose` düzeltir) | Normal model; yüz yan yatmış dokulanmaz |
| 6 | Gülümseyen | Dişler görünür gülümseme; ayrıca ağzı açık bir kare | front | `ok: false` (blendshape: smile / jawOpen eşiğin üstünde) | "Nötr ifadeyle çekin" (PLAN 1.1) | Uyarıyla devam eder; çökmez |
| 7 | Karanlık | Loş odada çekim ya da pozlama −2 EV | front | `ok: false` (ortalama parlaklık eşiğin altında) | "Fotoğraf çok karanlık. Daha aydınlık bir yerde çekin." * | Uyarıyla devam eder; çökmez |

\* Bu uyarının metni PLAN'da tanımlı değil, öneridir. **K1 ile netleştir**, sonra bu tabloyu güncelle.

### Zaman kalırsa (ek)
| # | Durum | Beklenen |
|---|---|---|
| 8 | Yüz yok (duvar, boş kare) | "Yüz bulunamadı" (PLAN 1.1), `ok: false` |
| 9 | Aşırı parlak / arkadan ışık | Parlaklık uyarısı, çökmez |
| 10 | Yüz kadrajda çok küçük (2 m uzaktan) | Kadraj payı uyarısı ("Yaklaşarak çekin") |
| 11 | Ön yuvaya 45° fotoğraf (|yaw| ≥ 12°) | Yaw uyarısı, `slot_detected` doğru |
| 12 | Çapraz fotoğrafta MediaPipe yüzü kaçırır | Ön fotoğrafla devam + uyarı (PLAN risk 4) |
| 13 | Eksik yuva (yalnız ön) | Kontrollü 4xx veya uyarıyla devam; çökmez |
| 14 | Fotoğraf olmayan dosya (`.txt` → `.jpg`), 0 bayt | Kontrollü 4xx, "Dosya okunamadı" |

## Sonuç kaydı

| # | Tarih/saat | Commit | `/api/check` yanıtı (ok, slot, yaw) | Uyarılar | Reconstruct | Süre (sn) | Sonuç | Kime atandı |
|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | |
| 2 | | | | | | | | |
| 3 | | | | | | | | |
| 4 | | | | | | | | |
| 5 | | | | | | | | |
| 6 | | | | | | | | |
| 7 | | | | | | | | |
