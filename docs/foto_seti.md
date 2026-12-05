# Test fotoğraf seti (K4)

Gerçek oturtmayı (F3) ve dokuyu (F4) denemek için ekip içi gönüllülerin fotoğrafları.
**Fotoğraflar repoya girmez.** Klasör yolu programlara parametre olarak verilir (CLAUDE.md gizlilik kuralı).

## Klasör ve dosya adları (K1, K2, K3 için sözleşme)

```
C:\hack_data\photos\<kisi>\front.jpg      ön
C:\hack_data\photos\<kisi>\right45.jpg    sağ 45°
C:\hack_data\photos\<kisi>\left45.jpg     sol 45°
C:\hack_data\photos\<kisi>\right90.jpg    sağ profil   (isteğe bağlı, silüet için)
C:\hack_data\photos\<kisi>\left90.jpg     sol profil   (isteğe bağlı)
```
- `<kisi>`: küçük harf, Türkçe karakter ve boşluk yok (ör. `k1`, `ali`). Gerçek ad yerine kısa kod önerilir.
- Uzantı: `.jpg`, `.jpeg`, `.jfif` (JPEG'in Windows adı), `.png` veya `.heic`. HEIC özellikle istenir (iPhone, `pillow-heif` yolunu sınar).
- Yuva adları API'deki `slot` değerleriyle aynıdır: `front, right45, left45, right90, left90`.
- Ters yuva, bulanık, gözlüklü vb. **kötü girdi** dosyaları ayrı klasörde: `C:\hack_data\bad\` (bkz. `tests/bad_inputs.md`).

## "Sağ" ve "sol" ne demek? (karar bekliyor)
Sözleşmede yazılı değil. K1'in yaw işareti ve K3'ün görünümleri aynı tanıma bağlanmalı.
**Öneri: "sağ 45°" = fotoğrafta kişinin kendi sağ yanağı kameraya dönük.** Ekip onaylayınca CLAUDE.md'ye tek cümle olarak eklenmeli.

## Çekim kuralları
- Nötr ifade (gülümseme yok, ağız kapalı), gözlüksüz, saç alnı ve kulakları kapatmasın.
- Aydınlık, yüze doğrudan ve eşit ışık (pencere karşıdan); düz, sade arka plan.
- Yüz kadrajın en az üçte biri; telefon göz hizasında, ~50-60 cm.
- 45° için kafayı çevirin, telefonu değil. Çekim sırası: ön, sağ 45°, sol 45°, (sağ 90°, sol 90°).
- Telefon dikey de olabilir; EXIF döndürmesi uygulama tarafında düzeltilir. Ayrıca bir döndürülmüş örnek `bad/` klasörüne konabilir.

## Gönüllü onayı
Fotoğrafı kullanılan her kişi, fotoğrafların yalnız bu hackathonda test için kullanılacağını ve etkinlik sonunda
**silineceğini** bilir ve kabul eder. Kayıt: kişi kodu + kabul eden kişinin adı + tarih, yalnız K4'te (repoda değil).

## Etkinlik sonrası
`C:\hack_data` altındaki fotoğraflar ve üretilen modeller **tüm makinelerden** silinir (PLAN bölüm 6 "Etkinlik sonrası").

## Kontrol
Dosyalar açılmadan, yalnız ad ve boyuta bakarak:
```
.venv\Scripts\python tests\check_photo_set.py C:\hack_data\photos
```
Tek kişi için uçtan uca deneme (sunucu sahte değilse):
```
.venv\Scripts\python tests\e2e.py --spawn --photos C:\hack_data\photos\<kisi>
```
