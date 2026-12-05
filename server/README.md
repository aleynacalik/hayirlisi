# K2 sunucu provası

Sunucuyu repo kökünden `.venv\Scripts\python -m uvicorn server.main:app --host 127.0.0.1 --port 8000` ile başlatın. Gerçek model için yerel FLAME ve MediaPipe dosyaları hazır olmalı. Önizleme modunda oturtma süreleri sıfırdır.

## Monster ve Excalibur süre ölçümü

PowerShell'de `$set` değerini kişinin repo dışındaki fotoğraf klasörüne ayarlayın. Sunucu hazır olduktan sonra aynı isteği iki kez gönderin. Her satırda ilk istek veya sıcak istek olduğunu belirterek model, GPU, `seconds` ve uyarı sayısını kaydedin.

```powershell
$set = 'C:\hack_data\photos\k1'
$response = curl.exe --fail --silent --show-error http://127.0.0.1:8000/api/reconstruct -F "front=@$set\front.jpg" -F "right45=@$set\right45.jpg" -F "left45=@$set\left45.jpg" | ConvertFrom-Json
$response.seconds
$response.warnings.Count
```

Excalibur G770 (GTX 1650) üzerinde üç gerçek fotoğrafla ölçülen sunucu toplamı ilk istekte 10,00 sn, ikinci istekte 7,39 sn oldu. İkinci istekte yüz oturtma 2,74 sn, burun ince ayarı 1,02 sn, doku 3,48 sn sürdü. Bu ölçüm dosya seçimi ve tarayıcıdaki çizimi kapsamıyor. Monster ölçümü ayrıca kaydedilmeli.

## Arayüz bağlantıları

- F13 için aynı isteğe isteğe bağlı `video` dosyası eklenebilir (MP4/MOV, `ftyp` kapsayıcısı). Sunucu 16 kareye kadar örnekler. Fotoğraflardan farklı bir açı ve yeterli netlik bulursa her taraftan en fazla bir kareyi oturtma ve dokuda kullanır. Video kullanılamazsa fotoğraflarla devam eder ve uyarı döndürür.
- F16 için `model_url` içindeki 12 haneli model kimliğiyle `POST /api/models/{model_id}/difference` çağrılır. JSON gövdesindeki `positions_m`, düzenlemeden sonraki GLB `POSITION` sırasıyla her köşenin yerel `[x, y, z]` metre koordinatlarını içerir. UV dikişi kopyaları bu sıraya dahildir. Yanıtın `distance_mm` dizisi aynı sıradadır. `max_mm` en büyük yer değiştirmedir. Birim model milimetresidir.

## Etkinlik sonu

Kalıcı modeller varsayılan olarak `~/hack_data/models` altındadır. Sunucuda özel `HACK_DATA_DIR` kullanıldıysa temizlikte de aynı kökü seçin. `python -m server.cleanup_models` yalnızca üretilen modelleri sayar. Etkinlik bittikten sonra sunucuyu durdurup aynı komutu `--delete` ile çalıştırın. Komut oluşturulan model kimliklerinin altındaki `model.glb` dosyalarını hedefler.
