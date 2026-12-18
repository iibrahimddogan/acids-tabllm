# Veri Kümeleri Rehberi (`data/`)

Ham veri dosyaları büyük olduğu için Git'e eklenmez (`.gitignore` ile dışlanmıştır). İki veri kümesini aşağıdaki klasörlere yerleştirmeniz beklenir:

## 1. VeReMi_Extension (`attack_id 0709`)
- **Kaynak:** https://github.com/josephkamel/VeReMi-Dataset
- **Beklenen klasör:** `data/raw/veremi_extension/`
- **Özellikler:** Makalede 7–9. saat simülasyonuna karşılık gelen `attack_id 0709` alt kümesi (17 özellik; zaman damgası, gönderici kimliği, konum koordinatları, hız vb.; ~3.14M mesaj, ~70:30 normal/saldırı oranı).

## 2. ToN-IoT
- **Kaynak:** UNSW / CSCRC ToN-IoT veri kümesi (makalede verilen bağlantı: `https://cloudstor.aarnet.edu.au/plus/s/ds5zW91vdgjEj9i`)
- **Beklenen klasör:** `data/raw/ton_iot/`
- **Özellikler:** 44 özellik (sensör okumaları, servis logları, ağ telemetrisi; ~2.69M örnek, ~76:24 normal/saldırı oranı).

> Ham veriler henüz indirilmeden kodu test etmek için tüm scriptler `--synthetic` bayrağıyla sentetik veri üretebilecek şekilde tasarlanacaktır.
