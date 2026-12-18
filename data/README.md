# Veri Setleri Rehberi (`data/`)

Veri dosyaları birkaç GB boyutunda olduğu için GitHub'a yüklenmez (`.gitignore` otomatik engeller). İki veri setini indirip aşağıdaki klasörlere koymanız gerekir:

## 1. VeReMi_Extension (`attack_id 0709`)
- **Ne içeriyor?** Araç ağlarındaki sahte konum, sahte kimlik ve mesaj engelleme saldırıları (17 özellik, ~3.14 milyon mesaj, ~%30 saldırı).
- **İndirme adresi:** https://github.com/josephkamel/VeReMi-Dataset
- **Koyulacağı klasör:** `data/raw/veremi_extension/`

## 2. ToN-IoT
- **Ne içeriyor?** IoT ve ağ cihazlarından toplanan DDoS, ortadaki adam saldırısı vb. telemetri kayıtları (44 özellik, ~2.69 milyon örnek, ~%24 saldırı).
- **İndirme adresi:** `https://cloudstor.aarnet.edu.au/plus/s/ds5zW91vdgjEj9i`
- **Koyulacağı klasör:** `data/raw/ton_iot/`

## Ham Veri İndirmeden Hemen Test Etmek İçin
Tüm scriptler `--synthetic` bayrağını destekler. Bu bayrakla gerçek veri şemasına birebir benzeyen 1.000 satırlık küçük bir test verisi anında üretilir; böylece tüm ekip arkadaşları kodlarını beklemeden deneyebilir.
