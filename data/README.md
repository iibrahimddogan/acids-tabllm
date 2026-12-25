# Veri Setleri Rehberi (`data/`)

## En Hızlı Yol: Hazır Ortak Google Drive Klasörleri (Önerilen)
Ekip üyelerinin birebir aynı dosyalarla çalışması için ham CSV'ler, sabit `splits/` ve tüm kolların hazır `embeddings/` dosyaları Drive'da paylaşılmıştır:
- **Parça 1 (`data/`, `splits/`, `RoBERTa` + `TCN` `embeddings/`):** https://drive.google.com/drive/folders/1AcMYov3KuWmLOgSHGgkoTBOv_B0Ile6z
- **Parça 3 (`ton_iot_tabllm.npy`, `veremi_extension_tabllm.npy`):** https://drive.google.com/drive/folders/1MevpdtKrfhZDB3F0VZwCrI7jC4Ky1gd5
- İndirdiğiniz klasörleri (`data/`, `splits/`, `embeddings/`) doğrudan repo köküne koyun (veya Colab'da kendi Drive'ınıza kısayol ekleyip bağlayın).

---

## Orijinal İndirme Kaynakları (Gerekirse)
Ham veri dosyaları büyük olduğu için GitHub'a yüklenmez (`.gitignore` otomatik engeller), ancak klasör yapısı `.gitkeep` dosyalarıyla hazır bırakılmıştır. İki veri setini indirip tam olarak aşağıdaki konumlara koymanız gerekir:

## 1. VeReMi_Extension
- **İndirme adresi (Mendeley Data — üye gerekmez, DOI'li resmi kaynak):** https://doi.org/10.17632/k62n4z9gdz.1 (`mixalldata_clean.tar.xz` — 314 MB)
- **Açılacak dosya yolu:** `data/raw/veremi_extension/mixalldata_clean.csv` (~1.21 GB, 3.19 milyon satır, hedef etiket sütunu: `class`)

## 2. ToN-IoT
- **İndirme adresi (Kaggle — 44 özellikli hazır Network CSV):** https://www.kaggle.com/datasets/arnobbhowmik/ton-iot-network-dataset
- **Resmi üniversite portalı (UNSW):** https://research.unsw.edu.au/projects/toniot-datasets
- **Koyulacak dosya yolu:** `data/raw/ton_iot/train_test_network.csv` (~29.9 MB, 211.043 satır, 44 sütun, hedef etiket sütunu: `label`)

## Ham Veri İndirmeden Hemen Test Etmek İçin
Tüm scriptler `--synthetic` bayrağını destekler. Bu bayrakla gerçek veri şemasına birebir benzeyen 1.000 satırlık küçük bir test verisi anında üretilir; böylece tüm ekip arkadaşları kodlarını beklemeden deneyebilir.
