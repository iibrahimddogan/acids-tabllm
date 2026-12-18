# A-CIDS + TabLLM: Araç Ağlarında Çoklu Özellik Füzyonu ile Anomali Tespiti

Bu depo, Frimpong ve ark. (2025) tarafından önerilen **A-CIDS** (*Adaptive Collaborative Intrusion Detection System* — Uyarlanabilir İşbirlikçi Saldırı Tespit Sistemi) mimarisini yeniden üretmek ve özellik çıkarım aşamasına **TabLLM** (*Tabular Large Language Model*) kolunu ekleyerek **M1–M4** deneylerini adil biçimde karşılaştırmak için hazırlanmıştır.

## Referans Repo (`Project-A-CIDS`) Neden Doğrudan Kullanılamadı?

Makalede verilen `Project-A-CIDS` deposu incelendiğinde uçtan uca çalıştırılabilir bir kod tabanı olmadığı görülmüştür:
- **Eksik parçalar:** `VeReMi_Extension` ve `ToN-IoT` veri yükleyicileri, train–test bölme kodu ve **VAE** (Varyasyonel Otokodlayıcı — Alg. 2) uygulaması hiç bulunmamaktadır.
- **Çalışma hataları:** `Preprocessing Pipeline` dosyasında boyut/tensör uyumsuzlukları, `Models/FEIF` dosyasında yaprak olmayan düğüm hatası (`KeyError`) ve sentetik veri üzerinde kopuk taslaklar yer almaktadır.

Bu nedenle `Project-A-CIDS` yalnızca referans olarak alınmış; makaledeki **Algoritma 1–3** kurallarına sadık, veri sızıntısı (*data leakage*) önlenmiş modüler bir yapı sıfırdan kurulmuştur.

## 3 Kişilik Eşit İş Bölümü (%33 / %33 / %33)

| Bileşen | Parça 1 (Üye 1) | Parça 2 (Üye 2) | Parça 3 (Üye 3) |
|---|---|---|---|
| **Kod Sorumluluğu** | Veri yükleme (`VeReMi_Extension`, `ToN-IoT`), sabit `%80/%20` stratified split (5 seed), **RoBERTa** & **TCN** çıkarıcıları | Veri sızıntısız **UMAP**, **VAE** (Alg. 2), **FEIF** (Alg. 3), **M4** üçlü füzyon ve metrik değerlendirme modülü | **TabLLM** kolu: tablo verisini metinselleştirme (*serialization*) ve önceden eğitilmiş LLM'den ara katman *embedding* çıkarımı |
| **Çalıştıracağı Deney** | **M1** (`RoBERTa + TCN`) | **M4** (`RoBERTa + TCN + TabLLM`) | **M2** (`RoBERTa + TabLLM`) ve **M3** (`TCN + TabLLM`) |
| **IEEE Bildiri Payı** | `Experimental Setup` (veri kümeleri, train–test protokolü, referans kod eksikleri) | `Proposed Method` (UMAP–VAE–FEIF & füzyon) + karşılaştırma tabloları | `Introduction`, `Related Work`, `Conclusion` + 4 sayfalık IEEE şablon derlemesi |

## Kurulum (Lokal GPU / `uv` + Python 3.12 veya Google Colab)

### Lokal (`uv` ile önerilen)
```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Google Colab
```bash
!git clone <REPO_URL>
%cd acids-tabllm
!pip install -r requirements.txt
```

## Üye Bazlı Komutlar (Taslak Akış)

1. **Parça 1 (Veri + Split + M1 Özellikleri):**
   ```bash
   python -m src.scripts.prepare_splits --dataset veremi_extension
   python -m src.scripts.extract_m1 --dataset veremi_extension --seed 42
   ```
2. **Parça 3 (TabLLM Embedding + M2/M3):**
   ```bash
   python -m src.scripts.run_experiment --dataset veremi_extension --exp M2 --seed 42
   python -m src.scripts.run_experiment --dataset veremi_extension --exp M3 --seed 42
   ```
3. **Parça 2 (Çekirdek UMAP–VAE–FEIF + M4 Füzyon):**
   ```bash
   python -m src.scripts.run_experiment --dataset veremi_extension --exp M4 --seed 42
   ```

> Tüm ortak dosya biçimleri ve veri sızıntısını önleme kuralları için [INTERFACE.md](INTERFACE.md) dosyasına bakın.
