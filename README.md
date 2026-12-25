# Araç Ağlarında Saldırı Tespiti (A-CIDS + TabLLM)

## Bu Proje Ne İşe Yarıyor?

Akıllı ve otonom arabalar yolda giderken birbirleriyle ve yol kenarındaki istasyonlarla sürekli mesajlaşır (*"hızım şu, konumum bu"*). Kötü niyetli kişiler bu ağa sahte konum bilgisi yollayabilir veya sistemi kilitleyebilir.  
Bu projede Frimpong ve ark. (2025) makalesindeki **A-CIDS** sistemini kendi ortamımızda yeniden çalıştırıp üzerine **TabLLM** adlı 3. bir yapay zeka kolu ekliyoruz ve sonuçları **4 sayfalık İngilizce IEEE bildirisi** olarak kıyaslıyoruz.

> **Neden makalenin kendi GitHub kodunu (`Project-A-CIDS`) doğrudan kullanamadık?**
> - Makalede verilen `Project-A-CIDS` deposu uçtan uca çalışan bir proje değil, kopuk bir taslaktır: veri seti okuma kodu, train–test bölme kodu ve **VAE** (aşağıda açıklandı) kodu hiç yoktur.
> - Mevcut `Preprocessing Pipeline` ve `Models/FEIF` dosyaları da çalıştırıldığında boyut/anahtar hatası vermektedir. Bu yüzden aynı algoritmaları kurallara uygun şekilde temiz ve modüler olarak bu depoda kurduk.

---

## Kısaltmalar Sözlüğü (Ödevi Bilmeyen Biri İçin 1 Dakikalık Özet)

- **A-CIDS** (*Adaptive Collaborative Intrusion Detection System*): Makalenin önerdiği, araç ağlarındaki saldırıları yakalayan ana sistem.
- **RoBERTa**: Metinleri okuyup sayısal özete çeviren yapay zeka dil modeli.
- **TCN** (*Temporal Convolutional Network*): Bir aracın saniye saniye değişen hız/konum gibi sayısal verilerinden zaman içindeki davranışı yakalayan yapay zeka modeli.
- **TabLLM** (*Tabular Large Language Model*): Bu ödevde **bizim eklediğimiz yeni kol**. Excel tablosu gibi duran her satırı düz bir İngilizce cümleye çevirip büyük dil modeline verir ve sayısal özet çıkarır.
- **Embedding**: Bir metnin veya tablo satırının yapay zeka tarafından çıkarılmış sayı dizisi (vektör) özeti.
- **Serialization**: Tablo satırını (ör. `hız=90, protokol=TCP`) düz cümleye (`"hız 90, protokol TCP"`) çevirme işlemi.
- **UMAP**: Çok uzun sayı dizilerini, önemli bilgiyi kaybetmeden daha kısa boyutlara sıkıştıran yöntem.
- **VAE** (*Variational Autoencoder*): Sıkıştırılmış verideki gürültüyü temizleyip saldırıyı en iyi ayırt eden özellikleri seçen yapay zeka.
- **FEIF** (*Fine-Grained Extended Isolation Forest*): Normal trafikten "sırıtan" şüpheli kayıtları karar ağaçlarıyla ayırıp *"normal"* veya *"saldırı"* kararını veren son aşama.
- **Stratified Split** (Katmanlı Bölme): Veriyi %80 eğitim / %20 test diye bölerken saldırı oranını (ör. %30) her iki tarafta da aynı tutma.
- **Data Leakage** (Veri Sızıntısı): Modelin test sorularını veya cevap anahtarını (`label`) eğitim sırasında gizlice görmesi. **Kesinlikle yasaktır.**
- **4 Zorunlu Deney (M1–M4):**
  - **M1:** `RoBERTa + TCN` *(Makalenin orijinal hali)*
  - **M2:** `RoBERTa + TabLLM` *(TCN çıkarılırsa ne olur?)*
  - **M3:** `TCN + TabLLM` *(RoBERTa çıkarılırsa ne olur?)*
  - **M4:** `RoBERTa + TCN + TabLLM` *(Üçü birleşince en iyi sonucu veriyor mu?)*

---

## 3 Kişilik Eşit Görev Dağılımı (%33 / %33 / %33)

Her üyenin sorumluluğu **kod + deney + 4 sayfalık bildiride ~1.3 sayfa** olarak eşit bölünmüştür. Kimse diğerinin kodunu beklemek zorunda değildir; ortak kurallar [INTERFACE.md](INTERFACE.md) dosyasında yazılıdır.

### Kişi 1 — Veri, Sabit Bölünme, `RoBERTa` + `TCN` ve **M1**
- **Dokunacağı dosyalar:** `src/data/`, `src/branches/roberta_branch.py`, `src/branches/tcn_branch.py`, `src/scripts/prepare_splits.py`, `src/scripts/extract_m1.py`
- **Ne üretecek?**
  1. `VeReMi_Extension` ve `ToN-IoT` verilerini temizleyip sıralayacak, **%80/%20** sabit bölünme dosyalarını (`splits/*.npz`) çıkaracak.
  2. `RoBERTa` ve `TCN` kollarından sayısal özetleri (`embeddings/*.npy`) üretecek.
- **Çalıştıracağı deney:** **M1** (`RoBERTa + TCN` — makalenin yeniden üretimi).
- **Bildiride yazacağı kısım:** `Experimental Setup` (veri setleri, bölme protokolü, donanım/yazılım, referans kod eksikleri).

### Kişi 2 — Çekirdek Model (`UMAP + VAE + FEIF`), Metrikler ve **M4**
- **Dokunacağı dosyalar:** `src/models/umap_reducer.py`, `src/models/vae_selector.py`, `src/models/feif.py`, `src/models/fusion.py`, `src/eval/metrics.py`
- **Ne üretecek?**
  1. Sadece eğitim verisiyle öğrenen **UMAP**, **VAE** (gizli boyut 32, 50 epoch) ve **FEIF** (100 ağaç, derinlik 10) sınıflandırıcısını yazacak.
  2. Zorunlu metrikleri (`Precision, Recall, F1, Macro-F1, FPR, Inference Time`) ve karışıklık matrisini hesaplayan değerlendirme kodunu yazacak.
  3. Üç kolu birleştiren **M4** füzyonunu kuracak.
- **Çalıştıracağı deney:** **M4** (`RoBERTa + TCN + TabLLM`).
- **Bildiride yazacağı kısım:** `Proposed Method` (UMAP–VAE–FEIF ve füzyon mimarisi) + sonuç tabloları.

### Kişi 3 — `TabLLM` Kolu, **M2 / M3** Deneyleri ve Bildiri Derleme
- **Dokunacağı dosyalar:** `src/branches/tabllm_branch.py` + `paper/`
- **Ne üretecek?**
  1. İki veri seti için hedef etiketi (`label`) gizleyen tablo->cümle şablonunu (*serialization*) yazacak.
  2. Önceden eğitilmiş dil modelinden ara katman *embedding*'lerini çıkarıp `embeddings/{dataset}_tabllm.npy` olarak kaydedecek.
- **Çalıştıracağı deneyler:** **M2** (`RoBERTa + TabLLM`) ve **M3** (`TCN + TabLLM`).
- **Bildiride yazacağı kısım:** `Introduction`, `Related Work`, `Conclusion` + herkesin yazdığını 4 sayfalık İngilizce IEEE şablonuna yerleştirip son kontrolü yapma.

---

## Kurulum (Kendi Bilgisayarın veya Google Colab)

### Ortak Veri, Sabit Split ve Hazır Embedding'ler (Google Drive)
Ham veri setleri (`data/raw/`), 5 seed'lik sabit bölünmeler (`splits/`) ve hazır çıktı dosyaları (`embeddings/`) aşağıdadır:
- **Parça 1 — Veri, `splits/` ve `RoBERTa` + `TCN` (`embeddings/`):** https://drive.google.com/drive/folders/1AcMYov3KuWmLOgSHGgkoTBOv_B0Ile6z
- **Parça 3 — `TabLLM` (`ton_iot_tabllm.npy`, `veremi_extension_tabllm.npy`):** https://drive.google.com/drive/folders/1MevpdtKrfhZDB3F0VZwCrI7jC4Ky1gd5
- **Colab İpucu:** Dosyaları tek tek indirmek yerine klasörlere sağ tıklayıp **"Kısayol ekle (Add shortcut to Drive)"** deyin, ardından Colab'da `drive.mount('/content/drive')` ile doğrudan okuyun.

### 1) Kendi Bilgisayarın (`uv` + Python 3.12)
```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2) Google Colab
```bash
!git clone https://github.com/iibrahimddogan/acids-tabllm.git
%cd acids-tabllm
!pip install -r requirements.txt
```

---

## Hızlı Test (Ham Veriyi İndirmeden Çalıştırma)

```bash
# 1) Sentetik test verisiyle 5 sabit split dosyası üret:
python -m src.scripts.prepare_splits --dataset veremi_extension --synthetic

# 2) RoBERTa ve TCN özelliklerini çıkar (sadece TCN için --skip-roberta ekleyebilirsin):
python -m src.scripts.extract_m1 --dataset veremi_extension --seed 42 --synthetic
```

---

## Gerçek Deneyleri Çalıştırma (M1–M4, 5 seed)

1. Yukarıdaki iki Drive klasöründeki `splits/*.npz` dosyalarını `splits/` altına, bütün `.npy` dosyalarını `embeddings/` altına koyun. Ham veri gerekmez.
2. Deneyleri çalıştırın:

```bash
# Tek deney (sonuç: results/ton_iot_M4_seed42.json)
python -m src.scripts.run_experiment --dataset ton_iot --exp M4 --seed 42

# İki veri setinde M1-M4, seed 42-46 (toplam 40 deney; bitmiş olanları atlar)
python -m src.scripts.run_part3 --exps M1 M2 M3 M4 --skip-existing

# Yalnızca ortalama ve standart sapmalar
python -m src.scripts.run_part3 --exps M1 M2 M3 M4 --summary-only
```

- **Süre:** 4 çekirdekli bir CPU'da deney başına ToN-IoT yaklaşık 4–9 dakika, VeReMi_Extension yaklaşık 75–100 dakika. GPU gerekmez.
- **Disk:** VeReMi_Extension'ın RoBERTa ve TabLLM dosyaları 8,3'er GB.
- Makaledeki standart sapmalar örneklem standart sapmasıdır (n−1); `--summary-only` n'e böler, bu yüzden biraz daha küçük değerler gösterir.
- Testler: `python -m pytest -q`
