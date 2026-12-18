# Geliştirici Arayüz Sözleşmesi (`INTERFACE.md`)

Bu belge, 3 ekip üyesinin birbirinin kodunu bozmadan paralel çalışabilmesi için **kesin dosya yollarını, veri biçimlerini ve veri sızıntısı (*data leakage*) kurallarını** tanımlar.

---

## 1. Sabit Dosya Biçimleri ve Yolları

### A) Train–Test Bölünme Dosyaları (`splits/`)
- **Yol:** `splits/{dataset}_seed{seed}.npz` (örn. `splits/veremi_extension_seed42.npz`)
- **İçerik (NumPy `.npz` arşivi):**
  - `train_idx`: `int64`, şekil `(N_train,)` — Eğitim örneklerinin satır indeksleri
  - `test_idx`: `int64`, şekil `(N_test,)` — Test örneklerinin satır indeksleri (`train_idx` ile kesişimi sıfırdır)
  - `y`: `int64`, şekil `(N,)` — Tüm satırların etiketleri (`0 = normal`, `1 = saldırı`)
  - `row_ids`: `int64`, şekil `(N,)` — `(entity_id, timestamp)` sıralaması sonrası `0..N-1` satır kimlikleri

### B) Özellik Çıkarım Çıktıları (`embeddings/`)
- **Yol:** `embeddings/{dataset}_{branch}.npy` veya tohum bağımlıysa `embeddings/{dataset}_{branch}_seed{seed}.npy`
  - `branch` değerleri: `roberta`, `tcn`, `tabllm`
- **Biçim:** NumPy `.npy` dosyası
  - **Veri tipi (`dtype`):** `np.float32`
  - **Şekil (`shape`):** `(N, D)` — Satır sayısı `N`, `row_ids` sırasıyla birebir aynı olmalıdır (`NaN` veya `Inf` içeremez).

### C) Deney Sonuç Dosyaları (`results/`)
- **Yol:** `results/{dataset}_{exp}_seed{seed}.json` (örn. `results/ton_iot_M4_seed42.json`)
- **Zorunlu JSON Anahtarları:**
  - `precision` (`float`)
  - `recall` (`float`)
  - `f1` (`float`)
  - `macro_f1` (`float`)
  - `fpr` (`float` — *False Positive Rate*, Yanlış Pozitif Oranı)
  - `roc_auc` (`float`)
  - `inference_time_ms` (`float` — örnek başına veya test kümesi toplam çıkarım süresi)
  - `confusion_matrix` (`[[TN, FP], [FN, TP]]` listesi)

---

## 2. Kırmızı Çizgiler: Veri Sızıntısını Önleme Kuralları

1. **Etiket sütunu (`label` / `y`) asla girdi olamaz:** Ne RoBERTa, ne TCN, ne de TabLLM metinselleştirmesi (*serialization*) sırasında hedef etiket kullanılamaz.
2. **Öğrenen her adım yalnızca `train_idx` üzerinde eğitilir (`fit`):**
   - Ölçekleyiciler (`StandardScaler`), `UMAP`, `VAE` ve `FEIF` **sadece `X[train_idx]`** görür.
   - `X[test_idx]` yalnızca dönüştürme (`transform`) ve son değerlendirme (`predict`) aşamasında kullanılır.
3. **Ortak bölünme zorunluluğu:** `M1`, `M2`, `M3` ve `M4` deneylerinin tamamı aynı `splits/{dataset}_seed{seed}.npz` dosyalarını kullanmak zorundadır.
4. **Zamansal ve araç/oturum sırası korunur:** Veri kümesi yüklenirken `(entity_id, timestamp)` sırasına göre deterministik sıralama yapılır; TCN kayan pencereleri (*sliding windows*) farklı araçların/oturumların sınırlarını aşamaz.

---

## 3. Git Dal (*Branch*) Akışı

- `main`: Yalnızca test edilmiş, çalışan ve sözleşmeye uyan kodlar birleştirilir.
- `feat/part1-data-m1`: Parça 1 (Veri yükleme, sabit split, RoBERTa, TCN, M1).
- `feat/part2-core-m4`: Parça 2 (UMAP, VAE, FEIF, metrikler, M4 üçlü füzyon).
- `feat/part3-tabllm-m2m3`: Parça 3 (TabLLM metinselleştirme & *embedding*, M2/M3, IEEE bildiri).
