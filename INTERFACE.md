# Ortak Çalışma Kuralları (`INTERFACE.md`)

Bu dosya, 3 kişinin aynı projede **birbirinin kodunu bozmadan** paralel çalışabilmesi için uyulması gereken tek kurallar listesidir. Bunu "aynı Excel tablosunun satır sırasını bozmama sözleşmesi" gibi düşünebilirsiniz.

---

## 1. Herkesin Kullanacağı 3 Ortak Dosya Formatı

> **Hazır Ortak Klasörler (Google Drive):**
> - **Parça 1 (`data/`, `splits/`, `RoBERTa` + `TCN`):** https://drive.google.com/drive/folders/1AcMYov3KuWmLOgSHGgkoTBOv_B0Ile6z
> - **Parça 3 (`TabLLM` — `ton_iot_tabllm.npy`, `veremi_extension_tabllm.npy`):** https://drive.google.com/drive/folders/1MevpdtKrfhZDB3F0VZwCrI7jC4Ky1gd5

### A) Bölünme Dosyaları (`splits/{dataset}_seed{seed}.npz`) — *Kişi 1 üretir, herkes kullanır*
- Örnek dosya: `splits/veremi_extension_seed42.npz`
- İçinde 4 dizi bulunur:
  - `train_idx`: Eğitimde kullanılacak satır numaraları (%80)
  - `test_idx`: Sadece en sonda test için kullanılacak satır numaraları (%20)
  - `y`: Gerçek cevaplar (`0 = normal`, `1 = saldırı`)
  - `row_ids`: `0, 1, 2, ..., N-1` şeklinde sabit satır sırası
- **Kural:** `M1`, `M2`, `M3` ve `M4` deneylerinin hepsi **birebir aynı** `.npz` dosyalarını kullanmak zorundadır.

### B) Yapay Zeka Çıktıları (`embeddings/*.npy`) — *Kişi 1 ve Kişi 3 üretir*
- Her kol, kendi ürettiği sayısal özeti (*embedding*) şu adla kaydeder:
  - `embeddings/{dataset}_roberta.npy` *(Kişi 1)*
  - `embeddings/{dataset}_tcn_seed{seed}.npy` *(Kişi 1 — eğitim ölçekleyicisine bağlı olduğu için seed'e göre ayrı)*
  - `embeddings/{dataset}_tabllm.npy` *(Kişi 3)*
- **Kural:**
  - Dosya tipi **NumPy `np.float32`** olmalıdır.
  - Boyutu **`(N, D)`** olmalıdır (`N` = toplam satır sayısı; satır sırası `splits/*.npz` içindeki `row_ids` ile birebir aynı olmalıdır).
  - İçinde `NaN` (boş/tanımsız sayı) veya `Inf` (sonsuz) bulunmamalıdır.

### C) Deney Sonuçları (`results/{dataset}_{exp}_seed{seed}.json`) — *Herkes kendi deneyini kaydeder*
- Örnek dosya: `results/ton_iot_M4_seed42.json`
- Ödevde zorunlu tutulan şu alanlar mutlaka yer almalıdır:
  - `precision`, `recall`, `f1`, `macro_f1`, `fpr` (*False Positive Rate* — normal araca yanlışlıkla saldırı deme oranı), `roc_auc`, `inference_time_ms` (çıkarım süresi) ve `confusion_matrix` (`[[TN, FP], [FN, TP]]`).

---

## 2. Puan Kıran Hata: Veri Sızıntısı (*Data Leakage*) Yasağı

Sınav sorularını önceden görmek gibi düşün — aşağıdakiler **kesinlikle yasaktır**:
1. **Cevap sütununu (`label`, `attack_type` vb.) girdiye koyma:** Ne RoBERTa, ne TCN, ne de TabLLM cümleleştirme (*serialization*) aşamasında hedef etiketi göremez.
2. **Test verisiyle öğrenme yapma:** Ölçekleme (`StandardScaler`), `UMAP`, `VAE` ve `FEIF` **yalnızca `train_idx` satırlarıyla** eğitilir (`fit`). Test satırları (`test_idx`) sadece dönüştürme (`transform`) ve ölçüm (`predict`) aşamasında görülür.
3. **Araç sınırlarını karıştırma:** TCN kayan pencereleri (*sliding windows*) oluşturulurken farklı araçların veya oturumların kayıtları birbirine karıştırılamaz.

---

## 3. Git Dal (*Branch*) Düzeni

- `main`: Sadece çalışan ve test edilmiş kodlar buraya alınır.
- `feat/part1-data-m1`: Kişi 1'in çalışma dalı.
- `feat/part2-core-m4`: Kişi 2'nin çalışma dalı.
- `feat/part3-tabllm-m2m3`: Kişi 3'ün çalışma dalı.
