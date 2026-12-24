# 4 Sayfalık IEEE Konferans Bildirisi Planı (`paper/`)

Dönem sonunda **İngilizce**, kaynakça dahil **toplam 4 sayfa**, **IEEE konferans şablonunda** (`IEEEtran`) bir bildiri teslim edilecektir.

## Dosyalar
- `paper/main.tex`: Resmi `IEEEtran` konferans taslağı (Kişi 3 bölümleri, TikZ mimari şeması, 3 düzeyli sonuç tablosu iskeleti ve Kişi 1/2 birleştirme alanları hazır).
- `paper/references.bib`: Doğrulanmış BibTeX kaynakçası (14 temel makale: A-CIDS, TabLLM, RoBERTa, DistilBERT, TCN, UMAP, VAE, IF, EIF, VeReMi_Extension, ToN-IoT, VFC/CIDS).

## Kim Hangi Bölümü Yazacak? (~1.3 sayfa / kişi)

| Bildiri Bölümü | Sorumlu Kişi | Durum | Ne Yazacak? |
|---|---|---|---|
| `Title, Abstract, Keywords, I. Introduction` | **Kişi 3** | Taslak hazır *(sonuç sayıları M1–M4 bitince güncellenecek)* | Araç ağlarında güvenlik problemi, çalışmanın amacı ve katkıları |
| `II. Related Work` | **Kişi 3** | Tamamlandı | A-CIDS, RoBERTa, TCN ve TabLLM giriş/çıkış/görev özeti |
| `III. Proposed Method` | **Kişi 2** *(+ Kişi 3 TabLLM alt kısmı & Mimari Şema)* | Fig. 1 + III-A hazır; III-B/C Kişi 2'yi bekliyor | TabLLM cümleleştirme & ara katman embedding, üçlü füzyon, UMAP–VAE–FEIF |
| `IV. Experimental Setup` | **Kişi 1** | Kişi 1'i bekliyor (`[TODO -- Kişi 1]`) | VeReMi\_Extension & ToN-IoT özellikleri, %80/%20 bölünme protokolü (5 seed), sızıntı önlemleri, `Project-A-CIDS` eksikleri |
| `V. Results and Discussion` | **Kişi 2** & **Kişi 1** | Tablo iskeleti hazır; M1–M4 değerleri bekleniyor | 3 düzeyli kıyaslama tablosu (Makale vs M1 vs M2–M4), zorunlu metrikler, karışıklık matrisi ve hata analizi |
| `VI. Conclusion & References` | **Kişi 3** | Taslak & BibTeX tamamlandı | Genel özet, gelecek çalışmalar ve tüm metni **4 sayfa** sınırına oturtma |

## Derleme (Overleaf veya Yerel LaTeX)
1. **Overleaf (Önerilen):** `paper/main.tex` ve `paper/references.bib` dosyalarını yeni bir Overleaf projesine yükleyip `pdfLaTeX` ile derleyin (`IEEEtran` Overleaf'te ön-yüklüdür).
2. **Yerel TeX Live / MiKTeX:**
```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
3. **4 Sayfa Sınırı Kontrolü:** Kişi 1 ve Kişi 2 kendi `[TODO]` bloklarını doldurduktan sonra Kişi 3 son birleştirmeyi yapıp kaynakça dahil tam **4 sayfa** sığdığını doğrulayacaktır.
