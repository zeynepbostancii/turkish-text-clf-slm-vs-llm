# Türkçe Metin Sınıflandırmada Küçük Model mi, LLM mi?

Türkçe haberleri 8 kategoriye ayırmak için üç yöntemi aynı veriyle karşılaştırıyoruz: hiç eğitilmemiş bir LLM, tamamı eğitilen küçük bir model (BERTurk) ve QLoRA ile eğitilen bir LLM.

**Kısa cevap:** Bu görevde, birkaç yüz etiketli örnek varsa BERTurk. Tüm veriyle en yüksek skoru o alıyor ve Qwen3-4B'den yaklaşık 95 kat hızlı çalışıyor. LLM'in avantajı yalnızca 50 etiketli örnekte görüldü.

![Eğitim verisi miktarına göre test macro-F1](results/figures/learning_curve.png)

## Amaç

- Kaç etiketli örnekten sonra küçük bir modeli eğitmek LLM kullanmaktan iyi sonuç veriyor?
- Quantization bellekten ve süreden ne kazandırıyor, başarıdan ne götürüyor?
- Model karar verirken hangi kelimelere bakıyor?

## Veri

[BilCat](https://huggingface.co/datasets/ctoraman/BilCat-news-classification): Milliyet ve TRT'den 7.540 haber, 8 kategori.

- Birebir tekrar eden 3 haber, aynı metin hem eğitimde hem testte olmasın diye bölmeden önce silindi.
- Kalan 7.537 haber sınıf oranları korunarak bölündü: 6.029 eğitim, 754 validation, 754 test.
- 50, 200 ve 1000 örneklik kümeler eğitim bölmesinden, yine sınıf oranları korunarak seçildi.
- Sınıflar dengesiz: en kalabalık sınıf (Spor) en küçüğün (KulturSanat) 8,6 katı. Bu yüzden ana metrik, her sınıfa eşit ağırlık veren **macro-F1**.

## Yöntemler

| Yöntem | Model | Eğitim |
|---|---|---|
| Zero-shot | `Qwen/Qwen3-4B` | Yok |
| Tam fine-tune | `dbmdz/bert-base-turkish-cased` | Tüm ağırlıklar, lr 2e-5, batch 16, 3 epoch |
| QLoRA | `Qwen/Qwen3-4B`, 4-bit NF4 | Ağırlıkların %0,29'u (LoRA r=16), lr 1e-4, batch 4×4, 2 epoch |

- **En az 300 adım:** Küçük kümelerde 3 epoch çok az adım ettiği için (50 örnekte 12) her eğitim en az 300 adım sürdü.
- **LLM'den cevap alma:** Kategoriler A–H harfleriyle listeleniyor. Model metin üretmiyor, sıradaki token için en yüksek skoru alan harf tahmin sayılıyor. Böylece her cevap geçerli oluyor ve tek ileri geçiş yetiyor.
- **Aynı içerik:** Haberler iki model için de BERTurk'ün 512 token sınırında kesildi.
- **Seçimler validation ile yapıldı:** Hem istem hem de en iyi checkpoint. Test bölmesi yalnızca ölçüm için kullanıldı.

## Sonuçlar

Test macro-F1 (parantez içinde accuracy):

| Yöntem | 0 örnek | 50 | 200 | 1000 | 6.029 (tümü) |
|---|---|---|---|---|---|
| Zero-shot, fp16 | 0,489 (0,562) | | | | |
| Zero-shot, 4-bit | 0,427 (0,495) | | | | |
| BERTurk, 3 seed | | 0,504 ± 0,043 (0,675) | **0,746 ± 0,015** (0,818) | **0,830 ± 0,012** (0,879) | **0,888 ± 0,016** (0,909) |
| Qwen3-4B + QLoRA, tek seed | | **0,599** (0,683) | 0,727 (0,769) | 0,800 (0,844) | 0,866 (0,899) |

- **50 örnekte QLoRA önde.** 200 örnekten itibaren BERTurk'ün ortalaması daha yüksek, ama 200'deki ve tüm verideki fark (yaklaşık 0,02) seed'ler arası oynamaya yakın.
- **Zero-shot, 50 örnekle eğitilen BERTurk'e yakın**, ama daha fazla veriyle eğitilen modellerin çok gerisinde. En zayıf olduğu sınıf Yazarlar: fp16 model köşe yazılarının yalnızca %9'unu buldu.

### Quantization

![Hassasiyete göre bellek, süre ve başarı](results/figures/quantization.png)

Çubuklar her panelde kendi içinde ölçekli. Ölçümler tek bir T4 GPU'da, batch 8 ile birer kez yapıldı. Buradaki BERTurk tek bir eğitimin kaydedilmiş modelidir, bu yüzden skoru üstteki 3 seed ortalamasından farklı.

| Model | Hassasiyet | Macro-F1 | Model belleği | En yüksek GPU belleği | Haber başına |
|---|---|---|---|---|---|
| BERTurk | fp32 | 0,903 | 0,44 GB | 0,59 GB | 16,6 ms |
| BERTurk | fp16 | 0,903 | 0,22 GB | 0,30 GB | **4,0 ms** |
| BERTurk | 8-bit | 0,909 | 0,14 GB | 0,25 GB | 10,9 ms |
| BERTurk | 4-bit | 0,900 | **0,09 GB** | **0,18 GB** | 4,4 ms |
| Qwen3-4B + QLoRA | fp16 | 0,836 | 8,09 GB | 8,83 GB | 366 ms |
| Qwen3-4B + QLoRA | 8-bit | 0,836 | 4,46 GB | 5,42 GB | 393 ms |
| Qwen3-4B + QLoRA | 4-bit | 0,866 | 2,64 GB | 3,46 GB | 386 ms |

- **BERTurk için fp16 en iyi seçim:** fp32 ile aynı skor, yarı bellek, yaklaşık 4 kat hız.
- **Quantization belleği azaltıyor ama hızlandırmıyor.** 8-bit ve 4-bit modeller fp16'dan hızlı değil.
- **QLoRA modeli en iyi sonucu 4-bit'te veriyor.** Adaptör 4-bit model üzerinde eğitildi. Olası açıklama, sıkıştırmanın yol açtığı sapmaya da uyum sağlamış olması.
- **Eğitilmemiş modelde durum tersi:** 4-bit, zero-shot skorunu 0,489'dan 0,427'ye düşürdü.

## Açıklanabilirlik

BERTurk'ün kararları Captum'un Layer Integrated Gradients yöntemiyle incelendi. Her sınıftan en fazla 20 doğru tahmin alındı ve en az 3 haberde geçen kelimeler sıralandı.

| Sınıf | Kararı en çok destekleyen kelimelerden bazıları |
|---|---|
| Dunya | rusya, başkenti, washington, abd |
| Ekonomi | bankası, ticaret, dolar, milyar |
| KulturSanat | oyuncu, festivali, film, sinema |
| Politika | chp, cumhurbaşkanı, mhp, parti |
| Saglik | hastalıklar, sağlık, diyet, tıp |
| Spor | basketbol, futbol, kupası, lig |
| Turkiye | olay, müdürlüğü, cinayeti, jandarma |
| Yazarlar | hafta, hatta, sadece, söz |

- Yazarlar sınıfında konu kelimelerinin yanında üslup kelimeleri de öne çıkıyor, çünkü bu sınıf bir konu değil, bir yazı türü.
- Modelin en emin olduğu 8 hatanın 3'ü, Spor veya Ekonomi sanılan köşe yazıları ([captum_errors.csv](results/captum_errors.csv)).
- Hesabın yaklaşıklık hatası, toplam katkıya oranla ortanca %2, %90'lık dilimde %8.
- Açıklamalar haberlerin ilk 256 token'ıyla hesaplandı. Bu kesme, test tahminlerinin %96'sını değiştirmiyor.

## Sınırlamalar

- QLoRA tek seed'le, BERTurk üç seed'le eğitildi. Yakın skorlar kesin üstünlük sayılmamalı.
- Her veri boyutu için tek bir alt küme kullanıldı. Özellikle 50 örnekte başka bir seçim sonucu değiştirebilir.
- Eğitim süreleri eşit değil. Tüm veride BERTurk 3, QLoRA 2 epoch gördü. 1000 örnekte 300 adım BERTurk'e az geldiği için 1.135 adımlık eğitim de denendi ve validation'da daha iyi çıktı (test 0,785 → 0,830). QLoRA'da bu deneme yapılmadı.
- KulturSanat ve Saglik testte yalnızca 22'şer haber. Tek bir hata bu sınıfların skorunu belirgin oynatıyor.
- Tek bir LLM ve iki istem denendi. Daha büyük bir model farklı sonuç verebilir.

## Gelecek iş

- Notebook'lardaki parametreleri `configs/` altındaki YAML dosyalarına taşımak
- QLoRA'yı birden fazla seed ve 1000 örnekte daha uzun eğitimle tekrarlamak
- Farklı rastgele alt kümelerle denemek

## Nasıl Çalıştırılır

Notebook'lar Kaggle'da (GPU T4, internet açık) çalışır. Her birini **Save & Run All** ile çalıştırıp çıktısını sonrakine girdi olarak ekleyin.

| Notebook | İş | Gereken girdi |
|---|---|---|
| `01_veri_inceleme` | Veri analizi | |
| `02_split` | Bölmeler (GPU gerekmez) | |
| `03_berturk`, `03b_berturk_seeds` | BERTurk eğitimi, 3 seed tekrarı | 02 |
| `04_zero_shot` | Zero-shot Qwen3-4B | 02 |
| `05_qlora` | QLoRA eğitimi | 02 |
| `06_quantization` | Hız, bellek, başarı | 02, 03, 05 |
| `07_captum` | Açıklanabilirlik | 02, 03 |

`05_qlora` dört boyutun hepsinde T4 ile yaklaşık 15 saat sürer, Kaggle'ın sınırı 12 saattir. `TRAIN_SPLITS` listesini ikiye bölüp ayrı koşularda çalıştırın.

Grafikleri `results/` altındaki CSV'lerden yeniden üretmek için:

```bash
pip install pandas matplotlib
python src/plot_results.py
```

## Kaynaklar

- C. Toraman, F. Can, S. Koçberber. *Developing a text categorization template for Turkish news portals.* INISTA 2011. [DOI](https://doi.org/10.1109/INISTA.2011.5946096)
- [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased)
- [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)
- Dettmers ve ark. [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314), 2023
- Sundararajan ve ark. [Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365) (Integrated Gradients), 2017
- [Captum](https://captum.ai)
