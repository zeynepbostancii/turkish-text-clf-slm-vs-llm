# Proje: Türkçe Metin Sınıflandırmada Küçük Model mi, LLM mi?

## Amaç
BilCat haber veri setinde (ctoraman/BilCat-news-classification) 3 yöntemi
karşılaştırmak: zero-shot LLM, BERTurk tam fine-tune, küçük LLM + QLoRA.
Her yöntem 50 / 200 / 1000 / tüm eğitim verisiyle denenecek.
Sonra quantization ile hız-bellek kıyası ve Captum ile açıklanabilirlik.

## Bağlam
- Baykar NLP stajı için portfolyo projesi; her satırı mülakatta savunabilmeliyim.
- Eğitim Colab/Kaggle GPU'sunda çalışacak; kod GitHub üzerinden oraya çekilecek.

## Kurallar
- Python, Hugging Face (transformers, datasets, peft, bitsandbytes, trl), PyTorch.
- Tüm ayarlar configs/ altında YAML dosyalarında; kodda sabit değer yok.
- Her deneyde seed sabit; eğitim kayıtları TensorBoard'a, sonuçlar results/ klasörüne kaydedilsin.
- Kod okunabilir olsun, fonksiyonlar kısa ve açıklamalı.
- Büyük bir değişiklikten önce plan sun, onayımı bekle.
- Bana her zaman Türkçe cevap ver.
- Koddaki isimler (fonksiyon, değişken, dosya adı, config anahtarları) İngilizce olsun; yorumlar ve docstring'ler Türkçe yazılsın.
