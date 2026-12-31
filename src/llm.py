"""LLM ile sınıflandırma: istem, metin kesme ve harf olasılığıyla tahmin.

Model serbest metin üretmez. Sınıflar A-H harfleriyle listelenir ve modelin
sıradaki token olarak hangi harfe en yüksek skoru verdiğine bakılır. Böylece
her haber için geçerli bir cevap, tek bir ileri geçişle elde edilir.
"""

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

LETTERS = "ABCDEFGH"

# Sıra, common.LABEL_NAMES ile aynı olmalı
PLAIN_NAMES = [
    "Dünya", "Ekonomi", "Kültür-Sanat", "Politika",
    "Sağlık", "Spor", "Türkiye", "Yazarlar",
]
DESCRIBED_NAMES = [
    "Dünya (yurt dışından haberler)",
    "Ekonomi (piyasalar, şirketler, finans)",
    "Kültür-Sanat (sinema, müzik, kitap, sergi)",
    "Politika (partiler, hükümet, meclis)",
    "Sağlık (hastalık, tedavi, beslenme)",
    "Spor (maçlar, takımlar, sporcular)",
    "Türkiye (yurt içi genel ve asayiş haberleri)",
    "Yazarlar (köşe yazısı, kişisel görüş)",
]
PROMPTS = {"plain": PLAIN_NAMES, "described": DESCRIBED_NAMES}


def truncate_like_berturk(texts, berturk_name, max_length):
    """Metinleri BERTurk'ün gördüğü yerden keser; iki model aynı içeriği okur."""
    tokenizer = AutoTokenizer.from_pretrained(berturk_name)
    encoded = tokenizer(
        texts, truncation=True, max_length=max_length, return_offsets_mapping=True
    )
    ends = [max(end for _, end in offsets) for offsets in encoded["offset_mapping"]]
    return [text[:end] for text, end in zip(texts, ends)]


def build_prompt(tokenizer, text, prompt_name):
    """Haberi ve A-H seçeneklerini modelin sohbet biçimine çevirir."""
    options = "\n".join(f"{l}) {n}" for l, n in zip(LETTERS, PROMPTS[prompt_name]))
    message = (
        "Aşağıdaki haberin kategorisini seç.\n\n"
        f"Kategoriler:\n{options}\n\n"
        f"Haber:\n{text}\n\n"
        "Yalnızca doğru kategorinin harfini yaz."
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": message}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def load_tokenizer(model_name):
    """Soldan dolduran tokenizer: son pozisyon her zaman cevabın yeri olur."""
    return AutoTokenizer.from_pretrained(model_name, padding_side="left")


def load_model(model_name, precision):
    """Modeli 'fp16', '8bit' veya '4bit' olarak tek GPU'ya yükler."""
    quantization = {
        "fp16": None,
        "8bit": BitsAndBytesConfig(load_in_8bit=True),
        "4bit": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        ),
    }[precision]
    return AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=quantization,
        dtype=torch.float16, device_map={"": 0},
    )


def get_letter_ids(tokenizer):
    """A-H harflerinin token id'leri; her harf tek token olmalı."""
    ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    assert all(len(i) == 1 for i in ids), f"Tek token olmayan harf var: {ids}"
    return [i[0] for i in ids]


def letter_logits(model, inputs, letter_ids):
    """Son pozisyondaki skorlardan yalnızca A-H harflerininkileri döndürür."""
    output = model(**inputs, logits_to_keep=1, use_cache=False)
    return output.logits[:, -1, letter_ids].float()


@torch.inference_mode()
def predict(model, tokenizer, prompts, batch_size):
    """Her istem için en yüksek skorlu sınıfın id'sini döndürür."""
    model.eval()
    letter_ids = get_letter_ids(tokenizer)
    # Benzer uzunlukları yan yana koymak gereksiz doldurmayı azaltır
    order = np.argsort([len(p) for p in prompts])
    predictions = np.empty(len(prompts), dtype=int)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = tokenizer(
            [prompts[i] for i in idx], return_tensors="pt",
            padding=True, add_special_tokens=False,
        ).to(model.device)
        predictions[idx] = letter_logits(model, batch, letter_ids).argmax(-1).cpu().numpy()
    return predictions
