"""Tüm notebook'ların ortak kullandığı yardımcılar: ortam, bölmeler, metrikler."""

import os
from glob import glob

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

IS_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
COLAB_DIR = "/content/drive/MyDrive/turkish-text-clf-slm-vs-llm"

TEXT_COLUMN = "Text"
LABEL_COLUMN = "Class"

# Alfabetik sıra: 03_berturk.ipynb'deki etiket id'leriyle aynı
LABEL_NAMES = [
    "Dunya", "Ekonomi", "KulturSanat", "Politika",
    "Saglik", "Spor", "Turkiye", "Yazarlar",
]
LABEL2ID = {name: i for i, name in enumerate(LABEL_NAMES)}


def get_base_dir():
    """Kalıcı çıktı klasörünü döndürür; Colab'da Drive'ı bağlar."""
    if IS_KAGGLE:
        return "/kaggle/working"
    from google.colab import drive

    drive.mount("/content/drive")
    return COLAB_DIR


def find_input_dir(marker):
    """Girdiler arasında `marker` yolunu içeren klasörü bulur; tam bir tane olmalı."""
    root = "/kaggle/input" if IS_KAGGLE else COLAB_DIR
    matches = glob(f"{root}/**/{marker}", recursive=True)
    if len(matches) != 1:
        raise FileNotFoundError(f"'{marker}' için tek eşleşme bekleniyordu, bulunan: {matches}")
    return matches[0][: -len(marker)].rstrip("/")


def load_split(name):
    """02_split.ipynb'nin kaydettiği bölmeyi (metinler, etiket id'leri) olarak yükler."""
    from datasets import load_from_disk

    path = os.path.join(find_input_dir("splits/train_50"), "splits", name)
    split = load_from_disk(path, keep_in_memory=True)
    return list(split[TEXT_COLUMN]), np.array([LABEL2ID[v] for v in split[LABEL_COLUMN]])


def compute_scores(y_true, y_pred):
    """Accuracy ve macro-F1 döndürür."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def print_report(y_true, y_pred, title):
    """Özet skorları ve sınıf bazında raporu yazdırır, skorları döndürür."""
    scores = compute_scores(y_true, y_pred)
    print(f"--- {title} ---")
    print(f"accuracy: {scores['accuracy']:.4f}, macro_f1: {scores['macro_f1']:.4f}\n")
    print(classification_report(
        y_true, y_pred, labels=range(len(LABEL_NAMES)),
        target_names=LABEL_NAMES, zero_division=0,
    ))
    return scores
