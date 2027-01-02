"""README grafiklerini results/ altındaki CSV'lerden üretir: python src/plot_results.py"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import NullLocator

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Renk körlüğüne uygun palet; her model iki grafikte de aynı renkte
BERTURK_COLOR, LLM_COLOR = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
PRECISION_ORDER = ["fp32", "fp16", "8bit", "4bit"]


def style_axis(ax):
    """Çerçeveyi ve eksenleri geri plana iter; veri öne çıksın."""
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def load_berturk():
    """Her veri boyutu için en uzun eğitimin 3 seed ortalamasını ve sapmasını döndürür."""
    seeds = pd.read_csv(RESULTS_DIR / "berturk_seeds.csv")
    longest = seeds.groupby("train_size")["steps"].transform("max")
    chosen = seeds[seeds["steps"] == longest]
    return chosen.groupby("train_size")["macro_f1"].agg(["mean", "std"]).reset_index()


def plot_learning_curve():
    """Eğitim verisi arttıkça macro-F1; zero-shot yatay referans çizgisi."""
    berturk = load_berturk()
    qlora = pd.read_csv(RESULTS_DIR / "qlora.csv")
    zero_shot = pd.read_csv(RESULTS_DIR / "zero_shot.csv").set_index("precision")
    baseline = zero_shot.loc["fp16", "macro_f1"]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    style_axis(ax)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.axhline(baseline, color=MUTED, linewidth=1.5, dashes=(4, 3))
    ax.text(6029, baseline - 0.012, f"Zero-shot Qwen3-4B (fp16): {baseline:.2f}",
            color=MUTED, ha="right", va="top")

    ax.errorbar(berturk["train_size"], berturk["mean"], yerr=berturk["std"],
                color=BERTURK_COLOR, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", capsize=4, label="BERTurk (3 seed, ort. ± std)")
    ax.plot(qlora["train_size"], qlora["macro_f1"], color=LLM_COLOR, linewidth=2,
            marker="o", markersize=8, markeredgecolor="white",
            label="Qwen3-4B + QLoRA (tek seed)")
    ax.annotate(f"{berturk['mean'].iloc[-1]:.2f}", (6029, berturk["mean"].iloc[-1]),
                xytext=(10, 2), textcoords="offset points", color=TEXT)
    ax.annotate(f"{qlora['macro_f1'].iloc[-1]:.2f}", (6029, qlora["macro_f1"].iloc[-1]),
                xytext=(10, -8), textcoords="offset points", color=TEXT)

    ax.set_xscale("log")
    ax.set_xticks(qlora["train_size"], [str(n) for n in qlora["train_size"]])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("Eğitim örneği sayısı (log ölçek)", color=MUTED)
    ax.set_ylabel("Test macro-F1", color=MUTED)
    ax.set_title("50 örnekte QLoRA, daha fazla veride BERTurk önde", loc="left", color=TEXT)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "learning_curve.png")


def plot_quantization():
    """Her model için bellek, süre ve başarı; birimler farklı olduğundan ayrı paneller."""
    data = pd.read_csv(RESULTS_DIR / "quantization.csv")
    metrics = [("model_memory_gb", "Model belleği (GB)", "{:.2f}"),
               ("ms_per_text", "Haber başına süre (ms)", "{:.0f}"),
               ("macro_f1", "Test macro-F1", "{:.3f}")]
    models = [("BERTurk", BERTURK_COLOR), ("Qwen3-4B + QLoRA", LLM_COLOR)]

    fig, axes = plt.subplots(2, 3, figsize=(10, 4.8), height_ratios=[4, 3])
    for row, (model, color) in zip(axes, models):
        part = data[data["model"] == model].set_index("precision")
        part = part.reindex([p for p in PRECISION_ORDER if p in part.index])
        for ax, (column, title, fmt) in zip(row, metrics):
            style_axis(ax)
            bars = ax.barh(part.index, part[column], height=0.5, color=color)
            ax.bar_label(bars, labels=[fmt.format(v) for v in part[column]],
                         padding=4, color=TEXT)
            ax.invert_yaxis()
            ax.set_xticks([])
            ax.set_xlim(0, part[column].max() * 1.25)
            ax.set_title(title, loc="left", color=MUTED, fontsize=10)
        row[0].set_ylabel(model, color=TEXT)
    save(fig, "quantization.png")


def save(fig, name):
    """Grafiği results/figures/ altına yazar."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot_learning_curve()
    plot_quantization()
