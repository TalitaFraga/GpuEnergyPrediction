"""Análise dos experimentos YOLOv8 (Parte 2).

Lê results/yolo_experiments.csv e gera results/yolo_summary.csv:
uma linha por configuração (fase × modelo × imagem × batch),
com a média das repetições.

Rode a partir da raiz do repositório:
    python src/plot_yolo.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # salva PNG sem abrir janela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT_CSV = Path("results/yolo_experiments.csv")
SUMMARY_CSV = Path("results/yolo_summary.csv")
DETECTIONS_CSV = Path("results/yolo_detections.csv")
QUALITY_CSV = Path("results/yolo_detection_quality.csv")
FIGURES_DIR = Path("results/figures")

MODELS = ["yolov8n", "yolov8s", "yolov8m"]
IMAGE_SIZES = [640, 800, 1024]
PHASE_TITLES = {"train": "Treino", "inference": "Inferência"}

# Cores testadas para daltonismo; batch 8 também leva hachura.
BATCH_STYLE = {
    4: {"color": "#257de0", "hatch": None},
    8: {"color": "#f47230", "hatch": "//"},
}
MODEL_COLORS = {"yolov8n": "#257de0", "yolov8s": "#f47230", "yolov8m": "#00b894"}
IMAGE_MARKERS = {640: "o", 800: "^", 1024: "s"}
TEXT_COLOR = "#333333"
GRID_COLOR = "#e5e5e5"

# Colunas que identificam uma configuração.
GROUP_COLUMNS = ["phase", "model", "imgsz", "batch"]

# Métricas das quais tiramos a média das repetições.
MEAN_COLUMNS = [
    "energy_j",
    "energy_per_image_j",
    "duration_s",
    "avg_power_w",
    "avg_gpu_util_percent",
    "avg_cpu_percent",
]


def load_results():
    df = pd.read_csv(INPUT_CSV)
    # Só usamos execuções que terminaram bem.
    return df[df["status"] == "ok"]


def build_summary(df):
    grouped = df.groupby(GROUP_COLUMNS)

    summary = grouped[MEAN_COLUMNS].mean()
    summary["energy_std_j"] = grouped["energy_j"].std()
    # Coeficiente de variação: quanto as repetições variam, em %.
    summary["energy_cv_percent"] = 100 * summary["energy_std_j"] / summary["energy_j"]
    summary["repetitions"] = grouped.size()

    summary = summary.reset_index()
    # Treino primeiro, depois inferência.
    summary["phase"] = pd.Categorical(
        summary["phase"], categories=["train", "inference"], ordered=True
    )
    return summary.sort_values(GROUP_COLUMNS).round(2)


def plot_energy(summary, phase):
    """Barras de energia: um painel por tamanho de imagem, barras por batch."""
    data = summary[summary["phase"] == phase]
    # Um painel por tamanho de imagem.
    fig, axes = plt.subplots(
        1, len(IMAGE_SIZES), figsize=(4.5 * len(IMAGE_SIZES), 4), sharey=True
    )

    x = np.arange(len(MODELS))
    width = 0.38

    for ax, imgsz in zip(axes, IMAGE_SIZES):
        for i, batch in enumerate([4, 8]):
            rows = (
                data[(data["imgsz"] == imgsz) & (data["batch"] == batch)]
                .set_index("model")
                .reindex(MODELS)
            )
            style = BATCH_STYLE[batch]
            # Pequeno espaço entre as duas barras de cada modelo.
            positions = x + (i - 0.5) * (width + 0.02)
            bars = ax.bar(
                positions,
                rows["energy_j"],
                width,
                yerr=rows["energy_std_j"],
                color=style["color"],
                hatch=style["hatch"],
                edgecolor="white",
                linewidth=0,
                error_kw={"elinewidth": 1, "capsize": 3, "ecolor": TEXT_COLOR},
                label=f"batch {batch}",
            )
            ax.bar_label(
                bars,
                labels=[f"{v:.0f}" for v in rows["energy_j"]],
                padding=3,
                fontsize=8,
                color=TEXT_COLOR,
            )

        ax.set_title(f"Imagem {imgsz} px", fontsize=11, color=TEXT_COLOR)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("yolov8", "YOLOv8") for m in MODELS])
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("Energia da GPU (J)", color=TEXT_COLOR)
    axes[0].legend(frameon=False)
    detail = "5 épocas, 1200 imagens" if phase == "train" else "300 imagens"
    fig.suptitle(
        f"{PHASE_TITLES[phase]} — energia média por execução ({detail}; "
        "barra de erro = desvio padrão)",
        fontsize=11,
        color=TEXT_COLOR,
    )
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"yolo_{phase}_energy.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Gráfico salvo em {path}")


def build_detection_quality():
    """Erro de contagem de ovos por configuração, só nas fotos de validação.

    As fotos de validação não foram usadas no treino, então medem o
    desempenho real. As repetições dão contagens idênticas
    (deterministic=True), por isso usamos só a repetição 1.
    """
    det = pd.read_csv(DETECTIONS_CSV)
    det = det[(det["split"] == "val") & (det["repetition"] == 1)].copy()
    det["error"] = det["count_detected"] - det["count_obs"]

    rows = []
    for (model, imgsz, batch), group in det.groupby(["model", "imgsz", "batch"]):
        rows.append(
            {
                "model": model,
                "imgsz": imgsz,
                "batch": batch,
                "num_photos": len(group),
                "mae": group["error"].abs().mean(),  # erro médio, em ovos
                "bias": group["error"].mean(),  # negativo = conta para menos
                "corr": group["count_obs"].corr(group["count_detected"]),
            }
        )
    return pd.DataFrame(rows).round(2)


def plot_energy_vs_quality(summary, quality):
    """Energia (treino e inferência) × erro de contagem (MAE)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)

    for ax, phase in zip(axes, ["train", "inference"]):
        energy = summary[summary["phase"] == phase][
            ["model", "imgsz", "batch", "energy_j"]
        ]
        data = quality.merge(energy, on=["model", "imgsz", "batch"])

        for _, row in data.iterrows():
            color = MODEL_COLORS[row["model"]]
            # Batch 4 = marcador vazado; batch 8 = cheio (sem rótulos de texto,
            # que se sobrepunham com 3 tamanhos de imagem).
            ax.scatter(
                row["energy_j"],
                row["mae"],
                s=80 if row["imgsz"] == 800 else 60,  # triângulo parece menor
                facecolor="white" if row["batch"] == 4 else color,
                edgecolor=color,
                marker=IMAGE_MARKERS[row["imgsz"]],
                linewidth=1.8,
                zorder=3,
            )

        ax.set_title(PHASE_TITLES[phase], fontsize=11, color=TEXT_COLOR)
        ax.set_xlabel("Energia da GPU por execução (J)", color=TEXT_COLOR)
        ax.grid(color=GRID_COLOR, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("Erro médio na contagem (ovos/foto)", color=TEXT_COLOR)

    # Legenda: cor = modelo, formato = tamanho da imagem, preenchimento = batch.
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=8,
                   label=m.replace("yolov8", "YOLOv8"))
        for m, c in MODEL_COLORS.items()
    ] + [
        plt.Line2D([], [], marker=mk, linestyle="", color="#888888",
                   markersize=8, label=f"{size} px")
        for size, mk in IMAGE_MARKERS.items()
    ] + [
        plt.Line2D([], [], marker="o", linestyle="", markersize=8,
                   markerfacecolor="white", markeredgecolor="#888888",
                   markeredgewidth=1.8, label="batch 4 (vazado)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=8,
                   color="#888888", label="batch 8 (cheio)"),
    ]
    axes[1].legend(handles=handles, frameon=False, fontsize=9, loc="upper right")

    fig.suptitle(
        "Energia × qualidade da contagem (60 fotos de validação; "
        "menor erro = melhor)",
        fontsize=11,
        color=TEXT_COLOR,
    )
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / "yolo_energy_vs_quality.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Gráfico salvo em {path}")


def main():
    df = load_results()
    summary = build_summary(df)
    summary.to_csv(SUMMARY_CSV, index=False)

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.to_string(index=False))
    print(f"\nResumo salvo em {SUMMARY_CSV} ({len(summary)} configurações).")

    for phase in ["train", "inference"]:
        plot_energy(summary, phase)

    quality = build_detection_quality()
    quality.to_csv(QUALITY_CSV, index=False)
    print("\n" + quality.to_string(index=False))
    print(f"Qualidade da detecção salva em {QUALITY_CSV}")
    plot_energy_vs_quality(summary, quality)


if __name__ == "__main__":
    main()
