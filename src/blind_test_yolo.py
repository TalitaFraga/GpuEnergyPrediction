"""Teste às cegas do preditor de energia do YOLOv8 (Parte 2).

As previsões para imagens de 800 px foram salvas (e commitadas) antes de
rodar esses experimentos, com o preditor treinado só em 640 e 1024 px.
Este script compara essas previsões congeladas com a energia medida.

Rode a partir da raiz do repositório:
    python src/blind_test_yolo.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # salva PNG sem abrir janela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


IMGSZ = 800
PREDICTIONS_CSV = Path(f"results/yolo_predictions_{IMGSZ}px.csv")
EXPERIMENTS_CSV = Path("results/yolo_experiments.csv")
OUTPUT_CSV = Path("results/yolo_blind_test.csv")
FIGURE = Path("results/figures/yolo_blind_test.png")

PHASE_TITLES = {"train": "Treino", "inference": "Inferência"}
BAND = 0.15  # faixa de ±15% em volta da previsão perfeita

# Mesmo padrão visual do plot_yolo.py.
MODEL_COLORS = {"yolov8n": "#257de0", "yolov8s": "#f47230", "yolov8m": "#00b894"}
TEXT_COLOR = "#333333"
GRID_COLOR = "#e5e5e5"


def build_comparison():
    pred = pd.read_csv(PREDICTIONS_CSV)
    exp = pd.read_csv(EXPERIMENTS_CSV)
    exp = exp[(exp["status"] == "ok") & (exp["imgsz"] == IMGSZ)]

    measured = (
        exp.groupby(["phase", "model", "batch"])["energy_j"]
        .agg(measured_energy_j="mean", measured_std_j="std", repetitions="size")
        .reset_index()
    )
    table = pred.merge(measured, on=["phase", "model", "batch"])
    table["error_percent"] = (
        100 * (table["predicted_energy_j"] - table["measured_energy_j"])
        / table["measured_energy_j"]
    )
    columns = [
        "phase", "model", "imgsz", "batch", "predictor",
        "predicted_energy_j", "measured_energy_j", "measured_std_j",
        "repetitions", "error_percent",
    ]
    return table[columns].round(1)


def plot_comparison(table):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))

    for ax, phase in zip(axes, ["train", "inference"]):
        data = table[table["phase"] == phase]
        values = pd.concat([data["measured_energy_j"], data["predicted_energy_j"]])
        low, high = values.min() * 0.75, values.max() * 1.15
        line = np.array([low, high])

        # Previsão perfeita (diagonal) e faixa de ±15%.
        ax.fill_between(line, line * (1 - BAND), line * (1 + BAND),
                        color="#eeeeee", zorder=0, label=f"±{BAND:.0%}")
        ax.plot(line, line, color="#999999", linewidth=1, zorder=1,
                label="previsão perfeita")

        for _, row in data.iterrows():
            color = MODEL_COLORS[row["model"]]
            ax.scatter(
                row["measured_energy_j"],
                row["predicted_energy_j"],
                s=70,
                facecolor="white" if row["batch"] == 4 else color,
                edgecolor=color,
                linewidth=1.8,
                zorder=3,
            )
            # No treino b4 e b8 têm a mesma previsão (mesma altura): rótulo
            # do b4 à direita e do b8 à esquerda para não se sobreporem.
            is_b4 = row["batch"] == 4
            ax.annotate(
                f"{row['error_percent']:+.0f}%",
                (row["measured_energy_j"], row["predicted_energy_j"]),
                xytext=(8, -3) if is_b4 else (-8, -3),
                textcoords="offset points",
                ha="left" if is_b4 else "right",
                fontsize=8,
                color=TEXT_COLOR,
            )

        mape = f"{data['error_percent'].abs().mean():.1f}".replace(".", ",")
        ax.set_title(
            f"{PHASE_TITLES[phase]} — erro médio {mape}% "
            f"(modelo {data['predictor'].iloc[0]})",
            fontsize=11,
            color=TEXT_COLOR,
        )
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
        ax.set_xlabel("Energia medida (J)", color=TEXT_COLOR)
        ax.grid(color=GRID_COLOR, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("Energia prevista (J)", color=TEXT_COLOR)

    # Legenda: cor = modelo, preenchimento = batch, mais diagonal e faixa.
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=8,
                   label=m.replace("yolov8", "YOLOv8"))
        for m, c in MODEL_COLORS.items()
    ] + [
        plt.Line2D([], [], marker="o", linestyle="", markersize=8,
                   markerfacecolor="white", markeredgecolor="#888888",
                   markeredgewidth=1.8, label="batch 4 (vazado)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=8,
                   color="#888888", label="batch 8 (cheio)"),
    ] + list(axes[0].get_legend_handles_labels()[0])
    axes[1].legend(handles=handles, frameon=False, fontsize=8, loc="upper left")

    fig.suptitle(
        f"Teste às cegas: previsões feitas antes de medir as imagens de {IMGSZ} px",
        fontsize=11,
        color=TEXT_COLOR,
    )
    fig.tight_layout()

    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=200)
    plt.close(fig)
    print(f"Gráfico salvo em {FIGURE}")


def main():
    table = build_comparison()
    table.to_csv(OUTPUT_CSV, index=False)
    print(table.to_string(index=False))

    print("\nErro médio absoluto (MAPE) por fase:")
    for phase, group in table.groupby("phase", sort=False):
        errors = group["error_percent"].abs()
        print(f"  {PHASE_TITLES[phase]}: {errors.mean():.1f}% (maior: {errors.max():.1f}%)")
    print(f"  Geral: {table['error_percent'].abs().mean():.1f}%")
    print(f"\nComparação salva em {OUTPUT_CSV}")

    plot_comparison(table)


if __name__ == "__main__":
    main()
