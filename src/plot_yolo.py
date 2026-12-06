"""Análise dos experimentos YOLOv8 (Parte 2).

Lê results/yolo_experiments.csv e gera results/yolo_summary.csv:
uma linha por configuração (fase × modelo × imagem × batch),
com a média das repetições.

Rode a partir da raiz do repositório:
    python src/plot_yolo.py
"""

from pathlib import Path

import pandas as pd


INPUT_CSV = Path("results/yolo_experiments.csv")
SUMMARY_CSV = Path("results/yolo_summary.csv")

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


def main():
    df = load_results()
    summary = build_summary(df)
    summary.to_csv(SUMMARY_CSV, index=False)

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.to_string(index=False))
    print(f"\nResumo salvo em {SUMMARY_CSV} ({len(summary)} configurações).")


if __name__ == "__main__":
    main()
