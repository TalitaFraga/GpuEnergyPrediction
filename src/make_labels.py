import argparse
from pathlib import Path

import cv2
import pandas as pd

from autolabel import detect


EGG_CLASS = 0  # única classe do dataset: "ovo"


def to_yolo(box, image_width, image_height):
    # (x, y, largura, altura) em pixels, a partir do canto superior esquerdo
    # -> (x_centro, y_centro, largura, altura) normalizados entre 0 e 1.
    x, y, w, h = box
    return (
        (x + w / 2) / image_width,
        (y + h / 2) / image_height,
        w / image_width,
        h / image_height,
    )


def write_label(path, boxes, image_width, image_height):
    with open(path, "w") as f:
        for box in boxes:
            xc, yc, w, h = to_yolo(box, image_width, image_height)
            f.write(f"{EGG_CLASS} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="data/zenodo/ovitrap_sample_pics")
    parser.add_argument("--csv", default="data/zenodo/observed_egg_counts.csv")
    parser.add_argument("--output", default="ovitrap_labels")
    parser.add_argument("--n_train", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42, help="semente: mesmo valor = mesma divisão")
    args = parser.parse_args()

    labels_dir = Path(args.output) / "labels"

    # Não mistura rótulos de execuções diferentes.
    if labels_dir.exists() and any(labels_dir.rglob("*.txt")):
        print(f"A pasta {labels_dir} já tem rótulos. Apague-a ou use --output com outro nome.")
        return

    counts = pd.read_csv(args.csv)
    photos = {p.stem: p for p in Path(args.images).iterdir() if p.is_file()}

    # Embaralha com semente fixa e corta: primeiros n_train = treino, resto = validação.
    shuffled = counts.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    shuffled["split"] = ["train" if i < args.n_train else "val" for i in range(len(shuffled))]

    for split in ["train", "val"]:
        (labels_dir / split).mkdir(parents=True, exist_ok=True)

    rows = []
    for i, row in enumerate(shuffled.itertuples(), start=1):
        photo = photos[row.code]

        # Tamanho lido com o OpenCV, o mesmo leitor que o detect usa.
        image_height, image_width = cv2.imread(str(photo)).shape[:2]
        boxes = detect(photo)

        write_label(labels_dir / row.split / f"{photo.stem}.txt", boxes, image_width, image_height)

        rows.append({
            "code": row.code,
            "split": row.split,
            "count_obs": row.count_obs,
            "count_detected": len(boxes),
        })

        if i % 50 == 0:
            print(f"  {i}/{len(shuffled)} fotos processadas")

    report = pd.DataFrame(rows).sort_values(["split", "code"])
    report_path = Path(args.output) / "report.csv"
    report.to_csv(report_path, index=False)

    print("\nResumo por divisão:")
    summary = report.groupby("split").agg(
        fotos=("code", "size"),
        ovos_tecnico=("count_obs", "sum"),
        caixas_automaticas=("count_detected", "sum"),
        fotos_sem_caixa=("count_detected", lambda c: (c == 0).sum()),
    )
    print(summary.to_string())
    print(f"\nRótulos salvos em: {labels_dir}/train e {labels_dir}/val")
    print(f"Relatório salvo em: {report_path}")


if __name__ == "__main__":
    main()
