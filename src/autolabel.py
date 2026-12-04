import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# Passo 1: palito (tudo que não é o fundo verde)
GREEN_LOW = (35, 40, 40)      # HSV no OpenCV: matiz 0-180, saturação e valor 0-255
GREEN_HIGH = (85, 255, 255)
EDGE_EROSION_PX = 25          # tamanho do "pincel" que corta ~12 px de cada borda

# Passo 2: manchas escuras
BACKGROUND_BLUR_PX = 51       # janela do medianBlur (precisa ser ímpar)
MIN_DARKER_THAN_BACKGROUND = 50
MAX_GRAY = 70

# Passo 3: tamanho de um ovo (em pixels, na resolução original 1536 x 2048)
MIN_AREA = 12
MAX_AREA = 400
MAX_SIDE = 45


def stick_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    not_green = cv2.bitwise_not(cv2.inRange(hsv, GREEN_LOW, GREEN_HIGH))

    # Fica só a maior região conectada (o palito). O rótulo 0 é o fundo.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(not_green)
    if n < 2:
        return np.zeros(not_green.shape, dtype=np.uint8)
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask = np.where(labels == largest, 255, 0).astype(np.uint8)

    # Erode as bordas: remove sombra da borda e parte das marcas de caneta.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (EDGE_EROSION_PX, EDGE_EROSION_PX))
    return cv2.erode(mask, kernel)


def dark_spots(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # O medianBlur grande estima o tom da madeira ao redor de cada pixel.
    background = cv2.medianBlur(gray, BACKGROUND_BLUR_PX)
    darker_than_background = background.astype(np.int16) - gray.astype(np.int16)

    spots = (
        (darker_than_background > MIN_DARKER_THAN_BACKGROUND)
        & (gray < MAX_GRAY)
        & (mask > 0)
    )
    return spots.astype(np.uint8) * 255


def egg_sized_boxes(spots):
    n, _, stats, _ = cv2.connectedComponentsWithStats(spots, connectivity=8)

    boxes = []
    for i in range(1, n):  # 0 é o fundo
        x, y, w, h, area = stats[i]
        if MIN_AREA <= area <= MAX_AREA and max(w, h) <= MAX_SIDE:
            boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def detect(image_path):
    """Encontra ovos numa foto de palito. Devolve uma lista de caixas (x, y, largura, altura)."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Não consegui abrir a imagem: {image_path}")

    mask = stick_mask(image)
    spots = dark_spots(image, mask)
    return egg_sized_boxes(spots)


def run_test(images_folder, csv_path, output_path):
    counts = pd.read_csv(csv_path)
    photos = {p.stem: p for p in Path(images_folder).iterdir() if p.is_file()}

    rows = []
    for i, (code, observed) in enumerate(zip(counts["code"], counts["count_obs"]), start=1):
        detected = len(detect(photos[code]))
        rows.append({"code": code, "count_obs": observed, "count_detected": detected})
        if i % 50 == 0:
            print(f"  {i}/{len(counts)} fotos processadas")

    df = pd.DataFrame(rows)
    error = df["count_detected"] - df["count_obs"]

    pearson = np.corrcoef(df["count_obs"], df["count_detected"])[0, 1]
    mae = error.abs().mean()
    bias = error.mean()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"\nFotos avaliadas: {len(df)}")
    print(f"Correlação de Pearson: {pearson:.3f}")
    print(f"Erro médio absoluto (MAE): {mae:.1f} ovos por foto")
    print(f"Viés (detectado - técnico): {bias:+.1f} ovos por foto")
    print(f"Resultado por foto salvo em: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", help="uma foto para detectar ovos")
    parser.add_argument("--test", action="store_true", help="avalia nas fotos do CSV")
    parser.add_argument("--images", default="data/zenodo/ovitrap_sample_pics")
    parser.add_argument("--csv", default="data/zenodo/observed_egg_counts.csv")
    parser.add_argument("--output", default="results/autolabel_eval.csv")
    args = parser.parse_args()

    if args.test:
        run_test(args.images, args.csv, args.output)
    elif args.image:
        boxes = detect(args.image)
        print(f"Ovos encontrados: {len(boxes)}")
        for box in boxes:
            print(f"  x={box[0]} y={box[1]} largura={box[2]} altura={box[3]}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
