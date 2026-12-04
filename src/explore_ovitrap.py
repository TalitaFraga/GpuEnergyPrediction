import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def list_images(folder):
    # O nome do arquivo sem extensão é o código da armadilha (ex.: "2-CE-1").
    return sorted(
        p for p in Path(folder).iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )


def image_resolutions(images):
    sizes = Counter()
    for path in images:
        # Image.open lê só o cabeçalho; os pixels não são carregados.
        with Image.open(path) as img:
            sizes[img.size] += 1
    return sizes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="data/zenodo/ovitrap_sample_pics")
    parser.add_argument("--csv", default="data/zenodo/observed_egg_counts.csv")
    args = parser.parse_args()

    images = list_images(args.images)
    counts = pd.read_csv(args.csv)

    # 1. Quantidade de imagens
    print(f"Imagens encontradas: {len(images)}")

    # 2. Resolução (largura x altura)
    print("\nResolução (largura x altura): quantidade")
    for (width, height), n in image_resolutions(images).most_common():
        print(f"  {width} x {height}: {n}")

    # 3. Correspondência entre o CSV e as fotos
    photo_codes = {p.stem for p in images}
    csv_codes = set(counts["code"])

    without_photo = sorted(csv_codes - photo_codes)
    without_count = sorted(photo_codes - csv_codes)
    duplicated = sorted(counts.loc[counts["code"].duplicated(), "code"].unique())

    print(f"\nLinhas no CSV: {len(counts)}")
    print(f"Códigos do CSV sem foto: {len(without_photo)} {without_photo[:10]}")
    print(f"Fotos sem linha no CSV: {len(without_count)} {without_count[:10]}")
    print(f"Códigos repetidos no CSV: {len(duplicated)} {duplicated[:10]}")

    # 4. Distribuição da contagem de ovos
    eggs = counts["count_obs"]
    print("\nContagem de ovos por foto:")
    print(f"  mínimo:  {eggs.min()}")
    print(f"  mediana: {eggs.median():.1f}")
    print(f"  média:   {eggs.mean():.1f}")
    print(f"  máximo:  {eggs.max()}")
    print(f"  total:   {eggs.sum()}")
    print(f"  fotos com zero ovos: {(eggs == 0).sum()}")


if __name__ == "__main__":
    main()
