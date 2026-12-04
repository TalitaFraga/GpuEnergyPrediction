import argparse
import shutil
from pathlib import Path


SPLITS = ["train", "val"]
CLASS_NAMES = ["ovo"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def write_yaml(output):
    # O Ultralytics resolve caminhos relativos a partir de uma pasta própria dele,
    # então "path" precisa ser absoluto. Por isso o yaml é gerado em cada máquina.
    lines = [
        f"path: {output.resolve()}",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]
    lines += [f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)]

    yaml_path = output / "ovitrap.yaml"
    yaml_path.write_text("\n".join(lines) + "\n")
    return yaml_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", help="pasta com as fotos originais (ex.: data/zenodo/ovitrap_sample_pics)")
    parser.add_argument("--labels", default="ovitrap_labels/labels")
    parser.add_argument("--output", default="data/ovitrap")
    args = parser.parse_args()

    labels_dir = Path(args.labels)
    output = Path(args.output)

    # Não mistura com um dataset preparado antes.
    if (output / "images").exists() and any((output / "images").rglob("*")):
        print(f"A pasta {output / 'images'} já tem arquivos. Apague-a ou use --output com outro nome.")
        return

    photos = {
        p.stem: p for p in Path(args.images).iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    }

    # Confere tudo antes de copiar: cada rótulo precisa de uma foto com o mesmo nome.
    pairs = {split: [] for split in SPLITS}
    missing = []
    for split in SPLITS:
        for label in sorted((labels_dir / split).glob("*.txt")):
            if label.stem in photos:
                pairs[split].append((photos[label.stem], label))
            else:
                missing.append(f"{split}/{label.stem}")

    if missing:
        print(f"{len(missing)} rótulos sem foto correspondente: {missing[:10]}")
        print("Nada foi copiado.")
        return

    for split in SPLITS:
        images_out = output / "images" / split
        labels_out = output / "labels" / split
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)

        for photo, label in pairs[split]:
            shutil.copy2(photo, images_out / photo.name)
            shutil.copy2(label, labels_out / label.name)

        print(f"{split}: {len(pairs[split])} fotos + rótulos")

    yaml_path = write_yaml(output)
    print(f"\nDataset pronto em: {output}")
    print(f"Arquivo de configuração: {yaml_path}")


if __name__ == "__main__":
    main()
