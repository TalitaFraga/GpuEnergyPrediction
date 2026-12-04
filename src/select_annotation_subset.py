import argparse
import shutil
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="data/zenodo/ovitrap_sample_pics")
    parser.add_argument("--csv", default="data/zenodo/observed_egg_counts.csv")
    parser.add_argument("--output", default="data/annotation_subset")
    parser.add_argument("--list_file", default="results/annotation_subset.csv")
    parser.add_argument("--n", type=int, default=40, help="quantas fotos sortear")
    parser.add_argument("--max_eggs", type=int, default=10, help="máximo de ovos por foto")
    parser.add_argument("--seed", type=int, default=42, help="semente: mesmo valor = mesmo sorteio")
    args = parser.parse_args()

    output = Path(args.output)

    # Não mistura dois sorteios diferentes na mesma pasta.
    if output.exists() and any(output.iterdir()):
        print(f"A pasta {output} já tem arquivos. Apague-a ou use --output com outro nome.")
        return

    counts = pd.read_csv(args.csv)
    candidates = counts[counts["count_obs"] <= args.max_eggs]

    if len(candidates) < args.n:
        print(f"Só há {len(candidates)} fotos com até {args.max_eggs} ovos; não dá para sortear {args.n}.")
        return

    selected = (
        candidates.sample(n=args.n, random_state=args.seed)
        .sort_values("code")
        .reset_index(drop=True)
    )

    # As fotos se chamam <código>.JPEG; procuramos pelo nome sem depender da extensão.
    photos = {p.stem: p for p in Path(args.images).iterdir() if p.is_file()}

    output.mkdir(parents=True, exist_ok=True)
    for code in selected["code"]:
        shutil.copy2(photos[code], output / photos[code].name)

    Path(args.list_file).parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.list_file, index=False)

    print(f"Fotos com até {args.max_eggs} ovos: {len(candidates)}")
    print(f"Sorteadas (semente {args.seed}): {len(selected)}")
    print(f"Ovos a anotar (caixas): {selected['count_obs'].sum()}")
    print(f"Ovos por foto: mín {selected['count_obs'].min()}, "
          f"mediana {selected['count_obs'].median():.0f}, máx {selected['count_obs'].max()}")
    print(f"\nFotos copiadas para: {output}")
    print(f"Lista salva em: {args.list_file}")


if __name__ == "__main__":
    main()
