"""Preditor de energia dos experimentos YOLOv8 (Parte 2).

Para cada fase (treino e inferência), compara três modelos que preveem
a energia da GPU a partir das características da execução:
  - regressão linear (referência simples);
  - Random Forest (caixa-preta, costuma acertar bem);
  - regressão simbólica com gplearn (procura uma fórmula legível).

Validação:
  - "configuração não vista": deixa uma configuração de fora por vez;
  - "modelo não visto": treina com dois modelos YOLO e prevê o terceiro.

O melhor modelo de cada fase (menor erro em "modelo não visto") é treinado
com todos os dados e salvo em results/yolo_energy_predictor.joblib.

Rode a partir da raiz do repositório:
    python src/predict_yolo_energy.py                  # avalia e salva
    python src/predict_yolo_energy.py --predict --model yolov8m --imgsz 1024 --batch 8
    python src/predict_yolo_energy.py --save-predictions --imgsz 800   # previsões às cegas
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from gplearn.genetic import SymbolicRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


INPUT_CSV = Path("results/yolo_experiments.csv")
METRICS_CSV = Path("results/yolo_predictor_metrics.csv")
PREDICTOR_FILE = Path("results/yolo_energy_predictor.joblib")

PHASES = ["train", "inference"]
PHASE_TITLES = {"train": "Treino", "inference": "Inferência"}

# Unidades escolhidas para os números ficarem de tamanho parecido (perto de 1).
# O gplearn sorteia constantes entre -1 e 1; se a energia e o trabalho tiverem
# escalas muito diferentes, ele não consegue montar uma fórmula boa.
FEATURES = ["work", "params_m", "batch"]
TARGET = "energy_kj"

# "work" = trabalho total da GPU (cálculo de ida, GFLOPs), em unidades de N TFLOP.
# Treino: 10 a 243 TFLOP -> em 200 TFLOP fica 0,05 a 1,2.
# Inferência: 2,6 a 61 TFLOP -> em 100 TFLOP fica 0,03 a 0,6.
WORK_UNIT_TFLOP = {"train": 200, "inference": 100}

# Valores usados nos experimentos (padrão da previsão): número de fotos.
DEFAULT_PHOTOS = {"train": 240, "inference": 300}
DEFAULT_EPOCHS = 5


def add_features(df):
    """Calcula as variáveis de entrada. Usada nos dados medidos e na previsão.

    Precisa das colunas: phase, params, gflops, num_images, batch.
    No treino, num_images já inclui as épocas (fotos × épocas), como o
    yolo_energy.py grava no CSV.
    """
    df = df.copy()
    # Trabalho total da GPU: cálculo por imagem × imagens processadas.
    df["total_tflop"] = df["gflops"] * df["num_images"] / 1000
    df["work"] = df["total_tflop"] / df["phase"].map(WORK_UNIT_TFLOP)
    df["params_m"] = df["params"] / 1e6
    return df


def load_data():
    df = pd.read_csv(INPUT_CSV)
    df = df[df["status"] == "ok"].copy()
    df = add_features(df)
    df[TARGET] = df["energy_j"] / 1000

    # Identificador da configuração: as repetições ficam sempre juntas.
    df["config"] = (
        df["model"] + "_" + df["imgsz"].astype(str) + "_b" + df["batch"].astype(str)
    )
    return df


def make_models():
    return {
        "Linear": make_pipeline(StandardScaler(), LinearRegression()),
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=42),
        "Simbólica": SymbolicRegressor(
            population_size=1000,
            generations=20,
            function_set=("add", "sub", "mul", "div"),
            parsimony_coefficient=0.01,  # penaliza fórmulas longas
            feature_names=FEATURES,
            random_state=42,
        ),
    }


def evaluate(df, phase, validation, groups):
    X = df[FEATURES].to_numpy()
    y = df[TARGET].to_numpy()

    rows = []
    for name, model in make_models().items():
        pred = cross_val_predict(model, X, y, groups=groups, cv=LeaveOneGroupOut())
        rows.append(
            {
                "phase": phase,
                "validation": validation,
                "model": name,
                "mae_j": mean_absolute_error(y, pred) * 1000,
                "mape_percent": mean_absolute_percentage_error(y, pred) * 100,
                "r2": r2_score(y, pred),
            }
        )
    return rows


def model_complexity(data):
    """Parâmetros e GFLOPs por imagem (em 640 px) de cada modelo YOLO medido."""
    table = data.groupby("model")[["params", "gflops", "imgsz"]].first()
    # Os GFLOPs crescem com a área da imagem: guardamos o valor em 640 px.
    table["gflops_640"] = table["gflops"] * (640 / table["imgsz"]) ** 2
    return table[["params", "gflops_640"]].to_dict("index")


def train_and_save():
    data = load_data()
    rows = []
    predictor = {
        "features": FEATURES,
        "work_unit_tflop": WORK_UNIT_TFLOP,
        "complexity": model_complexity(data),
        "phases": {},
    }

    for phase in PHASES:
        df = data[data["phase"] == phase].reset_index(drop=True)
        print(f"Fase {phase}: {len(df)} execuções, {df['config'].nunique()} configurações")

        phase_rows = evaluate(df, phase, "configuração não vista", df["config"])
        phase_rows += evaluate(df, phase, "modelo não visto", df["model"])
        rows += phase_rows

        # Melhor modelo = menor erro quando o modelo YOLO não foi visto.
        unseen = [r for r in phase_rows if r["validation"] == "modelo não visto"]
        best = min(unseen, key=lambda r: r["mape_percent"])
        model = make_models()[best["model"]]
        model.fit(df[FEATURES].to_numpy(), df[TARGET].to_numpy())

        predictor["phases"][phase] = {
            "name": best["model"],
            "model": model,
            "mape_percent": best["mape_percent"],
        }

    metrics = pd.DataFrame(rows).round(3)
    metrics.to_csv(METRICS_CSV, index=False)
    with pd.option_context("display.width", 200):
        print("\n" + metrics.to_string(index=False))
    print(f"\nMétricas salvas em {METRICS_CSV}")

    print("\nModelo escolhido por fase (menor erro em 'modelo não visto'):")
    for phase, info in predictor["phases"].items():
        line = f"  {phase}: {info['name']} (erro {info['mape_percent']:.1f}%)"
        if info["name"] == "Simbólica":
            unit = WORK_UNIT_TFLOP[phase]
            line += f" | fórmula ({TARGET}, work em {unit} TFLOP): {info['model']._program}"
        print(line)

    joblib.dump(predictor, PREDICTOR_FILE)
    print(f"\nPreditor salvo em {PREDICTOR_FILE}")


def measured_energy(model, imgsz, batch, phase, num_images, epochs):
    """Média medida da mesma configuração, se ela foi rodada; senão None."""
    if not INPUT_CSV.exists():
        return None
    df = pd.read_csv(INPUT_CSV)
    match = df[
        (df["status"] == "ok")
        & (df["model"] == model)
        & (df["imgsz"] == imgsz)
        & (df["batch"] == batch)
        & (df["phase"] == phase)
        & (df["num_images"] == num_images)
        & (df["epochs"] == epochs)
    ]
    return match["energy_j"].mean() if len(match) else None


def load_predictor():
    if not PREDICTOR_FILE.exists():
        print(f"Não achei {PREDICTOR_FILE}. Rode antes: python src/predict_yolo_energy.py")
        return None
    return joblib.load(PREDICTOR_FILE)


def gflops_at(predictor, model, imgsz):
    """GFLOPs por imagem: crescem com a área da imagem."""
    return predictor["complexity"][model]["gflops_640"] * (imgsz / 640) ** 2


def predict_energy(predictor, model, imgsz, batch, phase, photos, epochs):
    """Energia prevista (J) e número de imagens processadas de uma configuração."""
    # No treino cada foto passa uma vez por época.
    num_images = photos * epochs if phase == "train" else photos
    row = pd.DataFrame(
        [
            {
                "phase": phase,
                "params": predictor["complexity"][model]["params"],
                "gflops": gflops_at(predictor, model, imgsz),
                "num_images": num_images,
                "batch": batch,
            }
        ]
    )
    X = add_features(row)[predictor["features"]].to_numpy()
    energy_j = predictor["phases"][phase]["model"].predict(X)[0] * 1000
    return energy_j, num_images


def predict(args):
    predictor = load_predictor()
    if predictor is None:
        return
    complexity = predictor["complexity"]
    if args.model not in complexity:
        print(f"Modelo '{args.model}' desconhecido. Opções: {', '.join(complexity)}")
        return

    gflops = gflops_at(predictor, args.model, args.imgsz)
    print(
        f"Previsão para {args.model}, imagem {args.imgsz} px, batch {args.batch} "
        f"({gflops:.1f} GFLOPs por imagem)\n"
    )

    for phase in PHASES:
        photos = args.images or DEFAULT_PHOTOS[phase]
        energy_j, num_images = predict_energy(
            predictor, args.model, args.imgsz, args.batch, phase, photos, args.epochs
        )
        chosen = predictor["phases"][phase]

        detail = (
            f"{photos} fotos × {args.epochs} épocas = {num_images} imagens processadas"
            if phase == "train"
            else f"{photos} fotos"
        )
        print(f"{PHASE_TITLES[phase]} ({detail}) — modelo {chosen['name']}:")
        print(
            f"  previsto: {energy_j:8.0f} J  ({energy_j / num_images:.2f} J por imagem)"
        )

        real = measured_energy(
            args.model, args.imgsz, args.batch, phase, num_images, args.epochs
        )
        if real is not None:
            error = 100 * (energy_j - real) / real
            print(f"  medido:   {real:8.0f} J  (erro da previsão: {error:+.1f}%)")
        else:
            print("  medido:   (configuração não rodada nos experimentos)")
        print(f"  erro típico deste preditor: ~{chosen['mape_percent']:.0f}%\n")


def save_predictions(imgsz, batches, epochs):
    """Previsões "às cegas" de um tamanho de imagem ainda não medido.

    Salvas (e commitadas) antes de rodar o experimento, para depois comparar
    com o medido de forma honesta. Nunca sobrescreve um arquivo existente.
    """
    path = Path(f"results/yolo_predictions_{imgsz}px.csv")
    if path.exists():
        print(f"{path} já existe e não será sobrescrito (as previsões ficam congeladas).")
        return

    predictor = load_predictor()
    if predictor is None:
        return

    created = pd.Timestamp.now().isoformat(timespec="seconds")
    rows = []
    for phase in PHASES:
        chosen = predictor["phases"][phase]
        for model in predictor["complexity"]:
            for batch in batches:
                energy_j, num_images = predict_energy(
                    predictor, model, imgsz, batch, phase, DEFAULT_PHOTOS[phase], epochs
                )
                rows.append(
                    {
                        "phase": phase,
                        "model": model,
                        "imgsz": imgsz,
                        "batch": batch,
                        "epochs": epochs,
                        "num_images": num_images,
                        "gflops": round(gflops_at(predictor, model, imgsz), 2),
                        "predicted_energy_j": round(energy_j, 1),
                        "predicted_energy_per_image_j": round(energy_j / num_images, 3),
                        "predictor": chosen["name"],
                        "predictor_mape_percent": round(chosen["mape_percent"], 1),
                        "created_at": created,
                    }
                )

    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    print(table.drop(columns="created_at").to_string(index=False))
    print(f"\nPrevisões salvas em {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--predict", action="store_true", help="prever uma configuração")
    parser.add_argument("--model", default="yolov8m", help="yolov8n, yolov8s ou yolov8m")
    parser.add_argument("--imgsz", type=int, default=640, help="tamanho da imagem (px)")
    parser.add_argument("--batch", type=int, default=8, help="tamanho do lote")
    parser.add_argument(
        "--images",
        type=int,
        default=None,
        help="número de fotos (padrão: 240 no treino, 300 na inferência)",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="épocas de treino")
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="salva as previsões de todos os modelos e batches 4 e 8 para --imgsz",
    )
    args = parser.parse_args()

    if args.save_predictions:
        save_predictions(args.imgsz, batches=[4, 8], epochs=args.epochs)
    elif args.predict:
        predict(args)
    else:
        train_and_save()


if __name__ == "__main__":
    main()
