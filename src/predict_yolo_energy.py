"""Preditor de energia dos experimentos YOLOv8 (Parte 2).

Para cada fase (treino e inferência), compara três modelos que preveem
a energia da GPU a partir das características da execução:
  - regressão linear (referência simples);
  - Random Forest (caixa-preta, costuma acertar bem);
  - regressão simbólica com gplearn (procura uma fórmula legível).

Validação:
  - "configuração não vista": deixa uma configuração de fora por vez;
  - "modelo não visto": treina com dois modelos YOLO e prevê o terceiro.

Rode a partir da raiz do repositório:
    python src/predict_yolo_energy.py
"""

from pathlib import Path

import numpy as np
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

# Unidades escolhidas para os números ficarem de tamanho parecido (perto de 1).
# O gplearn sorteia constantes entre -1 e 1; se a energia e o trabalho tiverem
# escalas muito diferentes, ele não consegue montar uma fórmula boa.
FEATURES = ["work", "params_m", "batch"]
TARGET = "energy_kj"

# "work" = trabalho total da GPU, em unidades de N TFLOP, por fase.
# Treino: 52 a 1214 TFLOP -> em PFLOP (1000 TFLOP) fica 0,05 a 1,2.
# Inferência: 2,6 a 61 TFLOP -> em 100 TFLOP fica 0,03 a 0,6.
WORK_UNIT_TFLOP = {"train": 1000, "inference": 100}


def load_data():
    df = pd.read_csv(INPUT_CSV)
    df = df[df["status"] == "ok"].copy()

    # Trabalho total da GPU: cálculo por imagem × imagens × épocas.
    # Na inferência cada imagem passa uma vez só.
    passes = np.where(df["phase"] == "train", df["epochs"], 1)
    df["total_tflop"] = df["gflops"] * df["num_images"] * passes / 1000
    df["work"] = df["total_tflop"] / df["phase"].map(WORK_UNIT_TFLOP)
    df["params_m"] = df["params"] / 1e6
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


def final_formula(df):
    """Treina a regressão simbólica com todos os dados e devolve a fórmula."""
    model = make_models()["Simbólica"]
    model.fit(df[FEATURES].to_numpy(), df[TARGET].to_numpy())
    return str(model._program)


def main():
    data = load_data()
    rows = []
    formulas = {}

    for phase in ["train", "inference"]:
        df = data[data["phase"] == phase].reset_index(drop=True)
        print(f"Fase {phase}: {len(df)} execuções, {df['config'].nunique()} configurações")

        rows += evaluate(df, phase, "configuração não vista", df["config"])
        rows += evaluate(df, phase, "modelo não visto", df["model"])
        formulas[phase] = final_formula(df)

    metrics = pd.DataFrame(rows).round(3)
    metrics.to_csv(METRICS_CSV, index=False)

    with pd.option_context("display.width", 200):
        print("\n" + metrics.to_string(index=False))
    print(f"\nMétricas salvas em {METRICS_CSV}")

    print(f"\nFórmulas da regressão simbólica ({TARGET} em função de {FEATURES}):")
    for phase, formula in formulas.items():
        unit = WORK_UNIT_TFLOP[phase]
        print(f"  {phase} (work em unidades de {unit} TFLOP): {formula}")


if __name__ == "__main__":
    main()
