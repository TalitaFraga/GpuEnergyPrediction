import argparse
import csv
import gc
import itertools
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params

from hardware_monitor import HardwareMonitor


MODELS = ["yolov8n", "yolov8s", "yolov8m"]
IMAGE_SIZES = [640, 1024]
BATCH_SIZES = [4, 8]
REPETITIONS = 2
EPOCHS = 5

RUNS_DIR = Path("runs_energy")  # pesos treinados (local; não vai para o Git)

COLUMNS = [
    "timestamp", "model", "phase", "imgsz", "batch", "repetition", "epochs",
    "params", "gflops", "num_images",
    "duration_s", "avg_power_w", "energy_j", "energy_per_image_j",
    "avg_gpu_util_percent", "max_gpu_memory_used_mb",
    "avg_gpu_temperature_c", "max_gpu_temperature_c",
    "avg_cpu_percent", "max_cpu_percent", "max_ram_used_mb", "max_process_memory_mb",
    "num_samples", "gpu_name", "torch_version", "ultralytics_version",
    "status", "error", "log_file",
]


# ---------- CSV de resultados ----------

def append_row(path, row):
    # Grava na hora: se o Colab cair, as linhas anteriores já estão salvas.
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def already_done(path, model, phase, imgsz, batch, repetition, epochs):
    if not path.exists():
        return False
    df = pd.read_csv(path)
    done = df[
        (df["model"] == model) & (df["phase"] == phase) & (df["imgsz"] == imgsz)
        & (df["batch"] == batch) & (df["repetition"] == repetition)
        & (df["epochs"] == epochs) & (df["status"] == "ok")
    ]
    return len(done) > 0


# ---------- medição ----------

def measure(monitor, windows):
    """Junta várias janelas de tempo (ex.: uma por época) num só resumo."""
    df = monitor.to_dataframe()

    inside = pd.Series(False, index=df.index)
    for start, end in windows:
        inside |= df["timestamp"].between(start, end)
    samples = df[inside]

    duration = sum(end - start for start, end in windows)

    # Energia = soma da integral (trapézio) de cada janela.
    energies = [monitor.summary(start, end)["energy_j"] for start, end in windows]
    energy = None if any(e is None for e in energies) else sum(energies)

    def stat(column, how):
        values = samples[column].dropna()
        if not len(values):
            return None
        return values.mean() if how == "mean" else values.max()

    return {
        "duration_s": duration,
        "energy_j": energy,
        "avg_power_w": energy / duration if energy is not None and duration > 0 else None,
        "avg_gpu_util_percent": stat("gpu_util_percent", "mean"),
        "max_gpu_memory_used_mb": stat("gpu_memory_used_mb", "max"),
        "avg_gpu_temperature_c": stat("gpu_temperature_c", "mean"),
        "max_gpu_temperature_c": stat("gpu_temperature_c", "max"),
        "avg_cpu_percent": stat("cpu_percent", "mean"),
        "max_cpu_percent": stat("cpu_percent", "max"),
        "max_ram_used_mb": stat("ram_used_mb", "max"),
        "max_process_memory_mb": stat("process_memory_mb", "max"),
        "num_samples": len(samples),
    }


def model_complexity(weights, imgsz):
    model = YOLO(weights).model
    # GFLOPs de UMA imagem no tamanho usado (dobrar o lado ~quadruplica os FLOPs).
    return get_num_params(model), get_flops(model, imgsz)


def free_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------- fase 1: treino ----------

def train_phase(model_name, imgsz, batch, repetition, epochs, args, base_row):
    run_name = f"{model_name}_img{imgsz}_b{batch}_r{repetition}_e{epochs}"
    log_file = args.output_dir / "logs" / "yolo" / f"{run_name}_train.csv"
    row = {**base_row, "phase": "train", "log_file": str(log_file)}

    # Uma janela por época: só o laço de treino (sem validação nem salvamento).
    windows = []

    def on_epoch_start(trainer):
        windows.append([time.time(), None])

    def on_epoch_end(trainer):
        windows[-1][1] = time.time()

    model = YOLO(f"{model_name}.pt")  # pesos pré-treinados no COCO
    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_train_epoch_end", on_epoch_end)

    monitor = HardwareMonitor(log_file)
    monitor.start()
    try:
        model.train(
            data=args.data,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            val=False,
            plots=False,
            cache="ram",
            seed=42,
            project=str(RUNS_DIR.resolve()),
            name=run_name,
            exist_ok=True,
            verbose=False,
        )
    except Exception as e:
        monitor.stop()
        return {**row, "status": "falha", "error": f"{type(e).__name__}: {str(e)[:200]}"}, None
    monitor.stop()

    trainer = model.trainer

    # A Ultralytics reduz o batch sozinha se faltar memória: isso conta como falha.
    if trainer.batch_size != batch:
        return {**row, "status": "falha",
                "error": f"OOM: Ultralytics reduziu o batch de {batch} para {trainer.batch_size}"}, None

    completed = [(s, e) for s, e in windows if e is not None]
    if len(completed) != epochs:
        return {**row, "status": "falha",
                "error": f"{len(completed)} de {epochs} épocas medidas"}, None

    weights = Path(trainer.last)
    params, gflops = model_complexity(weights, imgsz)
    num_images = len(trainer.train_loader.dataset) * epochs

    result = measure(monitor, completed)
    energy = result["energy_j"]

    row.update(result)
    row.update({
        "params": params,
        "gflops": gflops,
        "num_images": num_images,
        "energy_per_image_j": energy / num_images if energy is not None else None,
        "status": "ok",
        "error": "",
    })
    return row, weights


# ---------- execução da grade ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ovitrap/ovitrap.yaml")
    parser.add_argument("--output_dir", default=".",
                        help="onde gravar results/ e logs/ (no Colab, uma pasta do Drive)")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--quick", action="store_true", help="teste rápido: yolov8n, 640, batch 8, 1 época")
    args = parser.parse_args()
    args.output_dir = Path(args.output_dir)

    models, image_sizes, batch_sizes, repetitions = MODELS, IMAGE_SIZES, BATCH_SIZES, REPETITIONS
    if args.quick:
        models, image_sizes, batch_sizes, repetitions = ["yolov8n"], [640], [8], 1
        args.epochs = 1

    results_csv = args.output_dir / "results" / "yolo_experiments.csv"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    configs = list(itertools.product(models, image_sizes, batch_sizes, range(1, repetitions + 1)))
    failures = []

    for i, (model_name, imgsz, batch, repetition) in enumerate(configs, start=1):
        label = f"[{i}/{len(configs)}] {model_name} | imgsz={imgsz} | batch={batch} | repetição {repetition}"

        if already_done(results_csv, model_name, "train", imgsz, batch, repetition, args.epochs):
            print(f"{label}: já feito, pulando.")
            continue

        print(f"\n{label}: treino ({args.epochs} épocas)")

        base_row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model": model_name,
            "imgsz": imgsz,
            "batch": batch,
            "repetition": repetition,
            "epochs": args.epochs,
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "ultralytics_version": ultralytics.__version__,
        }

        row, weights = train_phase(model_name, imgsz, batch, repetition, args.epochs, args, base_row)
        append_row(results_csv, row)

        if row["status"] == "ok":
            print(f"  ok: {row['duration_s']:.1f} s, "
                  f"{row['energy_j'] or 0:.0f} J, {row['avg_power_w'] or 0:.1f} W")
        else:
            print(f"  FALHA: {row['error']}")
            failures.append(label)

        free_gpu_memory()

    print(f"\nResultados em: {results_csv}")
    if failures:
        print(f"Falharam ({len(failures)}):")
        for label in failures:
            print(f"  {label}")


if __name__ == "__main__":
    main()
