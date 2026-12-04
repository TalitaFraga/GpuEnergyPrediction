import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil


COLUMNS = [
    "timestamp",
    "power_w",
    "gpu_util_percent",
    "gpu_memory_used_mb",
    "gpu_temperature_c",
    "cpu_percent",
    "ram_used_mb",
    "process_memory_mb",
]


def to_float(value):
    # nvidia-smi devolve "[N/A]" quando a GPU não informa um valor.
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class HardwareMonitor:
    """Mede GPU, CPU e RAM numa thread separada.

    Uso:
        monitor = HardwareMonitor("logs/hw_log.csv")
        monitor.start()
        inicio = time.time()
        ...  # treino ou inferência
        fim = time.time()
        monitor.stop()
        print(monitor.summary(inicio, fim))
    """

    def __init__(self, output_file, interval=0.2, gpu_index=0):
        self.output_file = Path(output_file)
        self.interval = interval
        self.gpu_index = gpu_index

        self.samples = []
        self.gpu_source = None  # "pynvml", "nvidia-smi" ou None (sem GPU)
        self._nvml = None
        self._gpu_handle = None
        self._process = psutil.Process(os.getpid())
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread = None

    # ---------- escolha da fonte da GPU ----------

    def _setup_gpu(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self._gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            self._nvml = pynvml
            self.gpu_source = "pynvml"
            return
        except Exception:
            pass

        if shutil.which("nvidia-smi"):
            self.gpu_source = "nvidia-smi"
        else:
            self.gpu_source = None

    # ---------- leitura de uma amostra ----------

    def _read_gpu_pynvml(self):
        nvml, handle = self._nvml, self._gpu_handle

        def safe(read):
            try:
                return read()
            except nvml.NVMLError:
                return None

        return {
            "power_w": safe(lambda: nvml.nvmlDeviceGetPowerUsage(handle) / 1000),  # mW -> W
            "gpu_util_percent": safe(lambda: nvml.nvmlDeviceGetUtilizationRates(handle).gpu),
            "gpu_memory_used_mb": safe(lambda: nvml.nvmlDeviceGetMemoryInfo(handle).used / 1024 ** 2),
            "gpu_temperature_c": safe(
                lambda: nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU)
            ),
        }

    def _read_gpu_nvidia_smi(self):
        try:
            output = subprocess.check_output([
                "nvidia-smi",
                f"--id={self.gpu_index}",
                "--query-gpu=power.draw,utilization.gpu,memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
            ], stderr=subprocess.DEVNULL, timeout=2).decode("utf-8")
            values = [to_float(v.strip()) for v in output.strip().split(",")]
        except Exception:
            values = [None] * 4

        return dict(zip(
            ["power_w", "gpu_util_percent", "gpu_memory_used_mb", "gpu_temperature_c"],
            values,
        ))

    def _read_sample(self):
        sample = {"timestamp": time.time()}

        if self.gpu_source == "pynvml":
            sample.update(self._read_gpu_pynvml())
        elif self.gpu_source == "nvidia-smi":
            sample.update(self._read_gpu_nvidia_smi())
        else:
            sample.update({
                "power_w": None,
                "gpu_util_percent": None,
                "gpu_memory_used_mb": None,
                "gpu_temperature_c": None,
            })

        # cpu_percent(None) = uso médio de todos os núcleos desde a última chamada.
        sample["cpu_percent"] = psutil.cpu_percent(interval=None)
        sample["ram_used_mb"] = psutil.virtual_memory().used / 1024 ** 2
        sample["process_memory_mb"] = self._process.memory_info().rss / 1024 ** 2
        return sample

    def _run(self):
        next_time = time.time()
        while not self._stop_event.is_set():
            sample = self._read_sample()
            with self._lock:
                self.samples.append(sample)

            # Cadência fixa: o atraso de uma leitura não se acumula nas seguintes.
            next_time += self.interval
            self._stop_event.wait(max(0, next_time - time.time()))

    # ---------- métodos públicos ----------

    def start(self):
        if self._thread is not None:
            raise RuntimeError("O monitor já foi iniciado.")

        self._setup_gpu()
        psutil.cpu_percent(interval=None)  # a 1ª chamada só zera a contagem do psutil

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        if self._thread is None:
            return

        self._stop_event.set()
        self._thread.join()
        self._thread = None

        if self.gpu_source == "pynvml":
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(self.output_file, index=False)

    def to_dataframe(self):
        with self._lock:
            return pd.DataFrame(self.samples, columns=COLUMNS).astype(float)

    def summary(self, start, end):
        """Médias, máximos e energia (J) entre start e end (segundos de time.time())."""
        df = self.to_dataframe()
        window = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)]

        result = {
            "gpu_source": self.gpu_source,
            "duration_s": end - start,
            "num_samples": len(window),
        }

        for column in COLUMNS[1:]:
            values = window[column].dropna()
            result[f"avg_{column}"] = values.mean() if len(values) else None
            result[f"max_{column}"] = values.max() if len(values) else None

        result["energy_j"] = self._energy_trapezoid(df, start, end)
        return result

    @staticmethod
    def _energy_trapezoid(df, start, end):
        power = df[["timestamp", "power_w"]].dropna()
        if len(power) < 2:
            return None

        t = power["timestamp"].to_numpy()
        p = power["power_w"].to_numpy()

        # Pontos da janela: a borda inicial, as amostras de dentro e a borda final.
        inside = t[(t > start) & (t < end)]
        times = np.concatenate([[start], inside, [end]])

        # Potência nas bordas estimada pela reta entre as amostras vizinhas.
        powers = np.interp(times, t, p)

        # Regra do trapézio: soma de (P_esquerda + P_direita) / 2 × intervalo.
        return float(np.sum((powers[:-1] + powers[1:]) / 2 * np.diff(times)))


if __name__ == "__main__":
    # Demonstração: 1 s parado, 1 s com a CPU ocupada, 1 s parado.
    monitor = HardwareMonitor("logs/hardware_monitor_demo.csv")
    monitor.start()
    print(f"Fonte da GPU: {monitor.gpu_source or 'nenhuma (sem GPU NVIDIA)'}")

    time.sleep(1)
    start = time.time()
    while time.time() - start < 1:
        sum(i * i for i in range(10_000))
    end = time.time()
    time.sleep(1)

    monitor.stop()

    print(f"Amostras no total: {len(monitor.samples)}")
    print(f"Log salvo em: {monitor.output_file}")
    print("\nResumo só do trecho com a CPU ocupada:")
    for key, value in monitor.summary(start, end).items():
        print(f"  {key}: {round(value, 2) if isinstance(value, float) else value}")
