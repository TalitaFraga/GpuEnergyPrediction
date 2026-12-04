# GpuEnergyPrediction

Medição e previsão do consumo de energia de modelos de aprendizado de máquina no treino e na inferência.

Projeto de Iniciação Científica do grupo ARGO (CESAR School). A ideia é medir a energia real gasta pela GPU,
montar uma base de dados com essas medições e treinar um modelo que prevê a energia a partir de características
da execução (modelo, tamanho do lote, resolução da imagem, FLOPs etc.).

Os experimentos rodam no **Google Colab com GPU NVIDIA Tesla T4**. A potência é lida do driver da GPU
(`nvidia-smi` / NVML) em intervalos de ~0,2 s.

## Estrutura

```
src/                  código
notebooks/            notebooks para rodar no Colab
results/              resultados (CSVs, modelo treinado, gráficos)
logs/                 log de hardware de cada execução
ovitrap_labels/       rótulos YOLO das fotos de ovitrampas e divisão treino/validação
requirements.txt      bibliotecas usadas
```

## Parte 1: CNNs no CIFAR-10 (treino)

ResNet-18, ResNet-50, MobileNetV2 e VGG-11 treinadas por 1 época em 2000 imagens do CIFAR-10, variando o
tamanho do lote (8, 16, 32, 64) e da imagem (32, 64, 128 px), com 3 repetições: 144 execuções.

Notebook: [`notebooks/colab_experiments.ipynb`](notebooks/colab_experiments.ipynb).

| Script | O que faz |
|---|---|
| `src/run_experiments.py` | percorre a grade de configurações e chama o treino de cada uma |
| `src/train_with_logger.py` | treina uma CNN e registra a GPU durante o treino |
| `src/analyze_logs.py` | resume os logs e calcula a energia (potência média × tempo) → `results/log_summary.csv` |
| `src/plot_results.py` | gráficos em `results/figures/` |
| `src/train_model.py` | modelo que prevê a energia (Regressão Linear e Random Forest, validação por grupos) |

## Parte 2: YOLOv8 em fotos de ovitrampas (treino e inferência)

Detecção de ovos de *Aedes aegypti* em fotos de palhetas de ovitrampas com YOLOv8 n, s e m, medindo GPU, CPU e
RAM no treino e na inferência. Em andamento.

Notebook: [`notebooks/yolo_experiments.ipynb`](notebooks/yolo_experiments.ipynb).

| Script | O que faz |
|---|---|
| `src/explore_ovitrap.py` | resumo das fotos e das contagens de ovos |
| `src/autolabel.py` | detector de ovos com OpenCV (visão computacional clássica, sem aprendizado profundo) |
| `src/make_labels.py` | gera os rótulos YOLO com o `autolabel.py` e divide 240 fotos para treino e 60 para validação (semente 42) |
| `src/prepare_ovitrap.py` | monta o dataset na estrutura do YOLO e cria o `ovitrap.yaml` |
| `src/hardware_monitor.py` | mede GPU, CPU e RAM numa thread e calcula a energia pela regra do trapézio |
| `src/yolo_energy.py` | experimentos de treino e inferência com YOLOv8 (em construção) |

**Sobre os rótulos:** o conjunto de dados traz apenas a contagem de ovos por foto, sem a posição de cada ovo.
Os rótulos usados para treinar o YOLO são **pseudorrótulos** gerados automaticamente pelo `autolabel.py`, que
contam de forma aproximada (correlação de Pearson de 0,55 com a contagem do técnico; ver
`results/autolabel_eval.csv`). O objetivo desta parte é medir energia, não obter um detector preciso.

## Dados

- **CIFAR-10:** baixado automaticamente pelo `torchvision`.
- **Fotos de ovitrampas:** Andreo, V.; Rodriguez Gonzalez, C.; Guzman, C.; Hamesse, C. (2022).
  *Sample dataset: ovitrap sticks pictures and observed egg count* (versão 1.0.0). Zenodo.
  [doi:10.5281/zenodo.6962536](https://doi.org/10.5281/zenodo.6962536). Licença CC BY 4.0.
  São 300 fotos de Córdoba (Argentina) com a contagem de ovos feita por um técnico. Os dados não ficam no
  repositório: o notebook os baixa do Zenodo.
