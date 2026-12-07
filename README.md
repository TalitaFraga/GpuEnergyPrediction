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
RAM no treino e na inferência.

Grade: 3 modelos × imagem 640, 800 e 1024 px × lote (batch) 4 e 8 × 2 repetições, nas duas fases:
72 execuções. O treino usa 240 fotos por 5 épocas (1200 imagens processadas); a inferência, 300 fotos.
As imagens de 800 px foram medidas depois, como **teste às cegas** do preditor: as previsões foram salvas em
`results/yolo_predictions_800px.csv` (e commitadas) antes de rodar esses experimentos.
Resultados em `results/yolo_experiments.csv` (uma linha por execução) e um log de hardware por execução em
`logs/yolo/`.

Notebook: [`notebooks/yolo_experiments.ipynb`](notebooks/yolo_experiments.ipynb).

| Script | O que faz |
|---|---|
| `src/explore_ovitrap.py` | resumo das fotos e das contagens de ovos |
| `src/autolabel.py` | detector de ovos com OpenCV (visão computacional clássica, sem aprendizado profundo) |
| `src/make_labels.py` | gera os rótulos YOLO com o `autolabel.py` e divide 240 fotos para treino e 60 para validação (semente 42) |
| `src/prepare_ovitrap.py` | monta o dataset na estrutura do YOLO e cria o `ovitrap.yaml` |
| `src/hardware_monitor.py` | mede GPU, CPU e RAM numa thread e calcula a energia pela regra do trapézio |
| `src/yolo_energy.py` | experimentos de treino e inferência com YOLOv8 → `results/yolo_experiments.csv` e `results/yolo_detections.csv` |
| `src/plot_yolo.py` | tabela-resumo por configuração, qualidade da contagem e gráficos em `results/figures/` |
| `src/predict_yolo_energy.py` | preditor de energia (Linear, Random Forest e regressão simbólica) e previsão de configurações novas |
| `src/blind_test_yolo.py` | compara as previsões às cegas com a energia medida em 800 px → `results/yolo_blind_test.csv` e gráfico |

Fluxo (a análise roda no computador local; só os experimentos precisam da GPU):

```bash
python src/yolo_energy.py                  # experimentos (Colab, GPU); --imgsz 800 roda só a ampliação
python src/plot_yolo.py                    # resumo, qualidade da contagem e gráficos
python src/predict_yolo_energy.py          # avalia os preditores e salva o melhor de cada fase
python src/predict_yolo_energy.py --predict --model yolov8s --imgsz 800 --batch 8
python src/predict_yolo_energy.py --save-predictions --imgsz 800   # previsões às cegas (nunca sobrescreve)
python src/blind_test_yolo.py              # previsto × medido nas imagens de 800 px
```

No modo `--predict` também dá para mudar `--images` (número de fotos) e `--epochs`.

### Principais resultados

- **Treino:** de 961 J (YOLOv8n, 640 px, batch 8) a 6372 J (YOLOv8m, 1024 px, batch 4). Imagens de 1024 px
  custam de 1,8× a 2,5× mais que as de 640 px. O batch 8 gastou menos energia que o batch 4 nos 9 casos.
- **Inferência:** de 217 J a 1241 J (0,72 a 4,14 J por foto). O batch 8 gastou mais que o batch 4 em 8 de 9
  casos: a inferência é limitada pela CPU, que decodifica as fotos grandes (1536 × 2048 px).
- **Repetibilidade:** o coeficiente de variação entre repetições ficou abaixo de 5% em 29 de 36
  configurações (máximo de 13,6%).
- **Qualidade da contagem** (60 fotos de validação): o erro médio cai com a resolução: 13,4 a 15,2 ovos por
  foto em 640 px, 12,5 a 14,6 em 800 px e 11,4 a 12,5 em 1024 px. O YOLOv8m gasta cerca de 2× mais energia que o
  YOLOv8s (e 3× mais que o YOLOv8n) para ganhar menos de 1 ovo de precisão. Os modelos contam para menos em
  17 de 18 configurações.
- **Teste às cegas (800 px):** o preditor treinado só com 640 e 1024 px errou em média **9,4%** nas 12
  configurações novas (treino 14,1%, inferência 4,7%), em linha com o erro estimado pela validação cruzada.
  O maior erro foi no YOLOv8n com batch 4 no treino (−28%).
- **Preditor de energia (18 configurações):** o melhor de cada fase foi escolhido pelo erro ao prever um modelo
  YOLO que ficou de fora do treino. A regressão linear venceu nas duas fases: erro médio de 14,3% no treino e
  8,5% na inferência. Ela usa o batch, que no treino reduz a energia e na inferência aumenta. Com só 12
  configurações a regressão simbólica tinha vencido no treino, mas a vantagem não se manteve com mais dados.
  O Random Forest não consegue prever um modelo maior do que os que viu (erro de 22% a 27%).
- **Fórmula simples (regressão simbólica, só com o trabalho em TFLOP):** treino ≈ 826 J + 21,5 J por TFLOP;
  inferência ≈ 260 J + 12,6 J por TFLOP. A fórmula se manteve estável com os dados de 800 px. Por TFLOP, o
  treino gasta cerca de 1,7× mais energia que a inferência, por causa do cálculo de volta (*backpropagation*).

### Limitações

- A energia medida é só a da GPU; CPU e RAM são registradas como uso (%, MB), não em joules.
- Base pequena: 18 configurações por fase, 2 repetições, apenas 5 épocas de treino.
- Os rótulos são pseudorrótulos (ver abaixo), então a qualidade da contagem é aproximada.
- O resultado da regressão simbólica depende da semente aleatória (`random_state=42`), e a fórmula simples
  ignora o batch.
- O teste às cegas avalia o preditor treinado só com 640 e 1024 px; o preditor atual já viu os dados de 800 px.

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
