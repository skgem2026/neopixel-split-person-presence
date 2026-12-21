# Splitting Person-Presence Recognition Between an IoT Camera and an Edge Server

**Pattern Recognition course project, Team NeoPixel (project #6)**
Luck Phyo Oo · Shanmukh Kola

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25425374.svg)](https://doi.org/10.5281/zenodo.25425374)

A battery-powered IoT camera needs to know whether a person is in view, but it is too weak to run a large CNN, and
streaming every frame to a server costs bandwidth and energy. This project studies **split computing**: the first
layers of a compact CNN run on the camera, a learned and **quantized bottleneck** compresses the intermediate
features, and the remaining layers run on an edge server. We measure accuracy against bytes sent per frame, camera
compute and estimated latency, and compare with sending a JPEG of the frame and with two transfer-learning models.

**Kaggle notebook:** https://www.kaggle.com/code/shanmukhkola/neopixel-split-person-presence-recognition

## Results (first full run, 19 December 2026)

Test set: 6,000 balanced Wake Vision images. Full run on a Kaggle T4 GPU took about 50 minutes.

| Model or configuration | Test accuracy | Bytes per frame | Camera compute |
|---|---|---|---|
| NeoPixelCNN (from scratch, all on camera) | 73.2% | 0 | 14.0 M MACs |
| MobileNetV2 (ImageNet transfer learning) | 80.2% | – | – |
| ResNet-18 (ImageNet transfer learning) | 80.2% | – | – |
| Random forest on CNN features (best classical) | 73.2% | – | – |
| RBF SVM on HOG features (best on HOG) | 64.9% | – | – |
| Split after stage 3, 8 channels, 2 bits | 71.9% | 72 | 10.4 M MACs |
| Genetic-algorithm choice: stage 4, 2 channels, 1 bit | 72.8% | 9 | 14.0 M MACs |
| All on server: smallest JPEG within 1 point of NeoPixelCNN | – | 5,599 | 0 |

Search for the best split configuration (64 candidates, 30 runs per method): simulated annealing found the
brute-force optimum in 100% of runs (18.3 evaluations on average), hill climbing in 96.7% (20.0) and the genetic
algorithm in 93.3% (39.2).

## Research questions

1. **RQ1.** How accurately does a compact CNN trained from scratch detect people at 96×96, compared with ImageNet
   transfer-learning models (MobileNetV2, ResNet-18)?
2. **RQ2.** Where should the camera / server split be placed to minimize transmitted bytes while keeping accuracy
   within 1 percentage point of the unsplit model?
3. **RQ3.** How few bits per feature value are needed before accuracy drops, and how does the payload compare with a
   JPEG-compressed frame?
4. **RQ4.** Can a genetic algorithm find the best camera / server configuration with fewer evaluations than brute
   force, and is it more reliable than hill climbing and simulated annealing?

## Dataset

[Wake Vision](https://huggingface.co/datasets/Harvard-Edge/Wake-Vision) (Banbury et al., 2024,
[arXiv:2405.00892](https://arxiv.org/abs/2405.00892)): RGB photos from Open Images v7 labelled person / no person.
Labels are CC BY 4.0, images are Flickr photos under CC BY 2.0.

| Split | Images in Wake Vision | Used here |
|---|---|---|
| `train_quality` | 1,196,221 | 20,000 (balanced random subset) |
| `validation` | 18,582 | 4,000 (balanced) |
| `test` | 55,763 | 6,000 (balanced) |

The notebook streams the data from the Hugging Face Hub, so nothing has to be downloaded by hand. Images are
center-cropped and resized to 96×96.

## Method

```
 IoT camera                                         edge server
 ┌───────────────────────────────────────┐          ┌────────────────────────────────────────┐
 │ 96×96 frame → stem → stages 1..k       │          │ decoder (1×1 conv) → stages k+1..4     │
 │   → encoder (1×1 conv to 8 channels)   │ ──bits─▶ │   → global avg pool → person / no      │
 │   → sigmoid → b-bit quantization       │          │                                        │
 └───────────────────────────────────────┘          └────────────────────────────────────────┘
```

* **NeoPixelCNN:** a MobileNet-style CNN with a strided stem and four stages of depthwise-separable blocks
  (32 → 64 → 128 → 256 channels), about 0.14 M parameters and 14 M MACs per image.
* **Split models:** cut after stage 1, 2 or 3; 8-channel bottleneck; 8, 4 or 2 bits per value; trained with a
  straight-through estimator, starting from the trained NeoPixelCNN.
* **Baselines:** all on camera (whole CNN on the device), all on server (JPEG at qualities 5 to 95), and
  transfer learning with **MobileNetV2** and **ResNet-18** (ImageNet weights).
* **Classical pattern recognition:** HOG and CNN features → standardization → PCA (50) → KNN, Gaussian Naive Bayes,
  logistic regression, RBF SVM and random forest.
* **Optimization of the split configuration:** each configuration (split point, bottleneck channels, bits per value)
  is a 6-bit string; brute force, hill climbing, simulated annealing and a genetic algorithm (roulette selection,
  one-point crossover, bit-flip mutation, elitism) search for the best accuracy / payload / compute trade-off.
* **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrices, classification reports,
  training curves, ROC curves, Grad-CAM, error analysis, bytes per frame, camera MACs and estimated latency
  (BLE 250 kbit/s and Wi-Fi 10 Mbit/s links, ~100 MMAC/s camera).

## Repository layout

```
.
├── notebooks/
│   └── neopixel_split_person_presence.ipynb   # the full project: data → training → evaluation → figures
├── app/                                        # web front end (FastAPI back end + HTML/CSS/JS)
│   ├── main.py                                 # REST API and static file server
│   ├── service.py                              # camera side and edge-server side of the split model
│   ├── codec.py                                # binary wire format of the camera's message
│   ├── models.py                               # model classes (same as in the notebook)
│   └── static/                                 # index.html, style.css, app.js
├── tests/                                      # pytest tests for the codec and the API
├── scripts/fetch_outputs.sh                    # downloads trained weights from the Kaggle notebook
├── outputs/
│   ├── figures/                                # PNG figures saved by the notebook
│   ├── tables/                                 # CSV tables and classification reports
│   └── models/                                 # trained weights (*.pt, not committed)
├── docs/proposal.pdf                           # Phase 2 proposal
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

## How to run

### On Kaggle (recommended)

1. Create a new notebook and choose **File → Import Notebook**, then upload
   `notebooks/neopixel_split_person_presence.ipynb` (or import it from this GitHub repository).
2. In the right-hand panel set **Accelerator → GPU T4** and turn **Internet on**.
3. **Run all.** A full run takes about 50 minutes on a T4. Figures and tables appear in `/kaggle/working/outputs/`.

### Locally

```bash
git clone <this repository>
cd <repository folder>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/neopixel_split_person_presence.ipynb
```

A CUDA GPU is strongly recommended. To check that everything runs in a few minutes on a CPU, set the environment
variable `NEOPIXEL_SYNTHETIC=1` before starting Jupyter: the notebook then uses small generated images instead of
the dataset (results are meaningless; this is only a smoke test).

All settings (subset sizes, epochs, split points, bit widths, latency assumptions) are in the `CFG` dictionary in
the first code cell. Seeds are fixed for reproducibility.

### Web front end

The `app/` folder is a small web application that plays both sides of the split system:

- **Live demo**: upload a photo (or use the webcam), choose where to cut the network, and send the frame through
  the pipeline. The camera endpoint returns the exact bytes the IoT camera would transmit (header + bit-packed
  features); the browser posts those bytes unchanged to the edge-server endpoint, which decodes them and
  classifies the frame. The page shows payload size against a raw frame and a JPEG, estimated latency over BLE and
  Wi-Fi, the message in hex, and the prediction next to the unsplit NeoPixelCNN and MobileNetV2.
- **Results**: the tables and figures of the Kaggle run.
- **How it works**: a short explanation of split computing.

```bash
pip install -r requirements.txt
bash scripts/fetch_outputs.sh          # trained weights from Kaggle into outputs/models/ (see app/README.md)
uvicorn app.main:app --reload          # then open http://127.0.0.1:8000
pytest -q                              # 14 tests: codec round trip and API
```

API: `GET /api/configs`, `POST /api/camera/encode` (image + config key), `POST /api/server/infer?key=…`
(raw message bytes), `POST /api/reference`, `GET /api/results`. Details are in [app/README.md](app/README.md).

## Outputs

The `outputs/` folder holds the figures and tables of the Kaggle run from 19 December 2026, and
`notebooks/neopixel_split_person_presence_executed.ipynb` is that run with every cell output. Trained model weights
(`outputs/models/*.pt`) are not committed; the notebook recreates them. Only the ten best rows of the search fitness
landscape are included (`tables/search_fitness_landscape_top10.csv`); a new run writes all 64.

| File | Content |
|---|---|
| `figures/class_distribution.png`, `sample_images.png`, `augmented_batch.png` | Dataset description and augmentation |
| `figures/curves_<model>.png` | Training / validation loss and accuracy |
| `figures/confusion_<model>.png` | Test confusion matrices |
| `figures/roc_curves.png` | ROC curves of all unsplit models |
| `figures/split_accuracy_vs_bytes.png` | Main result: accuracy vs. bytes per frame for every split and the JPEG baseline |
| `figures/split_compute_vs_bytes.png` | Camera compute vs. payload per split point |
| `figures/classical_classifiers.png` | Classical classifiers on HOG and CNN features vs. the CNNs |
| `figures/search_fitness_landscape.png`, `search_convergence.png` | Fitness of all 64 split configurations; convergence of HC, SA and GA |
| `figures/confusion_GA_split.png` | Test confusion matrix of the GA-selected split model |
| `figures/gradcam.png` | Grad-CAM maps for NeoPixelCNN and MobileNetV2 |
| `figures/error_analysis.png` | Most confident false positives and false negatives |
| `tables/dataset_description.csv` | Images and class counts per set |
| `tables/model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC, parameters, MACs |
| `tables/split_results.csv` | Every split / baseline configuration with bytes, MACs, metrics and latency |
| `tables/classical_classifiers.csv` | Accuracy, F1, ROC-AUC of every classical classifier |
| `tables/search_fitness_landscape_top10.csv`, `search_algorithms.csv` | Fitness of the ten best configurations (a new run writes all 64); success rate and evaluations per search algorithm |
| `tables/classification_report_<model>.txt` | Per-class precision / recall / F1 (NeoPixelCNN, MobileNetV2, ResNet18, GA split) |

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite the Wake Vision dataset:

> C. Banbury et al., "Wake Vision: A Tailored Dataset and Benchmark Suite for TinyML Computer Vision
> Applications," arXiv:2405.00892, 2024.

## License

Code: [MIT](LICENSE). The Wake Vision data keeps its own licenses (labels CC BY 4.0, images CC BY 2.0).
