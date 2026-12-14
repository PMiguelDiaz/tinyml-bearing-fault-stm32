# TinyML-Based Predictive Maintenance on STM32

**A Comparative Study of Anomaly Detection Methods for Vibration Data**
M.S. Electrical & Computer Engineering capstone, University of Washington Tacoma, 2026
Advisor and committee chair: Prof. Morteza Nabavinejad · Committee member: Prof. Nafiul Siddique

---

This project compares four anomaly detectors for bearing-fault detection on the CWRU vibration
benchmark: Isolation Forest, One-Class SVM, a 1D convolutional autoencoder and a 1D CNN. The CNN,
after int8 quantization, is then deployed to an **STM32F446RE (Arm Cortex-M4F, 180 MHz)** on a
NUCLEO-F446RE board, using TensorFlow Lite Micro through ST's X-CUBE-AI toolchain. Every method
scores near the ceiling on CWRU, so the comparison that matters is **deployment cost**. The int8 CNN
is the only candidate that is both accurate and small enough for the microcontroller:

- 41.5 KB, compressed 9.7× from float
- 8.44 ms per inference
- about 176 mW active power on the MCU rail
- on 51 held-out test windows, the on-board int8 scores matched the desktop TFLite interpreter
  **exactly**, with **51/51 correct** classifications

![Final on-device run: active power, DWT latency and 51/51 validation](docs/images/final_run_active_latency_validation.png)

## Results

### Detection (held-out test set, CWRU 12 kHz drive-end, 0 HP)

| Method | F1 | ROC-AUC | PR-AUC | Model size | Deployed? |
|---|---|---|---|---|---|
| Isolation Forest (15 hand-crafted features) | 0.9977 | 1.000 | 1.000 | — | host only |
| One-Class SVM (15 hand-crafted features) | 0.9977 | 1.000 | 1.000 | — | host only |
| 1D conv autoencoder (raw window) | 1.000 | 1.000 | 1.000 | 1,971 KB | too large |
| 1D CNN, float32 (raw window) | 0.9995 | 1.000 | 1.000 | 402.7 KB | — |
| **1D CNN, int8 PTQ** | **0.9995** | **1.000** | — | **41.5 KB** | **✓ STM32F446RE** |

The CNN is evaluated on 90% of the fault windows, because 10% are folded into training for
calibration. The classical detectors and the autoencoder use a 50/50 validation/test split of
the faults, so the test-set sizes differ. The training script doesn't compute PR-AUC for the int8
model. Per-fault detection of the deployed CNN is 1.000 for
every class except B014 (0.014″ ball fault), which scores 0.991.
Raw metrics: [`results/`](results/).

### On-device (NUCLEO-F446RE @ 180 MHz)

| Metric | Value | How it was measured |
|---|---|---|
| Correctness | **51/51** windows. Int8 scores match the desktop interpreter exactly. TP 36 / TN 15 / FP 0 / FN 0 | 15 normal + 4 of each of the 9 fault types, taken from the CNN's test split and baked into Flash |
| Latency | **8.44 ms / inference** (1,519,754 cycles) → about 118 inferences/s | DWT cycle counter, average of 50 inferences after warm-up, built at `-O0` |
| Throughput (cross-check) | 60 inferences in 500 ms | `HAL_GetTick()` loop |
| Power, active | **≈176 mW** (53.9 mA @ 3.30 V) | INA219 in series with the MCU supply at JP6 (IDD), 128-sample averaging |
| Power, idle | ≈160 mW (49.0 mA @ 3.30 V) | same, CPU running but not inferring |
| Marginal energy per inference | ≈0.14 mJ | (176 − 160) mW × 8.44 ms |
| Model + AI runtime | **≈62 KB Flash** (60.8 KiB) / **≈12.6 KB RAM** | X-CUBE-AI *Analyze*: weights 28,260 B + runtime library 33,991 B; activation buffer 8,880 B + runtime 4,004 B |
| Full firmware | ≈131 KB Flash (127,240 B text + 3,872 B data) / ≈17.6 KB RAM (3,872 B data + 13,712 B bss), out of 512 KB / 128 KB | `arm-none-eabi-size` of the Week 7 build, including about 52 KB of embedded test windows. *Measured before the threshold logic and INA219 driver were added; the final build size wasn't recorded* |
| Decision threshold | raw int8 ≥ 27 | 99th percentile of the int8 scores on the training normals (`scripts/compute_threshold.py`) |

On the board, normal windows score 22–24 and faults score 40–126, which leaves a wide gap around
the threshold of 27. The closest fault is a B014 window at 40.

## What was interesting: the calibration-set bug

The first int8 model gave **F1 = 0.000 while ROC-AUC stayed at 1.000**. The model still *ranked*
every fault above every normal, but every score landed in a narrow band, roughly 0.59–0.62, right
at the decision threshold.

The cause was the post-training-quantization **representative dataset**, which contained only
normal windows. Fault windows produce much larger activations, so the converter calibrated its
activation ranges too narrowly and fault outputs saturated. Rebuilding the representative set
from 100 normal and 100 fault windows brought int8 F1 back to 0.9995, matching float exactly.

Two lessons came out of it. The calibration set has to cover the full range of inputs the model
will see in use, and ROC-AUC alone can hide a broken thresholded detector. (There was also a
separate int8 overflow when dequantizing, `y_q - zero_point`, which is fixed by widening to int32;
see `training/04_cnn_anomaly.py`.)

## Hardware setup

- **Board:** ST NUCLEO-F446RE. STM32F446RE: Cortex-M4F with FPU, 180 MHz, 512 KB Flash, 128 KB SRAM.
- **Console:** USART2 → ST-LINK virtual COM port, 115200 8-N-1, `printf` retargeted via `_write()`.
- **Power sensor:** INA219 breakout (0.1 Ω shunt) on **I2C1, PB8 = SCL / PB9 = SDA**, address 0x40.
  JP6 (IDD) is removed and VIN+/VIN− bridge its two pins, so only the MCU supply passes through the shunt.
- **Timing:** Cortex-M DWT cycle counter (`DWT->CYCCNT`) around `ai_run()`.

Full wiring table and driver constants: [`firmware/README.md`](firmware/README.md).

```
CWRU .mat ─► windowing (1024 / 512 stride) ─► train 1D CNN ─► int8 PTQ ─► cnn_int8.tflite (41.5 KB)
                                                                              │
                                                              X-CUBE-AI 10.2 (TFLM runtime) ─► STM32CubeIDE
                                                                              │
NUCLEO-F446RE:  int8 window (Flash) ─► TFLM inference ─► int8 score ≥ 27 ? ─► UART: NORMAL / ANOMALY
                       └── INA219 (I2C1) across JP6 measures MCU supply power; DWT counts cycles
```

## Reproducing

### 1. Training and evaluation (host)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python data/download_cwru.py                 # 10 .mat files → data/cwru_raw/ (not committed)

cd training
jupyter nbconvert --to notebook --execute 01_data_acquisition.ipynb --output 01_data_acquisition.ipynb
jupyter nbconvert --to notebook --execute 02_preprocessing.ipynb   --output 02_preprocessing.ipynb
cd ..                                        # notebooks use ../data; scripts run from the repo root

python training/03_classical_models.py       # Isolation Forest + One-Class SVM
python training/04_cnn_anomaly.py            # 1D CNN → models/cnn_int8.tflite
python training/05_autoencoder.py            # 1D conv autoencoder baseline
```

Notebook 02 produces `data/X_raw.npy` (2,605 × 1024), `data/y_labels.npy` and
`data/features.csv` (15 features per window). All splits use `random_state=42`.

### 2. Export the on-device test set

```bash
python scripts/export_test_data.py           # → embedded_export/test_data.h (+ desktop_reference.csv)
python scripts/compute_threshold.py          # prints  #define ANOMALY_THRESHOLD_INT8 <n>
```

Add the printed `#define` line to `test_data.h` and copy the header to `firmware/Core/Inc/`.
The header already in the repo is the exact one used for the reported run, with a threshold of 27.

### 3. Build and flash

The firmware isn't a ready-to-open CubeIDE project. You regenerate the STM32CubeMX project
(clock, USART2, I2C1 and X-CUBE-AI with the TFLite Micro runtime) and drop in the files from
`firmware/Core/`. The step-by-step guide is in [`firmware/README.md`](firmware/README.md).
After flashing, open the ST-LINK COM port at 115200 baud. The expected output is
[`docs/output_final_run.txt`](docs/output_final_run.txt).

## Repository layout

```
├── data/
│   └── download_cwru.py          # fetches the CWRU subset (dataset not redistributed)
├── training/
│   ├── 01_data_acquisition.ipynb # download + inspect raw signals
│   ├── 02_preprocessing.ipynb    # windowing, 15-feature extraction, save .npy/.csv
│   ├── 03_classical_models.py    # Isolation Forest, One-Class SVM (grid search on val F1)
│   ├── 04_cnn_anomaly.py         # 1D CNN, int8 PTQ, float-vs-int8 check
│   └── 05_autoencoder.py         # 1D conv autoencoder (normals only)
├── scripts/
│   ├── export_test_data.py       # 51 held-out windows → test_data.h + desktop reference
│   └── compute_threshold.py      # p99 of training-normal int8 scores → threshold
├── firmware/
│   ├── README.md                 # CubeMX regeneration, wiring, provenance, licensing
│   └── Core/{Inc,Src}/           # main.c, app_x-cube-ai.c, ina219.c/.h, test_data.h
├── models/README.md              # what the training scripts produce (binaries git-ignored)
├── results/                      # cnn_metrics.json, ae_metrics.json, classical_metrics.csv
├── docs/
│   ├── output_final_run.txt      # UART log of the final on-device run
│   └── images/                   # console screenshots
└── report/
    ├── Capstone_Final_Report_Paulo_Diaz_2026.pdf
    └── Capstone_Defense_Slides_Paulo_Diaz_2026.pdf
```

## Limitations

- **CWRU is an easy benchmark.** Its faults are seeded, run under a single load and give strong
  periodic signatures, so all four methods saturate. Near-perfect scores here say nothing about
  real, noisy field data. The robust contribution is the deployment-cost comparison, not the
  accuracy ranking.
- **Leakage from overlapping windows.** Windows overlap by 50% (stride 512), and the train,
  validation and test splits are made at the window level. Neighbouring windows from the same
  recording can land on both sides of a split and share samples, which can inflate scores. This
  affects every model here. The fix is to split by contiguous recording segment.
- **One dataset.** All results are on CWRU (12 kHz drive end, 0 HP). A harder second dataset,
  such as MAFAULDA, is future work.
- **Small on-device test.** The 51-window on-board run is a correctness smoke test, not a full
  evaluation.
- **The CNN isn't purely unsupervised.** It is a binary discriminator trained on normals plus a
  10% fault-calibration slice, unlike the autoencoder and classical methods, which see only
  normals in training.
- **Threshold tuned on clean data.** The wide gap between normal and fault scores on CWRU makes
  the threshold of 27 an easy choice. Noisy data would make it much more sensitive.
- **Power covers the MCU rail only, and timing used `-O0`.** The ST-LINK and other board
  components aren't included, and optimized builds weren't measured.

## Provenance note

The original working folders (CubeIDE workspace and Python project) were lost in a PC reset after
the project was finished. The code here was recovered from CubeIDE's local-history snapshots and
from the development logs, as described in `firmware/README.md`. The trained `.tflite` file wasn't
recoverable and is regenerated by `training/04_cnn_anomaly.py`. The metrics, screenshots and UART
log in `results/` and `docs/` are the originals.

## Report

- 📄 [Final report (PDF)](report/Capstone_Final_Report_Paulo_Diaz_2026.pdf)
- 🖥️ [Defense slides (PDF)](report/Capstone_Defense_Slides_Paulo_Diaz_2026.pdf)

## Author

**Paulo Miguel T. Diaz** · M.S. ECE, University of Washington Tacoma  
[LinkedIn](https://www.linkedin.com/in/pmigueldiaz/) · [GitHub](https://github.com/PMiguelDiaz)

## License

My code is released under the [MIT License](LICENSE). STMicroelectronics-generated portions of
`firmware/Core/Src/main.c` and `app_x-cube-ai.c` (everything outside the `USER CODE` blocks) keep
their original ST license headers. The X-CUBE-AI runtime isn't included (see `firmware/README.md`).
The CWRU dataset belongs to Case Western Reserve University and isn't redistributed.
`firmware/Core/Inc/test_data.h` contains 51 quantized windows derived from it, included so the
validation run can be reproduced.
