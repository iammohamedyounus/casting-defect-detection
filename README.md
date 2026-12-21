# Casting Defect Detection System

An end-to-end computer vision system that automatically classifies casting parts as **defective** or **okay** from images — simulating an automated visual quality-control (QC) system used in manufacturing lines.

## Why this project

Manufacturing and automotive production lines rely heavily on visual quality inspection. This project explores how a deep learning model can automate that inspection step, from training through to a deployable, real-time-capable API.

## Results

| Model | Test Accuracy |
|---|---|
| Baseline CNN (from scratch) | 94.97% |
| ResNet18 (transfer learning) | **98.74%** |

**Detailed metrics (ResNet18, defective class):**
- Precision: 99.78%
- Recall: 98.23%
- Confusion matrix: 445 correctly detected defects, 8 missed, 1 false alarm (out of 715 test images)

**Inference speed (CPU):**
| Runtime | Speed |
|---|---|
| PyTorch | 23.25 ms/image |
| ONNX Runtime | **8.71 ms/image (2.67x faster)** |

## Tech stack

- **PyTorch** — model training (baseline CNN + ResNet18 transfer learning)
- **scikit-learn** — evaluation metrics (precision, recall, confusion matrix)
- **ONNX Runtime** — optimized inference
- **FastAPI** — backend API serving the model
- **HTML/JS** — simple frontend for live demo

## Dataset

[Real-life Industrial Dataset of Casting Product](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) — submersible pump impeller casting images, labeled as defective (`def_front`) or okay (`ok_front`).

## Project structure

```
├── scripts/
│   ├── train_baseline.py          # Baseline CNN training
│   ├── train_transfer_learning.py # ResNet18 transfer learning
│   ├── evaluate_metrics.py        # Precision/recall/confusion matrix
│   ├── convert_to_onnx.py         # PyTorch → ONNX conversion
│   └── benchmark_speed.py         # PyTorch vs ONNX speed comparison
├── models/
│   ├── resnet18_transfer.pth
│   └── resnet18_defect.onnx
├── static/
│   └── index.html                 # Upload frontend
├── app.py                         # FastAPI server
├── requirements.txt
└── README.md
```

## How to run

1. Clone this repo and install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Download the [dataset](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) and unzip it so that these folders exist in the project root:
   ```
   casting_data/casting_data/train
   casting_data/casting_data/test
   ```
3. Train the model (saved to `models/`):
   ```
   python scripts/train_transfer_learning.py
   ```
4. Start the server:
   ```
   uvicorn app:app --reload
   ```
5. Open `http://127.0.0.1:8000` and upload a casting image to get a prediction and heatmap.

## Future improvements

- Deploy on an edge device (e.g. Raspberry Pi / Jetson Nano) to test real-world inference constraints
- Expand to multi-class defect types instead of binary classification

## What I learned

Building this project took me from having zero deployment experience to understanding the full lifecycle of a computer vision system: data preparation, model training, transfer learning, proper evaluation metrics (not just accuracy), API deployment, and inference optimization with ONNX Runtime.

## Future improvements

- Deploy on an edge device (e.g. Raspberry Pi / Jetson Nano) to test real-world inference constraints
- Expand to multi-class defect types instead of binary classification

![Defective prediction with Grad-CAM heatmap](demo_screenshot.png)
![OK prediction with Grad-CAM heatmap](demo_screenshot1.png)
