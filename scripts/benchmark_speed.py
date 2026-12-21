# benchmark_speed.py
# Compares inference speed: PyTorch model vs ONNX Runtime

import time
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
import onnxruntime as ort

device = torch.device("cpu")
NUM_RUNS = 100  # run predictions 100 times and average, for a stable measurement

# ============================================================
# Load PyTorch model
# ============================================================
pytorch_model = models.resnet18(weights=None)
pytorch_model.fc = nn.Linear(pytorch_model.fc.in_features, 2)
pytorch_model.load_state_dict(torch.load("models/resnet18_transfer.pth", map_location=device))
pytorch_model.eval()

# ============================================================
# Load ONNX model
# ============================================================
onnx_session = ort.InferenceSession("models/resnet18_defect.onnx")

# ============================================================
# Create one identical sample input for both (fair comparison)
# ============================================================
sample_input_torch = torch.randn(1, 3, 128, 128)
sample_input_numpy = sample_input_torch.numpy()

# ============================================================
# Warm-up runs (first run is always slower due to setup — don't count it)
# ============================================================
with torch.no_grad():
    pytorch_model(sample_input_torch)
onnx_session.run(None, {"input": sample_input_numpy})

# ============================================================
# Benchmark PyTorch
# ============================================================
start = time.time()
with torch.no_grad():
    for _ in range(NUM_RUNS):
        pytorch_model(sample_input_torch)
pytorch_total_time = time.time() - start
pytorch_avg_ms = (pytorch_total_time / NUM_RUNS) * 1000

# ============================================================
# Benchmark ONNX Runtime
# ============================================================
start = time.time()
for _ in range(NUM_RUNS):
    onnx_session.run(None, {"input": sample_input_numpy})
onnx_total_time = time.time() - start
onnx_avg_ms = (onnx_total_time / NUM_RUNS) * 1000

# ============================================================
# Results
# ============================================================
print(f"\n=== Inference Speed Benchmark (avg over {NUM_RUNS} runs, CPU) ===")
print(f"PyTorch:       {pytorch_avg_ms:.2f} ms/image")
print(f"ONNX Runtime:  {onnx_avg_ms:.2f} ms/image")

speedup = pytorch_avg_ms / onnx_avg_ms
print(f"\nONNX is {speedup:.2f}x faster than PyTorch on this machine.")
