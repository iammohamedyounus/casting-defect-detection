# convert_to_onnx.py
# Converts the trained PyTorch ResNet18 model to ONNX format

import torch
import torch.nn as nn
from torchvision import models

device = torch.device("cpu")

# ============================================================
# Rebuild the same architecture used in training, then load weights
# ============================================================
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("models/resnet18_transfer.pth", map_location=device))
model.eval()

# ============================================================
# Create a dummy input matching your real input shape
# (batch_size=1, 3 color channels, 128x128 — same as training)
# ONNX needs a sample input to trace through the model and record its structure
# ============================================================
dummy_input = torch.randn(1, 3, 128, 128)

# ============================================================
# Export to ONNX
# ============================================================
torch.onnx.export(
    model,
    dummy_input,
    "models/resnet18_defect.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},  # allows variable batch sizes later
    opset_version=17,
)

print("Model successfully exported to models/resnet18_defect.onnx")
