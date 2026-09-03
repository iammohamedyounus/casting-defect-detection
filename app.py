# app.py
# FastAPI service for casting defect detection — with Grad-CAM explainability
# Run with: uvicorn app:app --reload
# Then open: http://127.0.0.1:8000

import base64
import io

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import models, transforms

from gradcam import GradCAM, overlay_heatmap_on_image

# ============================================================
# Load the model once, when the server starts (not per-request)
# ============================================================
device = torch.device("cpu")

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

try:
    model.load_state_dict(torch.load("models/resnet18_transfer.pth", map_location=device))
except FileNotFoundError:
    raise RuntimeError(
        "Model file not found at models/resnet18_transfer.pth. "
        "Run scripts/train_transfer_learning.py first to generate it."
    )

model = model.to(device)
model.eval()

class_names = ["def_front", "ok_front"]  # must match the order from training

# Grad-CAM looks at the last convolutional block of ResNet18 (layer4),
# since that's where the most class-specific spatial features live
gradcam = GradCAM(model, target_layer=model.layer4[-1])

# Same preprocessing as training — this MUST match exactly, or predictions will be wrong
IMAGE_SIZE = 128
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
])

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg"}
MAX_FILE_SIZE_MB = 10

# ============================================================
# Create the FastAPI app
# ============================================================
app = FastAPI(title="Casting Defect Detection API")


def validate_upload(file: UploadFile, contents: bytes):
    """Basic input validation — reject bad requests early with clear error messages."""
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Please upload a JPEG or PNG image.",
        )
    if len(contents) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size is {MAX_FILE_SIZE_MB}MB.",
        )


def run_prediction(image: Image.Image):
    """Shared prediction logic used by both endpoints."""
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        predicted_idx = torch.argmax(probabilities).item()

    return input_tensor, predicted_idx, probabilities


@app.get("/")
def root():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    validate_upload(file, contents)

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded file as an image.")

    _, predicted_idx, probabilities = run_prediction(image)

    return {
        "prediction": class_names[predicted_idx],
        "confidence": round(probabilities[predicted_idx].item(), 4),
        "def_front_probability": round(probabilities[0].item(), 4),
        "ok_front_probability": round(probabilities[1].item(), 4),
    }


@app.post("/predict-with-heatmap")
async def predict_with_heatmap(file: UploadFile = File(...)):
    """
    Same as /predict, but also returns a Grad-CAM heatmap (base64-encoded PNG)
    showing which region of the image drove the prediction.
    """
    contents = await file.read()
    validate_upload(file, contents)

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded file as an image.")

    input_tensor, predicted_idx, probabilities = run_prediction(image)

    # Generate the Grad-CAM heatmap for whichever class was predicted
    heatmap = gradcam.generate(input_tensor, class_idx=predicted_idx)

    # Prepare the original image (resized to match) for overlay
    resized_image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    original_np = np.array(resized_image)

    overlaid = overlay_heatmap_on_image(heatmap, original_np)

    # Encode the overlaid heatmap image as base64 so it can be sent in JSON
    overlaid_pil = Image.fromarray(overlaid)
    buffer = io.BytesIO()
    overlaid_pil.save(buffer, format="PNG")
    heatmap_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return {
        "prediction": class_names[predicted_idx],
        "confidence": round(probabilities[predicted_idx].item(), 4),
        "def_front_probability": round(probabilities[0].item(), 4),
        "ok_front_probability": round(probabilities[1].item(), 4),
        "heatmap_image_base64": heatmap_base64,
    }